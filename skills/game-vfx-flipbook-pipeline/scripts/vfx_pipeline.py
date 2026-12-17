#!/usr/bin/env python3
"""
Game VFX Flipbook Alpha Extraction & Procedural Shader Noise Pack Pipeline.

Subcommands:
  extract-alpha  Black-background Unmult / Color-Unmixing alpha extraction + RGB edge dilation
  flipbook       SubUV flipbook slicing, emission centroid alignment, temporal loop crossfade, engine metadata
  noise-pack     Seamless periodic 4-channel RGBA shader noise pack (Perlin fBM, Worley, Curl Smoke, Caustics)
  self-test      End-to-end verification suite printing JSON metrics and SELF-TEST PASSED
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from scipy import ndimage


# ---------------------------------------------------------------------------
# 1. Black-Background Unmult / Color-Unmixing Alpha Extraction
# ---------------------------------------------------------------------------

def dilate_rgb_into_transparent(
    rgb: np.ndarray,
    alpha: np.ndarray,
    alpha_eps: float = 1e-4,
    max_radius: int = 16,
) -> np.ndarray:
    """
    Propagate nearest visible pixel RGB into fully transparent pixels (alpha bleeding)
    so GPU bilinear filtering and mipmap generation do not blend (0,0,0) black fringes
    into semi-transparent VFX edges. Alpha channel is NOT modified.
    """
    valid_mask = alpha > alpha_eps
    if np.all(valid_mask) or not np.any(valid_mask):
        return rgb.copy()

    # distance_transform_edt computes distance from 0-valued pixels (valid_mask == True -> 0)
    distances, indices = ndimage.distance_transform_edt(
        ~valid_mask, return_distances=True, return_indices=True
    )
    nearest_rgb = rgb[indices[0], indices[1]]
    out = rgb.copy()
    fill_mask = (~valid_mask) & (distances <= float(max_radius))
    out[fill_mask] = nearest_rgb[fill_mask]
    return out


def extract_alpha_array(
    img_rgb_u8: np.ndarray,
    mode: str = "max",
    threshold: float = 0.03,
    gamma: float = 1.0,
    output_mode: str = "straight",
    dilate_px: int = 8,
    eps: float = 1e-5,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Extract clean transparency from a black-background VFX image using Unmult /
    Color-Unmixing unpremultiplication:
      1. Compute raw alpha via max(R,G,B), Rec.709 luma, or smoothscreen hybrid.
      2. Strip dark-gray AI compression floor using `threshold`.
      3. Apply optional core opacity boost (`gamma`).
      4. Unpremultiply RGB: RGB_out = clip((RGB - floor) / max(alpha_denom, eps), 0, 1)
         so semi-transparent edges retain pure emissive hue without dark halos.
      5. Optionally dilate RGB into transparent pixels (straight alpha) or
         re-premultiply (premultiplied alpha).
    """
    if img_rgb_u8.ndim == 2:
        img_rgb_u8 = np.stack([img_rgb_u8] * 3, axis=-1)
    rgb = img_rgb_u8[..., :3].astype(np.float32) / 255.0

    luma = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    max_c = np.max(rgb, axis=-1)

    if mode == "max":
        alpha_raw = max_c
    elif mode == "luma":
        alpha_raw = luma
    elif mode == "smoothscreen":
        alpha_raw = 0.7 * max_c + 0.3 * luma
    else:
        raise ValueError(f"Unsupported unmult mode: {mode}")

    # Subtract black noise floor and normalize to [0, 1]
    denom_range = max(1.0 - threshold, eps)
    alpha_clean = np.clip((alpha_raw - threshold) / denom_range, 0.0, 1.0)

    if gamma != 1.0:
        alpha_out = np.where(
            alpha_clean > 0.0, np.power(alpha_clean, 1.0 / max(gamma, eps)), 0.0
        )
    else:
        alpha_out = alpha_clean

    # Subtract subtle black floor from RGB before unpremultiplying to avoid lifting gray noise
    rgb_shifted = np.clip((rgb - threshold) / denom_range, 0.0, 1.0)

    # Unpremultiply using the shifted max channel (for max/smoothscreen) or alpha_clean
    # so pure emissive pixels reach full chroma without black contamination.
    if mode == "max":
        unmult_denom = np.maximum(np.max(rgb_shifted, axis=-1), eps)
    else:
        unmult_denom = np.maximum(alpha_clean, eps)

    rgb_unmult = np.where(
        alpha_out[..., None] > 0.0,
        np.clip(rgb_shifted / unmult_denom[..., None], 0.0, 1.0),
        0.0,
    )

    if output_mode == "straight":
        if dilate_px > 0:
            rgb_final = dilate_rgb_into_transparent(
                rgb_unmult, alpha_out, alpha_eps=1e-4, max_radius=dilate_px
            )
        else:
            rgb_final = rgb_unmult
    elif output_mode == "premultiplied":
        rgb_final = np.clip(rgb_unmult * alpha_out[..., None], 0.0, 1.0)
    else:
        raise ValueError(f"Unsupported output_mode: {output_mode}")

    rgba_f = np.concatenate([rgb_final, alpha_out[..., None]], axis=-1)
    rgba_u8 = np.clip(np.round(rgba_f * 255.0), 0, 255).astype(np.uint8)

    stats = {
        "mode": mode,
        "output_mode": output_mode,
        "threshold": float(threshold),
        "gamma": float(gamma),
        "dilate_px": int(dilate_px),
        "transparent_ratio": float(np.mean(rgba_u8[..., 3] == 0)),
        "mean_alpha": float(np.mean(alpha_out)),
    }
    return rgba_u8, stats


# ---------------------------------------------------------------------------
# 2. Flipbook Slicing, Emission Centroid Alignment & Temporal Loop Crossfade
# ---------------------------------------------------------------------------

def slice_flipbook(
    sheet: np.ndarray, cols: int, rows: int, frame_count: Optional[int] = None
) -> List[np.ndarray]:
    """Slice a flipbook sheet in left-to-right, top-to-bottom order."""
    h, w = sheet.shape[:2]
    cell_w = w // cols
    cell_h = h // rows
    total = cols * rows if frame_count is None else min(frame_count, cols * rows)
    frames: List[np.ndarray] = []
    for idx in range(total):
        r = idx // cols
        c = idx % cols
        y0, y1 = r * cell_h, (r + 1) * cell_h
        x0, x1 = c * cell_w, (c + 1) * cell_w
        frames.append(sheet[y0:y1, x0:x1].copy())
    return frames


def compute_emission_centroid(frame_rgba: np.ndarray) -> Tuple[float, float, float]:
    """
    Compute alpha-and-luminance-weighted emission centroid (cx, cy) and total weight.
    Returns (w/2, h/2, 0.0) if the frame is completely transparent.
    """
    h, w = frame_rgba.shape[:2]
    rgb = frame_rgba[..., :3].astype(np.float32) / 255.0
    alpha = frame_rgba[..., 3].astype(np.float32) / 255.0
    luma = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    # Weight by alpha * (0.5 + 0.5 * luma) so hot emissive core anchors the frame
    weight = alpha * (0.5 + 0.5 * luma)
    total_w = float(np.sum(weight))
    if total_w < 1e-4:
        return (w - 1) / 2.0, (h - 1) / 2.0, 0.0
    ys, xs = np.mgrid[0:h, 0:w]
    cx = float(np.sum(xs * weight) / total_w)
    cy = float(np.sum(ys * weight) / total_w)
    return cx, cy, total_w


def shift_rgba_frame(frame_rgba: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """
    Shift an RGBA frame by (dx, dy) in premultiplied space to avoid dark border fringes
    during bilinear interpolation, then convert back to straight alpha.
    """
    rgb = frame_rgba[..., :3].astype(np.float32) / 255.0
    alpha = frame_rgba[..., 3].astype(np.float32) / 255.0
    rgb_premult = rgb * alpha[..., None]

    shifted_rgb_p = np.zeros_like(rgb_premult)
    for c in range(3):
        shifted_rgb_p[..., c] = ndimage.shift(
            rgb_premult[..., c], shift=(dy, dx), order=1, mode="constant", cval=0.0
        )
    shifted_a = ndimage.shift(alpha, shift=(dy, dx), order=1, mode="constant", cval=0.0)
    shifted_a = np.clip(shifted_a, 0.0, 1.0)

    eps = 1e-5
    shifted_rgb = np.where(
        shifted_a[..., None] > eps,
        np.clip(shifted_rgb_p / np.maximum(shifted_a[..., None], eps), 0.0, 1.0),
        0.0,
    )
    shifted_rgb = dilate_rgb_into_transparent(shifted_rgb, shifted_a, max_radius=8)
    out = np.concatenate([shifted_rgb, shifted_a[..., None]], axis=-1)
    return np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)


def align_flipbook_frames(
    frames: List[np.ndarray],
    align_mode: str = "centroid",
    max_shift_ratio: float = 0.35,
    padding_px: int = 0,
) -> Tuple[List[np.ndarray], Dict[str, float]]:
    """Center each frame by emission centroid or alpha bounding box."""
    if not frames or align_mode == "none":
        return frames, {"align_mode": "none", "max_shift_px": 0.0}

    h, w = frames[0].shape[:2]
    target_cx = (w - 1) / 2.0
    target_cy = (h - 1) / 2.0
    max_shift_x = w * max_shift_ratio
    max_shift_y = h * max_shift_ratio

    aligned: List[np.ndarray] = []
    shifts: List[float] = []
    for f in frames:
        if align_mode == "centroid":
            cx, cy, weight = compute_emission_centroid(f)
            if weight < 1e-4:
                dx, dy = 0.0, 0.0
            else:
                dx = float(np.clip(target_cx - cx, -max_shift_x, max_shift_x))
                dy = float(np.clip(target_cy - cy, -max_shift_y, max_shift_y))
        elif align_mode == "bbox":
            ys, xs = np.where(f[..., 3] > 8)
            if len(xs) == 0:
                dx, dy = 0.0, 0.0
            else:
                cx = 0.5 * (float(xs.min()) + float(xs.max()))
                cy = 0.5 * (float(ys.min()) + float(ys.max()))
                dx = float(np.clip(target_cx - cx, -max_shift_x, max_shift_x))
                dy = float(np.clip(target_cy - cy, -max_shift_y, max_shift_y))
        else:
            raise ValueError(f"Unsupported align_mode: {align_mode}")

        shifted = shift_rgba_frame(f, dx, dy)
        if padding_px > 0:
            # Clear border margin so SubUV bilinear filtering never bleeds between tiles
            p = min(padding_px, min(h, w) // 8)
            shifted[:p, :, 3] = 0
            shifted[-p:, :, 3] = 0
            shifted[:, :p, 3] = 0
            shifted[:, -p:, 3] = 0
        aligned.append(shifted)
        shifts.append(math.hypot(dx, dy))

    return aligned, {
        "align_mode": align_mode,
        "mean_shift_px": float(np.mean(shifts)) if shifts else 0.0,
        "max_shift_px": float(np.max(shifts)) if shifts else 0.0,
    }


def temporal_loop_crossfade(
    frames: List[np.ndarray], overlap: int
) -> List[np.ndarray]:
    """
    Make a non-looping flipbook sequence loop seamlessly by crossfading the last
    `overlap` frames over the first `overlap` frames in premultiplied RGBA space.
    Output length is `len(frames) - overlap`.
    """
    m = len(frames)
    if overlap <= 0 or m < 3:
        return frames
    k = min(overlap, m // 2)
    out_len = m - k
    out_frames: List[np.ndarray] = []

    for i in range(out_len):
        if i < k:
            # Smooth cosine ramp from ~0 (tail frame F[out_len + i]) to ~1 (head frame F[i])
            t = (i + 1) / float(k + 1)
            w = 0.5 - 0.5 * math.cos(math.pi * t)

            f_head = frames[i].astype(np.float32) / 255.0
            f_tail = frames[out_len + i].astype(np.float32) / 255.0

            a_head = f_head[..., 3]
            a_tail = f_tail[..., 3]
            rgb_head_p = f_head[..., :3] * a_head[..., None]
            rgb_tail_p = f_tail[..., :3] * a_tail[..., None]

            a_blend = np.clip((1.0 - w) * a_tail + w * a_head, 0.0, 1.0)
            rgb_blend_p = (1.0 - w) * rgb_tail_p + w * rgb_head_p

            eps = 1e-5
            rgb_blend = np.where(
                a_blend[..., None] > eps,
                np.clip(rgb_blend_p / np.maximum(a_blend[..., None], eps), 0.0, 1.0),
                0.0,
            )
            rgb_blend = dilate_rgb_into_transparent(rgb_blend, a_blend, max_radius=8)
            blended = np.concatenate([rgb_blend, a_blend[..., None]], axis=-1)
            out_frames.append(np.clip(np.round(blended * 255.0), 0, 255).astype(np.uint8))
        else:
            out_frames.append(frames[i].copy())

    return out_frames


def pack_flipbook_sheet(
    frames: List[np.ndarray],
    out_cols: Optional[int] = None,
    out_rows: Optional[int] = None,
    cell_size: Optional[Tuple[int, int]] = None,
    fps: float = 24.0,
    loop: bool = True,
) -> Tuple[np.ndarray, Dict]:
    """Repack aligned RGBA frames into a SubUV flipbook sheet and generate engine metadata."""
    n = len(frames)
    if n == 0:
        raise ValueError("No frames to pack")

    if out_cols is None and out_rows is None:
        out_cols = math.ceil(math.sqrt(n))
        out_rows = math.ceil(n / out_cols)
    elif out_cols is None:
        out_cols = math.ceil(n / out_rows)
    elif out_rows is None:
        out_rows = math.ceil(n / out_cols)

    if cell_size is not None:
        cell_w, cell_h = cell_size
    else:
        cell_h, cell_w = frames[0].shape[:2]

    sheet_w = out_cols * cell_w
    sheet_h = out_rows * cell_h
    sheet = np.zeros((sheet_h, sheet_w, 4), dtype=np.uint8)

    uv_rects = []
    for idx, frame in enumerate(frames):
        if idx >= out_cols * out_rows:
            break
        if frame.shape[1] != cell_w or frame.shape[0] != cell_h:
            pil_f = Image.fromarray(frame, mode="RGBA").resize(
                (cell_w, cell_h), Image.Resampling.LANCZOS
            )
            frame_resized = np.array(pil_f, dtype=np.uint8)
        else:
            frame_resized = frame

        r = idx // out_cols
        c = idx % out_cols
        y0, y1 = r * cell_h, (r + 1) * cell_h
        x0, x1 = c * cell_w, (c + 1) * cell_w
        sheet[y0:y1, x0:x1] = frame_resized

        uv_rects.append(
            {
                "frame": idx,
                "col": c,
                "row": r,
                "px": [x0, y0, cell_w, cell_h],
                "uv": [
                    round(x0 / sheet_w, 6),
                    round(y0 / sheet_h, 6),
                    round(x1 / sheet_w, 6),
                    round(y1 / sheet_h, 6),
                ],
            }
        )

    metadata = {
        "format": "vfx-subuv-flipbook-v1",
        "grid": {
            "cols": out_cols,
            "rows": out_rows,
            "frame_count": min(n, out_cols * out_rows),
            "cell_width": cell_w,
            "cell_height": cell_h,
            "sheet_width": sheet_w,
            "sheet_height": sheet_h,
            "fps": fps,
            "loop": loop,
            "order": "left-to-right, top-to-bottom",
        },
        "engines": {
            "godot_canvas_item_material": {
                "particles_animation": True,
                "particles_anim_h_frames": out_cols,
                "particles_anim_v_frames": out_rows,
                "particles_anim_loop": loop,
                "recommended_blend_mode": "BLEND_MODE_MIX (straight alpha) or BLEND_MODE_ADD",
            },
            "unity_particle_system": {
                "textureSheetAnimation.enabled": True,
                "textureSheetAnimation.mode": "Grid",
                "textureSheetAnimation.numTilesX": out_cols,
                "textureSheetAnimation.numTilesY": out_rows,
                "textureSheetAnimation.animation": "WholeSheet",
                "textureSheetAnimation.fps": fps,
            },
            "unreal_niagara": {
                "SpriteRenderer.SubImageSize": [out_cols, out_rows],
                "SpriteRenderer.SubUVBlendingEnabled": True,
                "SubUVAnimation.StartFrame": 0,
                "SubUVAnimation.EndFrame": min(n, out_cols * out_rows) - 1,
            },
        },
        "frames": uv_rects,
    }
    return sheet, metadata


# ---------------------------------------------------------------------------
# 3. Procedural Seamless Tileable VFX Noise Generator (4-Channel RGBA)
# ---------------------------------------------------------------------------

def _fade(t: np.ndarray) -> np.ndarray:
    """Perlin quintic Hermite fade curve 6t^5 - 15t^4 + 10t^3 (C2 continuous)."""
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def _normalize01(arr: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    lo = float(np.min(arr))
    hi = float(np.max(arr))
    if hi - lo < eps:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - lo) / (hi - lo)).astype(np.float32)


def periodic_perlin_2d(
    u_norm: np.ndarray,
    v_norm: np.ndarray,
    period: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Strictly periodic 2D gradient (Perlin) noise evaluated at normalized coordinates
    u_norm, v_norm in R (wraps identically with period 1.0 in normalized UV space).
    """
    angles = rng.uniform(0.0, 2.0 * math.pi, size=(period, period))
    grads = np.stack([np.cos(angles), np.sin(angles)], axis=-1).astype(np.float32)

    x = (u_norm % 1.0) * period
    y = (v_norm % 1.0) * period

    ix0 = np.floor(x).astype(np.int32) % period
    iy0 = np.floor(y).astype(np.int32) % period
    ix1 = (ix0 + 1) % period
    iy1 = (iy0 + 1) % period

    fx = (x - np.floor(x)).astype(np.float32)
    fy = (y - np.floor(y)).astype(np.float32)

    u = _fade(fx)
    v = _fade(fy)

    g00 = grads[iy0, ix0]
    g10 = grads[iy0, ix1]
    g01 = grads[iy1, ix0]
    g11 = grads[iy1, ix1]

    d00 = g00[..., 0] * fx + g00[..., 1] * fy
    d10 = g10[..., 0] * (fx - 1.0) + g10[..., 1] * fy
    d01 = g01[..., 0] * fx + g01[..., 1] * (fy - 1.0)
    d11 = g11[..., 0] * (fx - 1.0) + g11[..., 1] * (fy - 1.0)

    nx0 = d00 + u * (d10 - d00)
    nx1 = d01 + u * (d11 - d01)
    val = nx0 + v * (nx1 - nx0)
    return val.astype(np.float32)


def periodic_fbm_2d(
    u_norm: np.ndarray,
    v_norm: np.ndarray,
    base_period: int = 4,
    octaves: int = 4,
    persistence: float = 0.5,
    seed: int = 42,
) -> np.ndarray:
    """Strictly periodic multi-octave Perlin fBM."""
    rng = np.random.default_rng(seed)
    total = np.zeros_like(u_norm, dtype=np.float32)
    amp = 1.0
    amp_sum = 0.0
    period = base_period
    for _ in range(octaves):
        total += amp * periodic_perlin_2d(u_norm, v_norm, period, rng)
        amp_sum += amp
        amp *= persistence
        period *= 2
    return _normalize01(total / max(amp_sum, 1e-6))


def periodic_worley_2d(
    u_norm: np.ndarray,
    v_norm: np.ndarray,
    cells: int = 8,
    seed: int = 101,
    jitter: float = 0.85,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Strictly periodic 2D Worley / Voronoi cellular noise returning (F1, F2) Euclidean distances
    normalized to cell units. Uses 3x3 toroidal neighborhood search.
    """
    rng = np.random.default_rng(seed)
    # Feature point offsets inside each cell in [0.5 - jitter/2, 0.5 + jitter/2]
    lo = 0.5 * (1.0 - jitter)
    hi = 0.5 * (1.0 + jitter)
    pts_x = rng.uniform(lo, hi, size=(cells, cells)).astype(np.float32)
    pts_y = rng.uniform(lo, hi, size=(cells, cells)).astype(np.float32)

    x = (u_norm % 1.0) * cells
    y = (v_norm % 1.0) * cells
    ix = np.floor(x).astype(np.int32) % cells
    iy = np.floor(y).astype(np.int32) % cells
    fx = (x - np.floor(x)).astype(np.float32)
    fy = (y - np.floor(y)).astype(np.float32)

    f1 = np.full_like(x, 1e9, dtype=np.float32)
    f2 = np.full_like(x, 1e9, dtype=np.float32)

    for dy in (-1, 0, 1):
        ny = (iy + dy) % cells
        for dx in (-1, 0, 1):
            nx = (ix + dx) % cells
            px = dx + pts_x[ny, nx]
            py = dy + pts_y[ny, nx]
            dist = np.sqrt((px - fx) ** 2 + (py - fy) ** 2)
            closer_f1 = dist < f1
            f2 = np.where(closer_f1, f1, np.minimum(f2, dist))
            f1 = np.where(closer_f1, dist, f1)

    return f1, f2


def periodic_curl_smoke_2d(
    u_norm: np.ndarray,
    v_norm: np.ndarray,
    base_period: int = 4,
    warp_strength: float = 0.14,
    seed: int = 202,
) -> np.ndarray:
    """
    Strictly periodic curl / domain-warped smoke fBM.
    Computes divergence-free curl of a periodic potential field analytically via
    small periodic finite differences, then warps UV coordinates modulo 1.0.
    """
    u_norm = np.mod(np.asarray(u_norm, dtype=np.float64), 1.0)
    v_norm = np.mod(np.asarray(v_norm, dtype=np.float64), 1.0)
    eps = 1e-3
    psi_xp = periodic_fbm_2d(u_norm + eps, v_norm, base_period=base_period, octaves=3, seed=seed)
    psi_xm = periodic_fbm_2d(u_norm - eps, v_norm, base_period=base_period, octaves=3, seed=seed)
    psi_yp = periodic_fbm_2d(u_norm, v_norm + eps, base_period=base_period, octaves=3, seed=seed)
    psi_ym = periodic_fbm_2d(u_norm, v_norm - eps, base_period=base_period, octaves=3, seed=seed)

    dpsi_dx = (psi_xp - psi_xm) / (2.0 * eps)
    dpsi_dy = (psi_yp - psi_ym) / (2.0 * eps)

    # Normalize curl magnitude for stable warp amplitude
    mag = np.sqrt(dpsi_dx ** 2 + dpsi_dy ** 2)
    scale = float(np.percentile(mag, 95)) + 1e-6
    curl_x = dpsi_dy / scale
    curl_y = -dpsi_dx / scale

    uw = (u_norm + warp_strength * curl_x) % 1.0
    vw = (v_norm + warp_strength * curl_y) % 1.0

    smoke = periodic_fbm_2d(uw, vw, base_period=base_period, octaves=4, persistence=0.52, seed=seed + 17)
    return _normalize01(smoke)


def periodic_caustics_2d(
    u_norm: np.ndarray,
    v_norm: np.ndarray,
    cells: int = 6,
    seed: int = 303,
) -> np.ndarray:
    """
    Strictly periodic dual-octave Voronoi ridge caustics (bright sharp web lines on dark base).
    """
    f1_a, f2_a = periodic_worley_2d(u_norm, v_norm, cells=cells, seed=seed)
    edge_a = np.power(1.0 - np.clip((f2_a - f1_a) * 1.8, 0.0, 1.0), 2.5)

    f1_b, f2_b = periodic_worley_2d(u_norm, v_norm, cells=cells * 2, seed=seed + 31)
    edge_b = np.power(1.0 - np.clip((f2_b - f1_b) * 1.8, 0.0, 1.0), 2.5)

    combined = 0.65 * edge_a + 0.35 * edge_b
    return _normalize01(combined)


def generate_noise_pack_uv(
    u_norm: np.ndarray,
    v_norm: np.ndarray,
    seed: int = 42,
    perlin_period: int = 4,
    worley_cells: int = 8,
    caustic_cells: int = 6,
    voronoi_mode: str = "f1_inv",
) -> np.ndarray:
    """Generate float32 (H, W, 4) strictly periodic RGBA noise pack at arbitrary UV coordinates."""
    u_norm = np.mod(np.asarray(u_norm, dtype=np.float64), 1.0)
    v_norm = np.mod(np.asarray(v_norm, dtype=np.float64), 1.0)
    # R: Perlin fBM
    ch_r = periodic_fbm_2d(u_norm, v_norm, base_period=perlin_period, octaves=4, seed=seed)

    # G: Multi-octave Worley cellular
    f1_a, f2_a = periodic_worley_2d(u_norm, v_norm, cells=worley_cells, seed=seed + 100)
    f1_b, f2_b = periodic_worley_2d(u_norm, v_norm, cells=worley_cells * 2, seed=seed + 111)
    if voronoi_mode == "f1_inv":
        ch_g = _normalize01(0.7 * (1.0 - np.clip(f1_a, 0.0, 1.0)) + 0.3 * (1.0 - np.clip(f1_b, 0.0, 1.0)))
    elif voronoi_mode == "f1":
        ch_g = _normalize01(0.7 * f1_a + 0.3 * f1_b)
    elif voronoi_mode == "f2_minus_f1":
        ch_g = _normalize01(0.7 * (f2_a - f1_a) + 0.3 * (f2_b - f1_b))
    else:
        raise ValueError(f"Unsupported voronoi_mode: {voronoi_mode}")

    # B: Curl / Domain-warped smoke
    ch_b = periodic_curl_smoke_2d(u_norm, v_norm, base_period=perlin_period, seed=seed + 200)

    # A: Caustics
    ch_a = periodic_caustics_2d(u_norm, v_norm, cells=caustic_cells, seed=seed + 300)

    return np.stack([ch_r, ch_g, ch_b, ch_a], axis=-1).astype(np.float32)


def generate_noise_pack(
    size: int = 256,
    seed: int = 42,
    perlin_period: int = 4,
    worley_cells: int = 8,
    caustic_cells: int = 6,
    voronoi_mode: str = "f1_inv",
) -> Tuple[np.ndarray, Dict]:
    """Generate a seamless tileable (size x size x 4) uint8 RGBA VFX noise pack."""
    coords = np.arange(size, dtype=np.float32) / float(size)
    u_norm, v_norm = np.meshgrid(coords, coords)
    pack_f = generate_noise_pack_uv(
        u_norm,
        v_norm,
        seed=seed,
        perlin_period=perlin_period,
        worley_cells=worley_cells,
        caustic_cells=caustic_cells,
        voronoi_mode=voronoi_mode,
    )
    pack_u8 = np.clip(np.round(pack_f * 255.0), 0, 255).astype(np.uint8)

    # Measure edge seam smoothness ratio (wrap-seam gradient / interior gradient)
    seam_ratios = {}
    channel_names = ["R_perlin_fbm", "G_worley_cellular", "B_curl_smoke", "A_caustics"]
    for idx, cname in enumerate(channel_names):
        ch = pack_f[..., idx]
        seam_h = float(np.mean(np.abs(ch[:, 0] - ch[:, -1])))
        seam_v = float(np.mean(np.abs(ch[0, :] - ch[-1, :])))
        int_h = float(np.mean(np.abs(ch[:, 1:] - ch[:, :-1])))
        int_v = float(np.mean(np.abs(ch[1:, :] - ch[:-1, :])))
        ratio = 0.5 * (seam_h / max(int_h, 1e-6) + seam_v / max(int_v, 1e-6))
        seam_ratios[cname] = round(ratio, 4)

    manifest = {
        "format": "vfx-rgba-noise-pack-v1",
        "size": size,
        "seed": seed,
        "color_space": "linear (DISABLE sRGB on import in Unity/Unreal/Godot)",
        "channels": {
            "R": f"Perlin fBM (base_period={perlin_period}, 4 octaves) — Dissolve / Flame Mask",
            "G": f"Worley Cellular ({voronoi_mode}, cells={worley_cells}) — Sparks / Foam / Erosion",
            "B": f"Curl-Warped Smoke fBM (base_period={perlin_period}) — Organic UV Distortion / Smoke",
            "A": f"Dual-Octave Voronoi Caustics (cells={caustic_cells}) — Water Caustics / Energy Veins",
        },
        "seam_gradient_ratios": seam_ratios,
    }
    return pack_u8, manifest


# ---------------------------------------------------------------------------
# 4. Self-Test Suite
# ---------------------------------------------------------------------------

def run_self_test() -> int:
    """Run automated verification for extract-alpha, flipbook, and noise-pack."""
    metrics: Dict[str, object] = {}

    with tempfile.TemporaryDirectory(prefix="vfx_pipeline_test_") as tmpdir:
        tmp = Path(tmpdir)

        # --- Test 1: Unmult Alpha Extraction ---
        h, w = 128, 128
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        dist = np.sqrt((xx - 64.0) ** 2 + (yy - 64.0) ** 2)
        # Glowing orange-yellow fireball on black background + faint AI compression noise (6/255)
        glow = np.clip(1.0 - dist / 44.0, 0.0, 1.0) ** 1.6
        fire_r = np.clip(glow * 1.0, 0.0, 1.0)
        fire_g = np.clip(glow * 0.55, 0.0, 1.0)
        fire_b = np.clip(glow * 0.08, 0.0, 1.0)
        synth_rgb = np.stack([fire_r, fire_g, fire_b], axis=-1)
        # Add realistic AI dark-gray background noise outside fire
        rng = np.random.default_rng(7)
        bg_mask = dist > 48.0
        noise = rng.uniform(0.0, 6.0 / 255.0, size=(h, w, 3)).astype(np.float32)
        synth_rgb[bg_mask] = noise[bg_mask]
        synth_u8 = np.clip(np.round(synth_rgb * 255.0), 0, 255).astype(np.uint8)

        rgba_u8, alpha_stats = extract_alpha_array(
            synth_u8, mode="max", threshold=0.04, gamma=1.0, output_mode="straight", dilate_px=8
        )
        # Verify exact black background alpha == 0
        bg_max_alpha = int(np.max(rgba_u8[bg_mask, 3]))
        assert bg_max_alpha == 0, f"Background alpha not zero: {bg_max_alpha}"

        # Verify zero dark fringe when straight-alpha composited over pure white
        a_f = rgba_u8[..., 3].astype(np.float32) / 255.0
        rgb_f = rgba_u8[..., :3].astype(np.float32) / 255.0
        edge_mask = (a_f >= 0.15) & (a_f <= 0.55)
        assert np.any(edge_mask), "Expected semi-transparent edge pixels"

        # Composited over white: out = a * rgb + (1 - a) * 1.0
        comp_white_unmult = a_f[edge_mask, None] * rgb_f[edge_mask] + (1.0 - a_f[edge_mask, None])
        # Compare against naive non-unmultiplied straight alpha
        comp_white_naive = a_f[edge_mask, None] * synth_rgb[edge_mask] + (1.0 - a_f[edge_mask, None])
        # On the dominant red channel, pure orange glow over white should stay ~1.0 (zero dark halo!)
        min_edge_red_over_white = float(np.min(comp_white_unmult[:, 0]))
        min_naive_red_over_white = float(np.min(comp_white_naive[:, 0]))
        assert min_edge_red_over_white >= 0.98, (
            f"Dark fringe detected on red channel over white: {min_edge_red_over_white}"
        )
        assert min_edge_red_over_white > min_naive_red_over_white + 0.10, (
            "Unmult did not significantly eliminate dark halo compared to naive alpha"
        )

        # Verify RGB dilation populated transparent pixels immediately adjacent to the glow
        opaque_mask = rgba_u8[..., 3] > 0
        dilated_ring = ndimage.binary_dilation(opaque_mask, iterations=4) & (~opaque_mask)
        dilated_nonzero_ratio = float(np.mean(np.max(rgba_u8[dilated_ring, :3], axis=-1) > 100))
        assert dilated_nonzero_ratio > 0.95, f"RGB edge dilation failed: {dilated_nonzero_ratio}"

        metrics["extract_alpha"] = {
            "bg_max_alpha": bg_max_alpha,
            "min_edge_red_over_white": round(min_edge_red_over_white, 4),
            "naive_min_edge_red_over_white": round(min_naive_red_over_white, 4),
            "dilated_ring_nonzero_ratio": round(dilated_nonzero_ratio, 4),
            "transparent_ratio": round(alpha_stats["transparent_ratio"], 4),
        }

        # --- Test 2: Flipbook Alignment & Seamless Loop Crossfade ---
        # Build a 4x4 (16-frame) jittery, non-looping black-BG sheet
        cols, rows, cell = 4, 4, 64
        sheet_raw = np.zeros((rows * cell, cols * cell, 3), dtype=np.uint8)
        yy_c, xx_c = np.mgrid[0:cell, 0:cell].astype(np.float32)
        jitter_offsets = []
        for idx in range(cols * rows):
            r, c = idx // cols, idx % cols
            # Intentional jitter up to +-10px + progressive radius/hue evolution (non-looping)
            jx = float(9.0 * math.sin(idx * 1.7))
            jy = float(8.0 * math.cos(idx * 1.3))
            jitter_offsets.append(math.hypot(jx, jy))
            cx, cy = 31.5 + jx, 31.5 + jy
            radius = 12.0 + 0.7 * idx  # grows monotonically -> harsh loop seam without crossfade
            d = np.sqrt((xx_c - cx) ** 2 + (yy_c - cy) ** 2)
            g = np.clip(1.0 - d / radius, 0.0, 1.0) ** 1.5
            # Shift hue from orange to cyan across sequence to exaggerate loop discontinuity
            t = idx / 15.0
            fr = np.stack([g * (1.0 - 0.7 * t), g * (0.4 + 0.5 * t), g * (0.1 + 0.9 * t)], axis=-1)
            sheet_raw[r * cell : (r + 1) * cell, c * cell : (c + 1) * cell] = np.clip(
                np.round(fr * 255.0), 0, 255
            ).astype(np.uint8)

        raw_frames = slice_flipbook(sheet_raw, cols=cols, rows=rows)
        unmult_frames = [
            extract_alpha_array(f, mode="max", threshold=0.02, dilate_px=4)[0]
            for f in raw_frames
        ]
        # Measure pre-alignment centroid error & raw loop seam delta
        pre_centroid_errs = [
            math.hypot(compute_emission_centroid(f)[0] - 31.5, compute_emission_centroid(f)[1] - 31.5)
            for f in unmult_frames
        ]
        aligned_frames, align_stats = align_flipbook_frames(
            unmult_frames, align_mode="centroid", padding_px=2
        )
        post_centroid_errs = [
            math.hypot(compute_emission_centroid(f)[0] - 31.5, compute_emission_centroid(f)[1] - 31.5)
            for f in aligned_frames
        ]

        # Loop seam delta in premultiplied RGBA space (MAE between last frame and first frame)
        def _frame_mae(fa: np.ndarray, fb: np.ndarray) -> float:
            pa = (fa[..., :3].astype(np.float32) / 255.0) * (fa[..., 3:4].astype(np.float32) / 255.0)
            pb = (fb[..., :3].astype(np.float32) / 255.0) * (fb[..., 3:4].astype(np.float32) / 255.0)
            return float(np.mean(np.abs(pa - pb)))

        loop_seam_before = _frame_mae(aligned_frames[-1], aligned_frames[0])
        looped_frames = temporal_loop_crossfade(aligned_frames, overlap=4)
        loop_seam_after = _frame_mae(looped_frames[-1], looped_frames[0])

        assert max(post_centroid_errs) <= 1.2, (
            f"Centroid alignment error too high: {max(post_centroid_errs)}"
        )
        assert loop_seam_after < loop_seam_before * 0.45, (
            f"Loop crossfade failed to reduce seam delta: before={loop_seam_before}, after={loop_seam_after}"
        )

        out_sheet, out_meta = pack_flipbook_sheet(
            looped_frames, out_cols=4, out_rows=3, fps=24.0, loop=True
        )
        sheet_path = tmp / "test_flipbook.png"
        Image.fromarray(out_sheet, mode="RGBA").save(sheet_path)
        assert sheet_path.exists() and out_meta["grid"]["frame_count"] == 12

        metrics["flipbook"] = {
            "pre_align_max_centroid_err_px": round(max(pre_centroid_errs), 3),
            "post_align_max_centroid_err_px": round(max(post_centroid_errs), 3),
            "loop_seam_delta_before": round(loop_seam_before, 5),
            "loop_seam_delta_after": round(loop_seam_after, 5),
            "loop_seam_reduction_pct": round((1.0 - loop_seam_after / loop_seam_before) * 100.0, 2),
            "output_frames": out_meta["grid"]["frame_count"],
            "output_grid": f"{out_meta['grid']['cols']}x{out_meta['grid']['rows']}",
        }

        # --- Test 3: Seamless 4-Channel RGBA Noise Pack ---
        size = 128
        coords = np.arange(size, dtype=np.float64) / float(size)
        u0, v0 = np.meshgrid(coords, coords)
        pack_base = generate_noise_pack_uv(u0, v0, seed=42)
        pack_shift_u = generate_noise_pack_uv(u0 + 1.0, v0, seed=42)
        pack_shift_v = generate_noise_pack_uv(u0, v0 + 1.0, seed=42)
        pack_shift_uv = generate_noise_pack_uv(u0 + 1.0, v0 + 1.0, seed=42)

        wrap_err_u = float(np.max(np.abs(pack_base - pack_shift_u)))
        wrap_err_v = float(np.max(np.abs(pack_base - pack_shift_v)))
        wrap_err_uv = float(np.max(np.abs(pack_base - pack_shift_uv)))
        max_wrap_err = max(wrap_err_u, wrap_err_v, wrap_err_uv)
        assert max_wrap_err == 0.0, f"Periodic wrap error non-zero: {max_wrap_err}"

        pack_u8, noise_manifest = generate_noise_pack(size=size, seed=42)
        noise_path = tmp / "test_noise_rgba.png"
        Image.fromarray(pack_u8, mode="RGBA").save(noise_path)
        assert noise_path.exists()

        # Verify dynamic range & seam smoothness across all 4 channels
        ch_stds = [round(float(np.std(pack_u8[..., c])), 2) for c in range(4)]
        assert all(s > 20.0 for s in ch_stds), f"Low channel variance: {ch_stds}"
        assert all(r <= 1.35 for r in noise_manifest["seam_gradient_ratios"].values()), (
            f"Seam gradient ratio too high: {noise_manifest['seam_gradient_ratios']}"
        )

        metrics["noise_pack"] = {
            "size": size,
            "periodic_wrap_error": max_wrap_err,
            "seam_gradient_ratios": noise_manifest["seam_gradient_ratios"],
            "channel_stds_u8": {
                "R": ch_stds[0],
                "G": ch_stds[1],
                "B": ch_stds[2],
                "A": ch_stds[3],
            },
        }

    print(json.dumps(metrics, indent=2))
    print("SELF-TEST PASSED")
    return 0


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def _load_frames_from_input(
    input_path: str, cols: Optional[int], rows: Optional[int], frame_count: Optional[int]
) -> List[np.ndarray]:
    p = Path(input_path)
    if p.is_dir():
        files = sorted(
            [
                f
                for f in p.iterdir()
                if f.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".tga"}
            ]
        )
        if not files:
            raise FileNotFoundError(f"No image frames found in directory: {input_path}")
        return [np.array(Image.open(f).convert("RGBA"), dtype=np.uint8) for f in files]
    if any(ch in input_path for ch in "*?[]"):
        files = sorted(glob.glob(input_path))
        if not files:
            raise FileNotFoundError(f"No files matched pattern: {input_path}")
        return [np.array(Image.open(f).convert("RGBA"), dtype=np.uint8) for f in files]

    if not cols or not rows:
        raise ValueError("--cols and --rows are required when --input is a sprite sheet image")
    img = np.array(Image.open(p).convert("RGBA"), dtype=np.uint8)
    return slice_flipbook(img, cols=cols, rows=rows, frame_count=frame_count)


def cmd_extract_alpha(args: argparse.Namespace) -> int:
    img = np.array(Image.open(args.input).convert("RGB"), dtype=np.uint8)
    rgba, stats = extract_alpha_array(
        img,
        mode=args.mode,
        threshold=args.threshold,
        gamma=args.gamma,
        output_mode=args.output_mode,
        dilate_px=args.dilate_px,
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba, mode="RGBA").save(out_path)
    stats["input"] = str(args.input)
    stats["output"] = str(out_path)
    print(json.dumps(stats, indent=2))
    return 0


def cmd_flipbook(args: argparse.Namespace) -> int:
    frames = _load_frames_from_input(args.input, args.cols, args.rows, args.frame_count)

    if args.unmult:
        frames = [
            extract_alpha_array(
                f[..., :3],
                mode=args.unmult_mode,
                threshold=args.threshold,
                gamma=args.gamma,
                output_mode="straight",
                dilate_px=args.dilate_px,
            )[0]
            for f in frames
        ]

    frames, align_stats = align_flipbook_frames(
        frames,
        align_mode=args.align,
        max_shift_ratio=args.max_shift_ratio,
        padding_px=args.padding,
    )

    if args.loop_crossfade > 0:
        frames = temporal_loop_crossfade(frames, overlap=args.loop_crossfade)

    cell_size = None
    if args.cell_size:
        parts = args.cell_size.lower().split("x")
        cell_size = (int(parts[0]), int(parts[1])) if len(parts) == 2 else (int(parts[0]), int(parts[0]))

    sheet, metadata = pack_flipbook_sheet(
        frames,
        out_cols=args.out_cols,
        out_rows=args.out_rows,
        cell_size=cell_size,
        fps=args.fps,
        loop=args.loop or args.loop_crossfade > 0,
    )
    metadata["alignment"] = align_stats
    metadata["loop_crossfade_frames"] = args.loop_crossfade

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(sheet, mode="RGBA").save(out_path)

    meta_path = Path(args.metadata) if args.metadata else out_path.with_suffix(".json")
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    summary = {
        "output_sheet": str(out_path),
        "output_metadata": str(meta_path),
        "grid": metadata["grid"],
        "alignment": align_stats,
    }
    print(json.dumps(summary, indent=2))
    return 0


def cmd_noise_pack(args: argparse.Namespace) -> int:
    pack_u8, manifest = generate_noise_pack(
        size=args.size,
        seed=args.seed,
        perlin_period=args.perlin_period,
        worley_cells=args.worley_cells,
        caustic_cells=args.caustic_cells,
        voronoi_mode=args.voronoi_mode,
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pack_u8, mode="RGBA").save(out_path)

    if args.export_channels:
        names = ["R_perlin_fbm", "G_worley", "B_curl_smoke", "A_caustics"]
        for i, name in enumerate(names):
            ch_path = out_path.with_name(f"{out_path.stem}_{name}.png")
            Image.fromarray(pack_u8[..., i], mode="L").save(ch_path)

    manifest_path = Path(args.manifest) if args.manifest else out_path.with_suffix(".json")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    manifest["output_png"] = str(out_path)
    manifest["output_manifest"] = str(manifest_path)
    print(json.dumps(manifest, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Game VFX Flipbook Alpha Extraction & Procedural Shader Noise Pack Pipeline"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # extract-alpha
    p_alpha = sub.add_parser("extract-alpha", help="Extract dark-fringe-free alpha from black-BG VFX")
    p_alpha.add_argument("--input", "-i", required=True, help="Input black-background VFX image")
    p_alpha.add_argument("--output", "-o", required=True, help="Output RGBA PNG path")
    p_alpha.add_argument("--mode", choices=["max", "luma", "smoothscreen"], default="max")
    p_alpha.add_argument("--threshold", type=float, default=0.03, help="Black noise cutoff [0..0.3]")
    p_alpha.add_argument("--gamma", type=float, default=1.0, help="Core opacity boost (>1.0 solidifies core)")
    p_alpha.add_argument("--output-mode", choices=["straight", "premultiplied"], default="straight")
    p_alpha.add_argument("--dilate-px", type=int, default=8, help="RGB edge dilation radius for straight alpha")
    p_alpha.set_defaults(func=cmd_extract_alpha)

    # flipbook
    p_fb = sub.add_parser("flipbook", help="Slice, align, loop-crossfade, and repack a VFX flipbook")
    p_fb.add_argument("--input", "-i", required=True, help="Input sprite sheet, directory, or glob")
    p_fb.add_argument("--output", "-o", required=True, help="Output SubUV RGBA PNG path")
    p_fb.add_argument("--metadata", "-m", default=None, help="Output JSON metadata path (default: <output>.json)")
    p_fb.add_argument("--cols", type=int, default=None, help="Input sheet columns")
    p_fb.add_argument("--rows", type=int, default=None, help="Input sheet rows")
    p_fb.add_argument("--frame-count", type=int, default=None, help="Optional max frames to slice")
    p_fb.add_argument("--unmult", action="store_true", help="Run black-BG Unmult alpha extraction on frames")
    p_fb.add_argument("--unmult-mode", choices=["max", "luma", "smoothscreen"], default="max")
    p_fb.add_argument("--threshold", type=float, default=0.03, help="Black noise cutoff for --unmult")
    p_fb.add_argument("--gamma", type=float, default=1.0, help="Core opacity boost for --unmult")
    p_fb.add_argument("--dilate-px", type=int, default=8, help="RGB dilation radius for --unmult")
    p_fb.add_argument("--align", choices=["centroid", "bbox", "none"], default="centroid")
    p_fb.add_argument("--max-shift-ratio", type=float, default=0.35, help="Max alignment shift as fraction of cell")
    p_fb.add_argument("--padding", type=int, default=2, help="Transparent edge padding px to prevent tile bleed")
    p_fb.add_argument("--loop-crossfade", type=int, default=0, help="Overlap frames to crossfade for seamless loop")
    p_fb.add_argument("--out-cols", type=int, default=None, help="Output sheet columns")
    p_fb.add_argument("--out-rows", type=int, default=None, help="Output sheet rows")
    p_fb.add_argument("--cell-size", type=str, default=None, help="Output cell size e.g. 256 or 256x256")
    p_fb.add_argument("--fps", type=float, default=24.0, help="Playback FPS recorded in metadata")
    p_fb.add_argument("--loop", action="store_true", help="Mark animation as looping in engine metadata")
    p_fb.set_defaults(func=cmd_flipbook)

    # noise-pack
    p_np = sub.add_parser("noise-pack", help="Generate seamless 4-channel RGBA procedural VFX noise pack")
    p_np.add_argument("--output", "-o", required=True, help="Output RGBA PNG path")
    p_np.add_argument("--manifest", "-m", default=None, help="Output JSON manifest path")
    p_np.add_argument("--size", type=int, default=256, help="Texture resolution (square power-of-two, e.g. 256, 512)")
    p_np.add_argument("--seed", type=int, default=42, help="Random seed")
    p_np.add_argument("--perlin-period", type=int, default=4, help="Base integer period for R/B Perlin fBM")
    p_np.add_argument("--worley-cells", type=int, default=8, help="Base integer cell count for G Worley noise")
    p_np.add_argument("--caustic-cells", type=int, default=6, help="Base integer cell count for A caustics")
    p_np.add_argument("--voronoi-mode", choices=["f1_inv", "f1", "f2_minus_f1"], default="f1_inv")
    p_np.add_argument("--export-channels", action="store_true", help="Also save grayscale PNG preview per channel")
    p_np.set_defaults(func=cmd_noise_pack)

    # self-test
    p_test = sub.add_parser("self-test", help="Run automated pipeline self-tests")
    p_test.set_defaults(func=lambda _args: run_self_test())

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
