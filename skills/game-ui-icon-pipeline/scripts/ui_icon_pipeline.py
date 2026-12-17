#!/usr/bin/env python3
"""
Game UI 9-Slice Auto-Slicing & Icon Pack Normalization Pipeline
Engine-ready UI panels (Godot 4 StyleBoxTexture .tres + Unity spriteBorder JSON)
and normalized RPG/game icon packs from AI-generated assets.

Dependencies: numpy, scipy, Pillow (PIL)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
from scipy import ndimage


# ---------------------------------------------------------------------------
# Color & Alpha Utilities
# ---------------------------------------------------------------------------

def parse_hex_color(hex_str: str) -> Tuple[int, int, int, int]:
    """Parse #RGB, #RGBA, #RRGGBB, or #RRGGBBAA into (R, G, B, A)."""
    s = hex_str.strip().lstrip("#")
    if len(s) == 3:
        r, g, b = (int(c * 2, 16) for c in s)
        return (r, g, b, 255)
    if len(s) == 4:
        r, g, b, a = (int(c * 2, 16) for c in s)
        return (r, g, b, a)
    if len(s) == 6:
        return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16), 255)
    if len(s) == 8:
        return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16), int(s[6:8], 16))
    raise ValueError(f"Invalid hex color: {hex_str}")


def clean_alpha_hygiene(rgba: np.ndarray, alpha_cutoff: int = 12) -> np.ndarray:
    """Zero out near-transparent dust and clear RGB channels where alpha == 0."""
    out = rgba.copy()
    low = out[..., 3] < alpha_cutoff
    out[low, 3] = 0
    zero = out[..., 3] == 0
    out[zero, :3] = 0
    return out


def remove_background_border_bfs(
    rgba: np.ndarray,
    bg_color: Optional[Tuple[int, int, int]] = None,
    tolerance: float = 28.0,
    feather: float = 6.0,
    min_island_ratio: float = 0.005,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """
    Border-seeded 4-connected flood-fill background removal.
    Preserves interior pixels that happen to share the background color.
    """
    h, w, _ = rgba.shape
    out = rgba.copy()

    # Check if borders are already mostly transparent
    border_alpha = np.concatenate([
        out[0, :, 3], out[-1, :, 3], out[:, 0, 3], out[:, -1, 3]
    ])
    if float(np.mean(border_alpha < 16)) > 0.85 and bg_color is None:
        out = clean_alpha_hygiene(out)
        return out, {"bg_removed": False, "reason": "already_transparent"}

    # Estimate background color from outer 2px border ring if not provided
    if bg_color is None:
        ring = np.concatenate([
            out[:2, :, :3].reshape(-1, 3),
            out[-2:, :, :3].reshape(-1, 3),
            out[:, :2, :3].reshape(-1, 3),
            out[:, -2:, :3].reshape(-1, 3),
        ], axis=0)
        est = np.median(ring, axis=0)
    else:
        est = np.array(bg_color, dtype=np.float32)

    rgb = out[..., :3].astype(np.float32)
    dist = np.linalg.norm(rgb - est[None, None, :], axis=-1)

    # Candidate background pixels: close to bg color OR already transparent
    bg_cand = (dist <= tolerance) | (out[..., 3] < 16)

    # 4-connected labeling of background candidates (vectorized border-seeded BFS)
    struct4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int32)
    labeled, _ = ndimage.label(bg_cand, structure=struct4)

    border_labels = np.unique(np.concatenate([
        labeled[0, :], labeled[-1, :], labeled[:, 0], labeled[:, -1]
    ]))
    border_labels = border_labels[border_labels > 0]

    bg_mask = np.isin(labeled, border_labels)

    # Soft feathering on 1-2px transition zone touching bg_mask
    if feather > 0:
        dilated = ndimage.binary_dilation(bg_mask, structure=struct4, iterations=1)
        fringe = dilated & (~bg_mask) & (dist < (tolerance + feather))
        if np.any(fringe):
            ratio = np.clip((dist[fringe] - tolerance) / max(feather, 1e-5), 0.0, 1.0)
            out[fringe, 3] = np.round(out[fringe, 3].astype(np.float32) * ratio).astype(np.uint8)

    out[bg_mask, 3] = 0

    # Remove tiny disconnected foreground noise islands
    fg_mask = out[..., 3] >= 16
    fg_labeled, num_fg = ndimage.label(fg_mask, structure=np.ones((3, 3), dtype=np.int32))
    if num_fg > 1:
        counts = np.bincount(fg_labeled.ravel())
        counts[0] = 0
        max_area = int(counts.max())
        min_area = max(4, int(max_area * min_island_ratio))
        small_labels = np.where((counts > 0) & (counts < min_area))[0]
        if len(small_labels) > 0:
            drop = np.isin(fg_labeled, small_labels)
            out[drop, 3] = 0

    # Decontaminate semi-transparent edge colors toward nearest opaque foreground pixel
    opaque = out[..., 3] >= 220
    semi = (out[..., 3] > 0) & (~opaque)
    if np.any(opaque) and np.any(semi):
        _, nearest_idx = ndimage.distance_transform_edt(~opaque, return_indices=True)
        out[semi, 0] = out[nearest_idx[0][semi], nearest_idx[1][semi], 0]
        out[semi, 1] = out[nearest_idx[0][semi], nearest_idx[1][semi], 1]
        out[semi, 2] = out[nearest_idx[0][semi], nearest_idx[1][semi], 2]

    out = clean_alpha_hygiene(out)
    return out, {
        "bg_removed": True,
        "estimated_bg_rgb": [int(round(c)) for c in est.tolist()],
        "bg_pixel_ratio": round(float(np.mean(bg_mask)), 4),
    }


def trim_transparent_bbox(rgba: np.ndarray, alpha_thresh: int = 12) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """Crop RGBA image tightly to alpha >= alpha_thresh."""
    mask = rgba[..., 3] >= alpha_thresh
    if not np.any(mask):
        h, w = rgba.shape[:2]
        return rgba.copy(), (0, 0, w, h)
    ys, xs = np.where(mask)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    return rgba[y0:y1, x0:x1].copy(), (x0, y0, x1, y1)


# ---------------------------------------------------------------------------
# 1. Nine-Slice Auto-Detection, Center-Trimming & Engine Export
# ---------------------------------------------------------------------------

def _detect_uniform_band_1d(
    delta_profile: np.ndarray,
    total_len: int,
    tolerance: Optional[float],
    min_margin: int = 2,
) -> Tuple[int, int, Dict[str, float]]:
    """
    Given adjacent-slice difference profile of length (total_len - 1),
    find the longest contiguous stretchable band [start, end) (indices of slices).
    Returns (margin_start, margin_end, diagnostics).
    """
    n = total_len
    if n < 6:
        return 1, 1, {"used_tolerance": 0.0, "band_length": max(1, n - 2), "fallback": 1.0}

    # Estimate noise floor from middle 40% of the profile
    mid_lo = max(0, int(len(delta_profile) * 0.30))
    mid_hi = min(len(delta_profile), max(mid_lo + 1, int(len(delta_profile) * 0.70)))
    mid_slice = delta_profile[mid_lo:mid_hi]
    noise_floor = float(np.percentile(mid_slice, 25)) if len(mid_slice) > 0 else 0.0

    if tolerance is None or tolerance < 0:
        # Adaptive threshold: noise floor + 4.5 (handles subtle AI grain while catching bevels)
        tol = max(4.5, noise_floor * 2.2 + 3.0)
    else:
        tol = float(tolerance)

    best_start, best_end = -1, -1
    used_tol = tol
    fallback = 0.0

    # Try base tolerance, then gently relax if no valid band found
    for mult in (1.0, 1.5, 2.5, 4.0):
        t = tol * mult
        low = delta_profile <= t
        # Find longest contiguous True run in low
        runs: List[Tuple[int, int]] = []
        i = 0
        m = len(low)
        while i < m:
            if low[i]:
                j = i
                while j < m and low[j]:
                    j += 1
                # Pair indices [i, j) correspond to slices [i, j] (inclusive), so [i, j+1)
                runs.append((i, j + 1))
                i = j
            else:
                i += 1
        # Filter runs that leave at least min_margin on both sides (when possible)
        valid_runs = [
            (s, e) for (s, e) in runs
            if (e - s) >= 2 and s >= min_margin and (n - e) >= min_margin
        ]
        if not valid_runs:
            valid_runs = [(s, e) for (s, e) in runs if (e - s) >= 2]
        if valid_runs:
            # Prefer longest run; tie-break by proximity to center
            center = n / 2.0
            valid_runs.sort(key=lambda r: (-(r[1] - r[0]), abs((r[0] + r[1]) / 2.0 - center)))
            best_start, best_end = valid_runs[0]
            used_tol = t
            if mult > 1.0:
                fallback = 1.0
            break

    if best_start < 0:
        # Ultimate safe fallback: 1/3 margins
        m_start = max(1, n // 3)
        m_end = max(1, n // 3)
        return m_start, m_end, {
            "used_tolerance": round(used_tol, 3),
            "noise_floor": round(noise_floor, 3),
            "band_length": float(n - m_start - m_end),
            "fallback": 2.0,
        }

    margin_start = max(1, min(best_start, n - 3))
    margin_end = max(1, min(n - best_end, n - margin_start - 2))
    return int(margin_start), int(margin_end), {
        "used_tolerance": round(used_tol, 3),
        "noise_floor": round(noise_floor, 3),
        "band_length": float(n - margin_start - margin_end),
        "fallback": fallback,
    }


def detect_nine_slice_margins(
    rgba: np.ndarray,
    tolerance: Optional[float] = None,
    smooth_sigma: float = 0.8,
    percentile: float = 95.0,
    symmetric: bool = False,
) -> Tuple[Dict[str, int], Dict[str, object]]:
    """
    Auto-detect 9-slice left/right/top/bottom margins using smoothed adjacent
    row/column high-percentile RGBA gradient profiles.
    """
    h, w, _ = rgba.shape
    arr = rgba.astype(np.float32)

    # Premultiply RGB by alpha for analysis so transparent RGB differences don't skew gradients
    alpha_f = arr[..., 3:4] / 255.0
    premul = np.concatenate([arr[..., :3] * alpha_f, arr[..., 3:4]], axis=-1)

    if smooth_sigma > 0:
        smoothed = np.empty_like(premul)
        for c in range(4):
            smoothed[..., c] = ndimage.gaussian_filter(premul[..., c], sigma=smooth_sigma)
    else:
        smoothed = premul

    # Adjacent column differences along X: shape (H, W-1)
    dx_chan = np.abs(np.diff(smoothed, axis=1))
    dx_pix = np.max(dx_chan, axis=-1)  # L-infinity across RGBA per pixel
    col_profile = np.percentile(dx_pix, percentile, axis=0)

    # Adjacent row differences along Y: shape (H-1, W)
    dy_chan = np.abs(np.diff(smoothed, axis=0))
    dy_pix = np.max(dy_chan, axis=-1)
    row_profile = np.percentile(dy_pix, percentile, axis=1)

    left, right, diag_x = _detect_uniform_band_1d(col_profile, w, tolerance=tolerance)
    top, bottom, diag_y = _detect_uniform_band_1d(row_profile, h, tolerance=tolerance)

    if symmetric:
        lr = min(max(left, right), (w - 2) // 2)
        tb = min(max(top, bottom), (h - 2) // 2)
        left, right = lr, lr
        top, bottom = tb, tb

    margins = {"left": int(left), "right": int(right), "top": int(top), "bottom": int(bottom)}
    diagnostics = {"x": diag_x, "y": diag_y}
    return margins, diagnostics


def trim_nine_slice_center(
    rgba: np.ndarray,
    margins: Dict[str, int],
    keep_center: int = 4,
    stabilize_center: bool = True,
) -> Tuple[np.ndarray, bool]:
    """
    Shrink redundant stretchable center rows/columns down to `keep_center` pixels
    while preserving the 4 corners and 4 border strips intact.
    """
    h, w, _ = rgba.shape
    l, r, t, b = margins["left"], margins["right"], margins["top"], margins["bottom"]
    center_w = w - l - r
    center_h = h - t - b
    kc = max(2, int(keep_center))

    trimmed = False
    work = rgba

    # Trim horizontally
    if center_w > kc:
        mid_x = l + center_w // 2
        if stabilize_center:
            med_col = np.round(np.median(work[:, l:w - r, :], axis=1, keepdims=True)).astype(np.uint8)
            mid_strip = np.repeat(med_col, kc, axis=1)
        else:
            x0 = mid_x - kc // 2
            mid_strip = work[:, x0:x0 + kc, :]
        work = np.concatenate([work[:, :l, :], mid_strip, work[:, w - r:, :]], axis=1)
        trimmed = True

    # Trim vertically
    if center_h > kc:
        mid_y = t + center_h // 2
        if stabilize_center:
            med_row = np.round(np.median(work[t:h - b, :, :], axis=0, keepdims=True)).astype(np.uint8)
            mid_strip = np.repeat(med_row, kc, axis=0)
        else:
            y0 = mid_y - kc // 2
            mid_strip = work[y0:y0 + kc, :, :]
        work = np.concatenate([work[:t, :, :], mid_strip, work[h - b:, :, :]], axis=0)
        trimmed = True

    return work, trimmed


def generate_godot_stylebox_tres(
    res_texture_path: str,
    margins: Dict[str, int],
    content_margins: Optional[Dict[str, int]] = None,
    axis_stretch_h: int = 0,
    axis_stretch_v: int = 0,
) -> str:
    """Generate a valid Godot 4 StyleBoxTexture (.tres, format=3) resource file."""
    cm = content_margins or margins
    lines = [
        '[gd_resource type="StyleBoxTexture" load_steps=2 format=3]',
        "",
        f'[ext_resource type="Texture2D" path="{res_texture_path}" id="1_ui9s"]',
        "",
        "[resource]",
        'texture = ExtResource("1_ui9s")',
        f'texture_margin_left = {float(margins["left"]):.1f}',
        f'texture_margin_top = {float(margins["top"]):.1f}',
        f'texture_margin_right = {float(margins["right"]):.1f}',
        f'texture_margin_bottom = {float(margins["bottom"]):.1f}',
        f'content_margin_left = {float(cm["left"]):.1f}',
        f'content_margin_top = {float(cm["top"]):.1f}',
        f'content_margin_right = {float(cm["right"]):.1f}',
        f'content_margin_bottom = {float(cm["bottom"]):.1f}',
        f"axis_stretch_horizontal = {int(axis_stretch_h)}",
        f"axis_stretch_vertical = {int(axis_stretch_v)}",
        "",
    ]
    return "\n".join(lines)


def process_nine_slice(
    input_path: Path,
    output_dir: Path,
    name: Optional[str] = None,
    remove_bg: str = "auto",
    bg_tolerance: float = 28.0,
    trim_alpha: bool = True,
    tolerance: Optional[float] = None,
    symmetric: bool = False,
    trim_center: bool = False,
    keep_center: int = 4,
    content_inset: int = 0,
    res_prefix: str = "res://ui",
    axis_stretch_h: int = 0,
    axis_stretch_v: int = 0,
) -> Dict[str, object]:
    """Run full 9-slice pipeline on a single UI panel image."""
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = name or input_path.stem

    img = Image.open(input_path).convert("RGBA")
    rgba = np.array(img, dtype=np.uint8)
    orig_h, orig_w = rgba.shape[:2]

    bg_info: Dict[str, object] = {"bg_removed": False}
    if remove_bg == "auto":
        rgba, bg_info = remove_background_border_bfs(rgba, tolerance=bg_tolerance)
    elif remove_bg != "off":
        r, g, b, _ = parse_hex_color(remove_bg)
        rgba, bg_info = remove_background_border_bfs(rgba, bg_color=(r, g, b), tolerance=bg_tolerance)
    else:
        rgba = clean_alpha_hygiene(rgba)

    crop_bbox = (0, 0, orig_w, orig_h)
    if trim_alpha:
        rgba, crop_bbox = trim_transparent_bbox(rgba)

    pre_trim_h, pre_trim_w = rgba.shape[:2]
    margins, diagnostics = detect_nine_slice_margins(
        rgba, tolerance=tolerance, symmetric=symmetric
    )

    was_trimmed = False
    out_rgba = rgba
    if trim_center:
        out_rgba, was_trimmed = trim_nine_slice_center(rgba, margins, keep_center=keep_center)

    out_h, out_w = out_rgba.shape[:2]
    png_name = f"{stem}_9slice.png"
    json_name = f"{stem}_9slice.json"
    tres_name = f"{stem}_9slice.tres"

    png_path = output_dir / png_name
    json_path = output_dir / json_name
    tres_path = output_dir / tres_name

    Image.fromarray(out_rgba, mode="RGBA").save(png_path, format="PNG", optimize=True)

    content_margins = {
        k: max(0, v + int(content_inset)) for k, v in margins.items()
    }
    res_tex_path = f"{res_prefix.rstrip('/')}/{png_name}"
    tres_text = generate_godot_stylebox_tres(
        res_texture_path=res_tex_path,
        margins=margins,
        content_margins=content_margins,
        axis_stretch_h=axis_stretch_h,
        axis_stretch_v=axis_stretch_v,
    )
    tres_path.write_text(tres_text, encoding="utf-8")

    # Unity TextureImporter.spriteBorder is Vector4(X=left, Y=bottom, Z=right, W=top)
    unity_border_vec4 = [
        margins["left"],
        margins["bottom"],
        margins["right"],
        margins["top"],
    ]

    pixels_saved = 1.0 - (out_w * out_h) / max(1, pre_trim_w * pre_trim_h)
    metadata: Dict[str, object] = {
        "source_file": str(input_path),
        "output_png": str(png_path),
        "output_tres": str(tres_path),
        "source_size": [orig_w, orig_h],
        "cropped_size": [pre_trim_w, pre_trim_h],
        "crop_bbox": list(crop_bbox),
        "output_size": [out_w, out_h],
        "margins": margins,
        "content_margins": content_margins,
        "trimmed_center": was_trimmed,
        "pixels_saved_ratio": round(float(pixels_saved), 4),
        "background": bg_info,
        "diagnostics": diagnostics,
        "godot_stylebox_texture": {
            "resource_path": res_tex_path,
            "texture_margin_left": margins["left"],
            "texture_margin_top": margins["top"],
            "texture_margin_right": margins["right"],
            "texture_margin_bottom": margins["bottom"],
        },
        "unity_sprite_border": {
            "x_left": margins["left"],
            "y_bottom": margins["bottom"],
            "z_right": margins["right"],
            "w_top": margins["top"],
            "vector4": unity_border_vec4,
        },
    }
    json_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


# ---------------------------------------------------------------------------
# 2. Icon Pack Batch Normalization
# ---------------------------------------------------------------------------

def _alpha_composite(bottom: np.ndarray, top: np.ndarray) -> np.ndarray:
    """Porter-Duff source-over alpha compositing of two uint8 RGBA arrays."""
    b = bottom.astype(np.float32) / 255.0
    t = top.astype(np.float32) / 255.0
    ta = t[..., 3:4]
    ba = b[..., 3:4]
    out_a = ta + ba * (1.0 - ta)
    safe_a = np.where(out_a > 1e-6, out_a, 1.0)
    out_rgb = (t[..., :3] * ta + b[..., :3] * ba * (1.0 - ta)) / safe_a
    out_rgb = np.where(out_a > 1e-6, out_rgb, 0.0)
    out = np.concatenate([out_rgb, out_a], axis=-1)
    return np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)


def apply_outline_and_shadow(
    canvas: np.ndarray,
    outline_width: float = 0.0,
    outline_color: Tuple[int, int, int, int] = (20, 16, 24, 255),
    shadow_offset: Tuple[int, int] = (0, 0),
    shadow_blur: float = 0.0,
    shadow_opacity: float = 0.0,
    pixel_art: bool = False,
) -> np.ndarray:
    """Composite crisp EDT outer outline and soft drop shadow underneath an icon."""
    h, w, _ = canvas.shape
    result = np.zeros_like(canvas)
    alpha_f = canvas[..., 3].astype(np.float32) / 255.0

    # Base mask for silhouette (include outline in shadow cast if outline exists)
    outline_layer: Optional[np.ndarray] = None
    if outline_width > 0:
        solid = canvas[..., 3] >= 128
        if np.any(solid):
            edt = ndimage.distance_transform_edt(~solid)
            if pixel_art:
                oa = (edt <= outline_width).astype(np.float32)
            else:
                # 1px anti-aliased falloff at outer boundary of stroke
                oa = np.clip(outline_width + 0.5 - edt, 0.0, 1.0)
            outline_layer = np.zeros((h, w, 4), dtype=np.uint8)
            outline_layer[..., 0] = outline_color[0]
            outline_layer[..., 1] = outline_color[1]
            outline_layer[..., 2] = outline_color[2]
            outline_layer[..., 3] = np.clip(
                np.round(oa * (outline_color[3] / 255.0) * 255.0), 0, 255
            ).astype(np.uint8)

    # 1. Drop shadow underneath everything
    if shadow_opacity > 0 and (shadow_blur > 0 or shadow_offset != (0, 0)):
        cast_alpha = alpha_f
        if outline_layer is not None:
            cast_alpha = np.maximum(cast_alpha, outline_layer[..., 3].astype(np.float32) / 255.0)
        dx, dy = shadow_offset
        shifted = ndimage.shift(cast_alpha, shift=(dy, dx), order=1, mode="constant", cval=0.0)
        if shadow_blur > 0 and not pixel_art:
            shifted = ndimage.gaussian_filter(shifted, sigma=shadow_blur)
        shadow_layer = np.zeros((h, w, 4), dtype=np.uint8)
        shadow_layer[..., 3] = np.clip(
            np.round(shifted * shadow_opacity * 255.0), 0, 255
        ).astype(np.uint8)
        result = _alpha_composite(result, shadow_layer)

    # 2. Outline underneath icon
    if outline_layer is not None:
        result = _alpha_composite(result, outline_layer)

    # 3. Original icon on top
    result = _alpha_composite(result, canvas)
    return clean_alpha_hygiene(result, alpha_cutoff=6)


def compute_foreground_luma(rgba: np.ndarray, alpha_thresh: int = 128) -> float:
    """Compute median Rec.709 perceptual luminance (0-255) of opaque foreground pixels."""
    mask = rgba[..., 3] >= alpha_thresh
    if not np.any(mask):
        return 128.0
    rgb = rgba[mask, :3].astype(np.float32)
    luma = 0.2126 * rgb[:, 0] + 0.7152 * rgb[:, 1] + 0.0722 * rgb[:, 2]
    return float(np.median(luma))


def adjust_foreground_brightness(rgba: np.ndarray, gain: float) -> np.ndarray:
    """Scale foreground RGB brightness smoothly without clipping alpha."""
    if abs(gain - 1.0) < 1e-3:
        return rgba
    out = rgba.copy()
    mask = out[..., 3] > 0
    rgb = out[mask, :3].astype(np.float32) * float(gain)
    out[mask, :3] = np.clip(np.round(rgb), 0, 255).astype(np.uint8)
    return out


def slice_grid_sheet(rgba: np.ndarray, cols: int, rows: int) -> List[Tuple[str, np.ndarray]]:
    """Slice an image into a cols x rows grid, returning [(name, cell_rgba), ...]."""
    h, w, _ = rgba.shape
    cells: List[Tuple[str, np.ndarray]] = []
    for r in range(rows):
        y0 = int(round(r * h / rows))
        y1 = int(round((r + 1) * h / rows))
        for c in range(cols):
            x0 = int(round(c * w / cols))
            x1 = int(round((c + 1) * w / cols))
            cells.append((f"icon_r{r}_c{c}", rgba[y0:y1, x0:x1].copy()))
    return cells


def normalize_single_icon(
    rgba: np.ndarray,
    size: int = 128,
    padding: float = 0.14,
    remove_bg: str = "auto",
    bg_tolerance: float = 28.0,
    optical_weight: float = 0.5,
    outline_width: float = 0.0,
    outline_color: Tuple[int, int, int, int] = (20, 16, 24, 255),
    shadow_offset: Tuple[int, int] = (0, 0),
    shadow_blur: float = 0.0,
    shadow_opacity: float = 0.0,
    pixel_art: bool = False,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """
    Normalize a single raw icon cell:
    1. Border-BFS background removal & alpha hygiene
    2. Tight crop to foreground
    3. Uniform fit inside safe-area box (reserving room for outline/shadow)
    4. Optical (visual-weight) + geometric blended centering clamped to safe area
    5. Crisp EDT outline & drop shadow
    """
    bg_info: Dict[str, object] = {"bg_removed": False}
    if remove_bg == "auto":
        cleaned, bg_info = remove_background_border_bfs(rgba, tolerance=bg_tolerance)
    elif remove_bg != "off":
        r, g, b, _ = parse_hex_color(remove_bg)
        cleaned, bg_info = remove_background_border_bfs(rgba, bg_color=(r, g, b), tolerance=bg_tolerance)
    else:
        cleaned = clean_alpha_hygiene(rgba)

    cropped, crop_bbox = trim_transparent_bbox(cleaned)
    ch, cw = cropped.shape[:2]

    # Reserve extra margin for outline and shadow so effects never clip at canvas edge
    effect_margin = math.ceil(outline_width + max(abs(shadow_offset[0]), abs(shadow_offset[1])) + shadow_blur * 2.0)
    pad_px = max(int(round(size * padding)), effect_margin + 2)
    safe_span = max(8, size - 2 * pad_px)

    scale = safe_span / max(1, max(cw, ch))
    new_w = max(1, int(round(cw * scale)))
    new_h = max(1, int(round(ch * scale)))

    resample = Image.Resampling.NEAREST if pixel_art else Image.Resampling.LANCZOS
    resized = np.array(
        Image.fromarray(cropped, mode="RGBA").resize((new_w, new_h), resample=resample),
        dtype=np.uint8,
    )
    resized = clean_alpha_hygiene(resized, alpha_cutoff=8)

    # Geometric center vs alpha-weighted visual center of mass
    alpha_w = resized[..., 3].astype(np.float64)
    total_mass = float(alpha_w.sum())
    geo_cx, geo_cy = (new_w - 1) / 2.0, (new_h - 1) / 2.0
    if total_mass > 0:
        yy, xx = np.indices((new_h, new_w), dtype=np.float64)
        mass_cx = float((xx * alpha_w).sum() / total_mass)
        mass_cy = float((yy * alpha_w).sum() / total_mass)
    else:
        mass_cx, mass_cy = geo_cx, geo_cy

    ow = float(np.clip(optical_weight, 0.0, 1.0))
    anchor_x = (1.0 - ow) * geo_cx + ow * mass_cx
    anchor_y = (1.0 - ow) * geo_cy + ow * mass_cy

    canvas_center = (size - 1) / 2.0
    paste_x = int(round(canvas_center - anchor_x))
    paste_y = int(round(canvas_center - anchor_y))

    # Clamp paste coordinates so icon stays strictly inside safe area
    min_pos = pad_px
    max_x = max(min_pos, size - pad_px - new_w)
    max_y = max(min_pos, size - pad_px - new_h)
    paste_x = int(np.clip(paste_x, min_pos, max_x))
    paste_y = int(np.clip(paste_y, min_pos, max_y))

    canvas = np.zeros((size, size, 4), dtype=np.uint8)
    canvas[paste_y:paste_y + new_h, paste_x:paste_x + new_w] = resized

    # Apply outline & drop shadow
    final_canvas = apply_outline_and_shadow(
        canvas,
        outline_width=outline_width,
        outline_color=outline_color,
        shadow_offset=shadow_offset,
        shadow_blur=shadow_blur,
        shadow_opacity=shadow_opacity,
        pixel_art=pixel_art,
    )

    # Measure final centroid & alpha hygiene
    fa = final_canvas[..., 3].astype(np.float64)
    fmass = float(fa.sum())
    if fmass > 0:
        yy, xx = np.indices((size, size), dtype=np.float64)
        final_cx = float((xx * fa).sum() / fmass)
        final_cy = float((yy * fa).sum() / fmass)
    else:
        final_cx = final_cy = canvas_center

    zero_mask = final_canvas[..., 3] == 0
    max_dirty_rgb = int(final_canvas[zero_mask, :3].max()) if np.any(zero_mask) else 0
    border_max_alpha = int(max(
        final_canvas[:2, :, 3].max(),
        final_canvas[-2:, :, 3].max(),
        final_canvas[:, :2, 3].max(),
        final_canvas[:, -2:, 3].max(),
    ))

    metrics: Dict[str, object] = {
        "crop_bbox": list(crop_bbox),
        "scale_factor": round(float(scale), 4),
        "resized_wh": [new_w, new_h],
        "paste_xy": [paste_x, paste_y],
        "final_centroid": [round(final_cx, 2), round(final_cy, 2)],
        "centroid_offset_px": round(float(math.hypot(final_cx - canvas_center, final_cy - canvas_center)), 2),
        "border_max_alpha": border_max_alpha,
        "max_dirty_rgb_on_alpha0": max_dirty_rgb,
        "foreground_luma": round(compute_foreground_luma(canvas), 2),
        "background": bg_info,
    }
    return final_canvas, metrics


def process_icon_pack(
    input_path: Path,
    output_dir: Path,
    grid: Optional[str] = None,
    size: int = 128,
    padding: float = 0.14,
    remove_bg: str = "auto",
    bg_tolerance: float = 28.0,
    optical_weight: float = 0.5,
    outline_width: float = 0.0,
    outline_color: str = "#141018",
    shadow_offset: str = "0,0",
    shadow_blur: float = 0.0,
    shadow_opacity: float = 0.0,
    match_brightness: bool = False,
    target_luma: Optional[float] = None,
    pixel_art: bool = False,
) -> Dict[str, object]:
    """Batch-normalize a folder of icon images or a CxR grid sheet."""
    output_dir.mkdir(parents=True, exist_ok=True)
    o_color = parse_hex_color(outline_color)
    sx, sy = (int(v.strip()) for v in shadow_offset.split(","))

    raw_items: List[Tuple[str, np.ndarray]] = []
    if input_path.is_dir():
        exts = {".png", ".webp", ".jpg", ".jpeg"}
        files = sorted(p for p in input_path.iterdir() if p.is_file() and p.suffix.lower() in exts)
        for f in files:
            raw_items.append((f.stem, np.array(Image.open(f).convert("RGBA"), dtype=np.uint8)))
    else:
        sheet = np.array(Image.open(input_path).convert("RGBA"), dtype=np.uint8)
        if grid:
            m = re.match(r"^\s*(\d+)\s*[xX]\s*(\d+)\s*$", grid)
            if not m:
                raise ValueError(f"Invalid --grid format '{grid}', expected CxR (e.g. 2x2 or 4x4)")
            cols, rows = int(m.group(1)), int(m.group(2))
            raw_items = slice_grid_sheet(sheet, cols, rows)
        else:
            raw_items = [(input_path.stem, sheet)]

    if not raw_items:
        raise ValueError(f"No icon images found at {input_path}")

    # Pass 1: Background removal & pre-brightness measurement (if matching brightness)
    pre_cleaned: List[Tuple[str, np.ndarray, float]] = []
    for item_name, arr in raw_items:
        if match_brightness:
            if remove_bg == "auto":
                c_arr, _ = remove_background_border_bfs(arr, tolerance=bg_tolerance)
            elif remove_bg != "off":
                r, g, b, _ = parse_hex_color(remove_bg)
                c_arr, _ = remove_background_border_bfs(arr, bg_color=(r, g, b), tolerance=bg_tolerance)
            else:
                c_arr = clean_alpha_hygiene(arr)
            luma = compute_foreground_luma(c_arr)
            pre_cleaned.append((item_name, c_arr, luma))
        else:
            pre_cleaned.append((item_name, arr, 0.0))

    ref_luma: Optional[float] = None
    if match_brightness:
        lumas = [x[2] for x in pre_cleaned if x[2] > 5.0]
        ref_luma = float(target_luma) if target_luma is not None else (float(np.median(lumas)) if lumas else 128.0)

    manifest_icons: List[Dict[str, object]] = []
    for item_name, arr, luma in pre_cleaned:
        gain = 1.0
        eff_remove_bg = remove_bg
        if match_brightness and ref_luma is not None and luma > 5.0:
            gain = float(np.clip(ref_luma / luma, 0.78, 1.28))
            arr = adjust_foreground_brightness(arr, gain)
            eff_remove_bg = "off"  # already background-removed in pass 1

        norm_rgba, metrics = normalize_single_icon(
            arr,
            size=size,
            padding=padding,
            remove_bg=eff_remove_bg,
            bg_tolerance=bg_tolerance,
            optical_weight=optical_weight,
            outline_width=outline_width,
            outline_color=o_color,
            shadow_offset=(sx, sy),
            shadow_blur=shadow_blur,
            shadow_opacity=shadow_opacity,
            pixel_art=pixel_art,
        )
        out_path = output_dir / f"{item_name}.png"
        Image.fromarray(norm_rgba, mode="RGBA").save(out_path, format="PNG", optimize=True)
        metrics["name"] = item_name
        metrics["output_png"] = str(out_path)
        metrics["brightness_gain"] = round(gain, 4)
        manifest_icons.append(metrics)

    manifest = {
        "input": str(input_path),
        "output_dir": str(output_dir),
        "count": len(manifest_icons),
        "canvas_size": [size, size],
        "padding": padding,
        "match_brightness": match_brightness,
        "reference_luma": round(ref_luma, 2) if ref_luma is not None else None,
        "icons": manifest_icons,
    }
    (output_dir / "icons_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest


# ---------------------------------------------------------------------------
# 3. Synthetic Self-Test
# ---------------------------------------------------------------------------

def _make_synthetic_ornate_frame(
    w: int = 256,
    h: int = 160,
    left: int = 30,
    right: int = 30,
    top: int = 26,
    bottom: int = 34,
    seed: int = 42,
) -> np.ndarray:
    """Create a realistic ornate UI panel with known exact 9-slice margins + AI-like micro-noise."""
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 4), dtype=np.float32)

    # Outer transparent margin = 0; panel occupies full w x h with rounded corners
    yy, xx = np.indices((h, w), dtype=np.float32)

    # Base interior fill (deep navy slate)
    img[..., 0] = 36.0
    img[..., 1] = 44.0
    img[..., 2] = 64.0
    img[..., 3] = 255.0

    # Straight horizontal top/bottom borders (uniform across x in [left, w-right))
    # Top bevel gradient along Y only
    for y in range(top):
        t = y / max(1, top - 1)
        img[y, :, 0] = 185.0 - 95.0 * t
        img[y, :, 1] = 148.0 - 75.0 * t
        img[y, :, 2] = 74.0 - 30.0 * t
    # Bottom bevel gradient along Y only
    for k in range(bottom):
        y = h - 1 - k
        t = k / max(1, bottom - 1)
        img[y, :, 0] = 120.0 - 45.0 * t
        img[y, :, 1] = 92.0 - 35.0 * t
        img[y, :, 2] = 48.0 - 15.0 * t

    # Straight vertical left/right borders (uniform across y in [top, h-bottom))
    for x in range(left):
        t = x / max(1, left - 1)
        img[top:h - bottom, x, 0] = 170.0 - 85.0 * t
        img[top:h - bottom, x, 1] = 134.0 - 65.0 * t
        img[top:h - bottom, x, 2] = 68.0 - 25.0 * t
    for k in range(right):
        x = w - 1 - k
        t = k / max(1, right - 1)
        img[top:h - bottom, x, 0] = 135.0 - 55.0 * t
        img[top:h - bottom, x, 1] = 104.0 - 42.0 * t
        img[top:h - bottom, x, 2] = 54.0 - 18.0 * t

    # Ornate corner medallions inside all 4 corner boxes
    corners = [
        (left * 0.5, top * 0.5),
        (w - right * 0.5, top * 0.5),
        (left * 0.5, h - bottom * 0.5),
        (w - right * 0.5, h - bottom * 0.5),
    ]
    for cx, cy in corners:
        r2 = (xx - cx) ** 2 + (yy - cy) ** 2
        gem = r2 <= 64.0
        img[gem, 0] = 235.0
        img[gem, 1] = 85.0
        img[gem, 2] = 70.0
        ring = (r2 > 64.0) & (r2 <= 110.0)
        img[ring, 0] = 245.0
        img[ring, 1] = 212.0
        img[ring, 2] = 120.0

    # Cut rounded outer corners (radius 10px)
    r_corner = 10.0
    for cx, cy in [(r_corner, r_corner), (w - 1 - r_corner, r_corner),
                   (r_corner, h - 1 - r_corner), (w - 1 - r_corner, h - 1 - r_corner)]:
        in_quad = (
            ((xx < r_corner) if cx < w / 2 else (xx > w - 1 - r_corner))
            & ((yy < r_corner) if cy < h / 2 else (yy > h - 1 - r_corner))
        )
        outside = in_quad & (((xx - cx) ** 2 + (yy - cy) ** 2) > r_corner ** 2)
        img[outside, :] = 0.0

    # Add realistic AI micro-noise (±1.5 RGB) on opaque pixels
    opaque = img[..., 3] > 0
    noise = rng.normal(0.0, 1.2, size=(h, w, 3))
    img[opaque, :3] += noise[opaque]

    return np.clip(np.round(img), 0, 255).astype(np.uint8)


def _make_synthetic_messy_icon_sheet(seed: int = 99) -> np.ndarray:
    """Create a noisy 512x512 2x2 RPG icon sheet with inconsistent scales, offsets & brightness."""
    rng = np.random.default_rng(seed)
    h, w = 512, 512
    # Opaque noisy slate background (#2e3440 + Gaussian noise)
    bg = np.zeros((h, w, 4), dtype=np.float32)
    bg[..., 0] = 46.0
    bg[..., 1] = 52.0
    bg[..., 2] = 64.0
    bg[..., 3] = 255.0
    bg[..., :3] += rng.normal(0.0, 3.0, size=(h, w, 3))

    yy, xx = np.indices((256, 256), dtype=np.float32)

    # Cell (0,0): Small dim potion shifted top-left
    c00 = bg[0:256, 0:256].copy()
    body = ((xx - 88) ** 2 + (yy - 102) ** 2) <= 28 ** 2
    neck = (xx >= 80) & (xx <= 96) & (yy >= 58) & (yy <= 80)
    c00[body, :3] = [140, 40, 50]
    c00[neck, :3] = [130, 125, 115]
    # Add stray 2x2 noise speckle far from icon
    c00[220:222, 220:222, :3] = [200, 200, 200]
    bg[0:256, 0:256] = c00

    # Cell (0,1): Large bright diagonal sword
    c01 = bg[0:256, 256:512].copy()
    blade = (np.abs((xx - 128) + (yy - 128)) <= 12) & (xx >= 48) & (xx <= 212) & (yy >= 44) & (yy <= 208)
    guard = (np.abs((xx - 86) - (yy - 170)) <= 8) & (np.abs((xx - 86) + (yy - 170)) <= 36)
    c01[blade, :3] = [225, 232, 240]
    c01[guard, :3] = [235, 195, 70]
    bg[0:256, 256:512] = c01

    # Cell (1,0): Medium round shield with dark-slate interior center (tests BFS vs global key!)
    c10 = bg[256:512, 0:256].copy()
    r = np.hypot(xx - 165, yy - 160)
    c10[r <= 58, :3] = [195, 165, 90]
    c10[r <= 44, :3] = [70, 115, 175]
    # Interior emblem sharing exact background color — border-BFS MUST preserve this!
    c10[r <= 14, :3] = [46, 52, 64]
    bg[256:512, 0:256] = c10

    # Cell (1,1): Asymmetric crystal gem shifted right
    c11 = bg[256:512, 256:512].copy()
    diamond = (np.abs(xx - 170) * 1.3 + np.abs(yy - 120)) <= 56
    c11[diamond, :3] = [65, 210, 165]
    highlight = (np.abs(xx - 160) * 1.4 + np.abs(yy - 108)) <= 24
    c11[highlight, :3] = [165, 248, 220]
    bg[256:512, 256:512] = c11

    return np.clip(np.round(bg), 0, 255).astype(np.uint8)


def run_self_test() -> int:
    """Run end-to-end verification of nine-slice & normalize-icons pipelines."""
    with tempfile.TemporaryDirectory(prefix="ui_icon_selftest_") as tmp:
        tmp_dir = Path(tmp)

        # --- Test 1: Nine-Slice Auto-Detection, Center Trimming & Godot .tres ---
        gt_margins = {"left": 30, "right": 30, "top": 26, "bottom": 34}
        frame_rgba = _make_synthetic_ornate_frame(256, 160, **gt_margins)
        frame_path = tmp_dir / "ornate_panel.png"
        Image.fromarray(frame_rgba, mode="RGBA").save(frame_path)

        ns_out = tmp_dir / "nine_slice_out"
        ns_meta = process_nine_slice(
            input_path=frame_path,
            output_dir=ns_out,
            name="ornate_panel",
            remove_bg="off",
            trim_alpha=True,
            trim_center=True,
            keep_center=4,
            res_prefix="res://ui/panels",
        )

        det = ns_meta["margins"]
        margin_errors = {k: abs(int(det[k]) - gt_margins[k]) for k in gt_margins}
        max_margin_err = max(margin_errors.values())
        assert max_margin_err <= 2, f"9-slice margin error > 2px: detected={det}, gt={gt_margins}"

        # Verify output PNG size matches trimmed dimensions
        out_png = Image.open(ns_meta["output_png"])
        exp_w = det["left"] + det["right"] + 4
        exp_h = det["top"] + det["bottom"] + 4
        assert out_png.size == (exp_w, exp_h), f"Trimmed PNG size mismatch: {out_png.size} != {(exp_w, exp_h)}"

        # Verify Godot 4 StyleBoxTexture .tres validity
        tres_text = Path(ns_meta["output_tres"]).read_text(encoding="utf-8")
        assert '[gd_resource type="StyleBoxTexture" load_steps=2 format=3]' in tres_text
        assert '[ext_resource type="Texture2D" path="res://ui/panels/ornate_panel_9slice.png"' in tres_text
        for side in ("left", "top", "right", "bottom"):
            expected_line = f"texture_margin_{side} = {float(det[side]):.1f}"
            assert expected_line in tres_text, f"Missing '{expected_line}' in .tres"

        # Verify Unity spriteBorder Vector4 ordering [L, B, R, T]
        assert ns_meta["unity_sprite_border"]["vector4"] == [
            det["left"], det["bottom"], det["right"], det["top"]
        ]

        # --- Test 2: Messy 2x2 Icon Pack Normalization ---
        sheet_rgba = _make_synthetic_messy_icon_sheet()
        sheet_path = tmp_dir / "messy_icons_2x2.png"
        Image.fromarray(sheet_rgba, mode="RGBA").save(sheet_path)

        icon_out = tmp_dir / "icons_out"
        icon_manifest = process_icon_pack(
            input_path=sheet_path,
            output_dir=icon_out,
            grid="2x2",
            size=128,
            padding=0.14,
            remove_bg="auto",
            bg_tolerance=26.0,
            optical_weight=0.5,
            outline_width=2.0,
            outline_color="#141018",
            shadow_offset="0,3",
            shadow_blur=2.0,
            shadow_opacity=0.45,
            match_brightness=True,
        )

        assert icon_manifest["count"] == 4, f"Expected 4 icons, got {icon_manifest['count']}"
        max_centroid_err = 0.0
        max_border_alpha = 0
        max_dirty_rgb = 0

        for ic in icon_manifest["icons"]:
            p = Path(ic["output_png"])
            assert p.exists(), f"Missing output icon {p}"
            im = Image.open(p)
            assert im.size == (128, 128) and im.mode == "RGBA"
            arr = np.array(im, dtype=np.uint8)
            assert ic["border_max_alpha"] == 0, f"Border not transparent in {ic['name']}: {ic['border_max_alpha']}"
            assert ic["max_dirty_rgb_on_alpha0"] == 0, f"Dirty RGB on alpha=0 in {ic['name']}"
            assert ic["centroid_offset_px"] <= 6.0, f"Icon poorly centered: {ic['name']} offset={ic['centroid_offset_px']}"
            # Verify shield interior emblem (icon_r1_c0) was NOT punched out by border-BFS
            if ic["name"] == "icon_r1_c0":
                assert arr[64, 64, 3] == 255, "Interior background-colored emblem was wrongly punched out!"
            max_centroid_err = max(max_centroid_err, float(ic["centroid_offset_px"]))
            max_border_alpha = max(max_border_alpha, int(ic["border_max_alpha"]))
            max_dirty_rgb = max(max_dirty_rgb, int(ic["max_dirty_rgb_on_alpha0"]))

        summary = {
            "status": "PASSED",
            "nine_slice": {
                "ground_truth_margins": gt_margins,
                "detected_margins": det,
                "margin_errors_px": margin_errors,
                "max_margin_error_px": max_margin_err,
                "source_size": ns_meta["source_size"],
                "trimmed_size": ns_meta["output_size"],
                "pixels_saved_ratio": ns_meta["pixels_saved_ratio"],
                "godot_tres_valid": True,
                "unity_sprite_border_vec4": ns_meta["unity_sprite_border"]["vector4"],
            },
            "normalize_icons": {
                "icons_processed": icon_manifest["count"],
                "canvas_size": icon_manifest["canvas_size"],
                "max_centroid_offset_px": round(max_centroid_err, 2),
                "max_border_alpha": max_border_alpha,
                "max_dirty_rgb_on_alpha0": max_dirty_rgb,
                "interior_bg_color_preserved": True,
                "reference_luma": icon_manifest["reference_luma"],
            },
        }
        print("SELF-TEST PASSED")
        print(json.dumps(summary, indent=2))
        return 0


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Game UI 9-Slice Auto-Slicing & Icon Pack Normalization Pipeline"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # nine-slice
    p_ns = sub.add_parser("nine-slice", help="Auto-detect 9-slice margins, trim center, export PNG/JSON/Godot .tres")
    p_ns.add_argument("input", type=Path, help="Input UI panel image (PNG/WebP/JPG)")
    p_ns.add_argument("-o", "--output-dir", type=Path, required=True, help="Output directory")
    p_ns.add_argument("--name", type=str, default=None, help="Output filename stem (default: input stem)")
    p_ns.add_argument("--remove-bg", type=str, default="auto", help="auto | off | #RRGGBB")
    p_ns.add_argument("--bg-tolerance", type=float, default=28.0, help="Border-BFS color tolerance (0-255)")
    p_ns.add_argument("--no-trim-alpha", action="store_true", help="Do not crop outer transparent padding")
    p_ns.add_argument("--tolerance", type=float, default=None, help="Override gradient tolerance (default: adaptive)")
    p_ns.add_argument("--symmetric", action="store_true", help="Enforce left=right and top=bottom margins")
    p_ns.add_argument("--trim-center", action="store_true", help="Shrink redundant uniform center band")
    p_ns.add_argument("--keep-center", type=int, default=4, help="Center pixels to retain when --trim-center is set")
    p_ns.add_argument("--content-inset", type=int, default=0, help="Extra content_margin inset in px for Godot .tres")
    p_ns.add_argument("--res-prefix", type=str, default="res://ui", help="Godot res:// folder prefix for .tres")
    p_ns.add_argument("--axis-stretch-h", type=int, default=0, choices=[0, 1, 2], help="Godot horizontal stretch (0=Stretch,1=Tile,2=TileFit)")
    p_ns.add_argument("--axis-stretch-v", type=int, default=0, choices=[0, 1, 2], help="Godot vertical stretch (0=Stretch,1=Tile,2=TileFit)")

    # normalize-icons
    p_ic = sub.add_parser("normalize-icons", help="Batch-normalize an icon folder or CxR grid sheet")
    p_ic.add_argument("input", type=Path, help="Input directory of icons OR grid sheet image")
    p_ic.add_argument("-o", "--output-dir", type=Path, required=True, help="Output directory for normalized PNGs")
    p_ic.add_argument("--grid", type=str, default=None, help="Grid layout CxR when input is a sheet (e.g. 2x2, 4x4)")
    p_ic.add_argument("--size", type=int, default=128, help="Output square icon size in px (default: 128)")
    p_ic.add_argument("--padding", type=float, default=0.14, help="Safe-area padding ratio per side (default: 0.14)")
    p_ic.add_argument("--remove-bg", type=str, default="auto", help="auto | off | #RRGGBB")
    p_ic.add_argument("--bg-tolerance", type=float, default=28.0, help="Border-BFS color tolerance (0-255)")
    p_ic.add_argument("--optical-weight", type=float, default=0.5, help="0.0=geometric bbox, 1.0=center of mass (default: 0.5)")
    p_ic.add_argument("--outline-width", type=float, default=0.0, help="Crisp outer outline width in px (0=off)")
    p_ic.add_argument("--outline-color", type=str, default="#141018", help="Outline hex color (default: #141018)")
    p_ic.add_argument("--shadow-offset", type=str, default="0,0", help="Drop shadow X,Y offset in px (e.g. 0,3)")
    p_ic.add_argument("--shadow-blur", type=float, default=0.0, help="Drop shadow Gaussian sigma in px")
    p_ic.add_argument("--shadow-opacity", type=float, default=0.0, help="Drop shadow opacity 0.0-1.0")
    p_ic.add_argument("--match-brightness", action="store_true", help="Normalize foreground median luminance across pack")
    p_ic.add_argument("--target-luma", type=float, default=None, help="Target median luminance (0-255) for --match-brightness")
    p_ic.add_argument("--pixel-art", action="store_true", help="Use nearest-neighbor scaling & hard outlines")

    # self-test
    sub.add_parser("self-test", help="Run synthetic verification for both pipelines")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "self-test":
        return run_self_test()

    if args.command == "nine-slice":
        meta = process_nine_slice(
            input_path=args.input,
            output_dir=args.output_dir,
            name=args.name,
            remove_bg=args.remove_bg,
            bg_tolerance=args.bg_tolerance,
            trim_alpha=not args.no_trim_alpha,
            tolerance=args.tolerance,
            symmetric=args.symmetric,
            trim_center=args.trim_center,
            keep_center=args.keep_center,
            content_inset=args.content_inset,
            res_prefix=args.res_prefix,
            axis_stretch_h=args.axis_stretch_h,
            axis_stretch_v=args.axis_stretch_v,
        )
        print(json.dumps(meta, indent=2))
        return 0

    if args.command == "normalize-icons":
        manifest = process_icon_pack(
            input_path=args.input,
            output_dir=args.output_dir,
            grid=args.grid,
            size=args.size,
            padding=args.padding,
            remove_bg=args.remove_bg,
            bg_tolerance=args.bg_tolerance,
            optical_weight=args.optical_weight,
            outline_width=args.outline_width,
            outline_color=args.outline_color,
            shadow_offset=args.shadow_offset,
            shadow_blur=args.shadow_blur,
            shadow_opacity=args.shadow_opacity,
            match_brightness=args.match_brightness,
            target_luma=args.target_luma,
            pixel_art=args.pixel_art,
        )
        print(json.dumps(manifest, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
