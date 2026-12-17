#!/usr/bin/env python3
"""
2D Horizontal Seamless Parallax Environment Pipeline
====================================================
Converts AI-generated side-scroller environment layers into horizontally
seamless tileable parallax strips with physically inspired Beer-Lambert
atmospheric depth grading, Godot 4 Parallax2D (.tscn) export, and Unity
2D Parallax JSON export.

Subcommands:
  make-horizontal-seamless  1D horizontal wrap via Efros-Freeman DP min-error
                            vertical seam cut + 2-band color matching (RGBA-safe)
  grade-depth               Exponential Beer-Lambert atmospheric fog & aerial
                            perspective desaturation/contrast attenuation
  assemble                  Full multi-layer pipeline: seamless wrap, width
                            alignment, depth grading, scroll_scale computation,
                            Godot 4 Parallax2D .tscn + Unity JSON export
  self-test                 Synthesizes 3-layer test scene & validates pipeline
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
from scipy.ndimage import gaussian_filter, gaussian_filter1d


# ---------------------------------------------------------------------------
# I/O & Color Helpers
# ---------------------------------------------------------------------------

def load_rgba_float(path: str | Path) -> np.ndarray:
    """Load an image as float32 RGBA in [0.0, 1.0], shape (H, W, 4)."""
    img = Image.open(path).convert("RGBA")
    return np.asarray(img, dtype=np.float32) / 255.0


def save_rgba_float(arr: np.ndarray, path: str | Path) -> None:
    """Save float32 RGBA [0.0, 1.0] array as PNG."""
    clipped = np.clip(arr * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(clipped, mode="RGBA").save(path, format="PNG")


def parse_hex_color(hex_str: str) -> np.ndarray:
    """Parse '#RRGGBB' or 'RRGGBB' into float32 RGB [0.0, 1.0]."""
    s = hex_str.strip().lstrip("#")
    if len(s) != 6:
        raise ValueError(f"Expected 6-digit hex color, got '{hex_str}'")
    r = int(s[0:2], 16) / 255.0
    g = int(s[2:4], 16) / 255.0
    b = int(s[4:6], 16) / 255.0
    return np.array([r, g, b], dtype=np.float32)


def has_meaningful_alpha(rgba: np.ndarray, threshold: float = 0.98) -> bool:
    """Return True if the layer contains transparent pixels."""
    return bool(np.any(rgba[:, :, 3] < threshold))


def measure_horizontal_wrap_discontinuity(rgba: np.ndarray) -> float:
    """
    Measure mean L1 discontinuity across the horizontal wrap boundary
    (comparing column W-1 against column 0) in premultiplied RGBA + alpha space.
    Lower is more seamless (0.0 = identical edge columns).
    """
    left = rgba[:, 0, :]
    right = rgba[:, -1, :]
    # Compare premultiplied RGB + weighted alpha so transparent RGB noise doesn't skew
    left_pm = left[:, :3] * left[:, 3:4]
    right_pm = right[:, :3] * right[:, 3:4]
    rgb_diff = np.mean(np.abs(left_pm - right_pm))
    alpha_diff = np.mean(np.abs(left[:, 3] - right[:, 3]))
    return float(rgb_diff + alpha_diff)


def periodic_horizontal_resize(
    rgba: np.ndarray, target_width: int, target_height: Optional[int] = None
) -> np.ndarray:
    """
    Resize a horizontally seamless RGBA image to (target_height, target_width)
    by tiling 3x horizontally before Lanczos resampling and cropping the center,
    preventing boundary filter bleed from breaking horizontal periodicity.
    """
    h, w, _ = rgba.shape
    th = h if target_height is None else target_height
    if w == target_width and h == th:
        return rgba.copy()

    # Work in premultiplied RGB to avoid dark halos around alpha edges
    alpha = rgba[:, :, 3:4]
    pm = np.concatenate([rgba[:, :, :3] * alpha, alpha], axis=-1)
    tiled = np.concatenate([pm, pm, pm], axis=1)

    tiled_u8 = np.clip(tiled * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    pil_img = Image.fromarray(tiled_u8, mode="RGBA")
    resized = pil_img.resize((target_width * 3, th), resample=Image.Resampling.LANCZOS)
    res_arr = np.asarray(resized, dtype=np.float32) / 255.0
    center = res_arr[:, target_width : target_width * 2, :]

    # Un-premultiply safely
    a_out = center[:, :, 3:4]
    rgb_out = np.where(a_out > 1e-4, center[:, :, :3] / np.maximum(a_out, 1e-4), 0.0)
    return np.concatenate([np.clip(rgb_out, 0.0, 1.0), np.clip(a_out, 0.0, 1.0)], axis=-1)


# ---------------------------------------------------------------------------
# 1. Make Horizontal Seamless (1D Efros-Freeman DP Cut + 2-Band Color Match)
# ---------------------------------------------------------------------------

def compute_dp_vertical_seam(
    patch_left: np.ndarray,
    patch_right: np.ndarray,
    margin: int = 2,
    alpha_weight: float = 3.0,
) -> np.ndarray:
    """
    Efros & Freeman (SIGGRAPH 2001) dynamic-programming minimum-error vertical
    boundary cut between two overlapping RGBA strips of shape (H, ov, 4).
    Constrains the seam path to [margin, ov - 1 - margin] so the outer overlap
    boundaries remain pure patch_left (col 0) and pure patch_right (col ov-1).
    """
    h, ov, _ = patch_left.shape
    margin = max(1, min(margin, (ov - 3) // 2))

    # Premultiplied RGB difference + strong alpha mismatch penalty
    a_l = patch_left[:, :, 3:4]
    a_r = patch_right[:, :, 3:4]
    pm_l = patch_left[:, :, :3] * a_l
    pm_r = patch_right[:, :, :3] * a_r

    e_rgb = np.sum((pm_l - pm_r) ** 2, axis=-1)
    e_alpha = alpha_weight * ((patch_left[:, :, 3] - patch_right[:, :, 3]) ** 2)

    # Slight luminance gradient continuity bonus to avoid slicing hard edges
    lum_l = 0.2126 * pm_l[:, :, 0] + 0.7152 * pm_l[:, :, 1] + 0.0722 * pm_l[:, :, 2]
    lum_r = 0.2126 * pm_r[:, :, 0] + 0.7152 * pm_r[:, :, 1] + 0.0722 * pm_r[:, :, 2]
    gx_l = np.gradient(lum_l, axis=1)
    gx_r = np.gradient(lum_r, axis=1)
    e_grad = 0.25 * (gx_l - gx_r) ** 2

    error = e_rgb + e_alpha + e_grad
    # Restrict search band to [margin, ov - 1 - margin]
    sub_err = error[:, margin : ov - margin].copy()
    sub_w = sub_err.shape[1]

    dp = np.empty_like(sub_err)
    back = np.zeros((h, sub_w), dtype=np.int32)
    dp[0] = sub_err[0]

    for y in range(1, h):
        prev = dp[y - 1]
        # Shift prev by -1, 0, +1
        left_shift = np.empty(sub_w, dtype=np.float32)
        left_shift[0] = np.inf
        left_shift[1:] = prev[:-1]

        right_shift = np.empty(sub_w, dtype=np.float32)
        right_shift[-1] = np.inf
        right_shift[:-1] = prev[1:]

        stacked = np.stack([left_shift, prev, right_shift], axis=0)
        best_idx = np.argmin(stacked, axis=0)  # 0 -> x-1, 1 -> x, 2 -> x+1
        dp[y] = sub_err[y] + stacked[best_idx, np.arange(sub_w)]
        back[y] = np.arange(sub_w) + (best_idx - 1)

    seam = np.empty(h, dtype=np.int32)
    curr = int(np.argmin(dp[h - 1]))
    seam[h - 1] = curr + margin
    for y in range(h - 2, -1, -1):
        curr = int(back[y + 1, curr])
        seam[y] = curr + margin

    return seam


def make_horizontal_seamless(
    rgba: np.ndarray,
    overlap_ratio: float = 0.20,
    feather_px: int = 4,
    preserve_width: bool = True,
    alpha_weight: float = 3.0,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Make an RGBA side-scroller layer horizontally seamless (1D horizontal wrap
    only; vertical sky/ground horizon is untouched).

    Algorithm:
      1. Extract right overlap strip A = img[:, W-ov:W] and left overlap strip
         B = img[:, 0:ov].
      2. Run Efros-Freeman DP to find minimum-error vertical cut seam[y] across
         the overlap strip, heavily penalizing alpha mismatches so silhouettes
         route through transparent gaps where available.
      3. Stitch A (left of seam) and B (right of seam) using:
         - Opaque pixels: 2-band frequency-separated blend (wide low-frequency
           color/exposure matching across the full overlap + narrow feather
           along the DP cut for sharp high-frequency detail without ghosting).
         - Alpha-transparent layers: premultiplied-alpha narrow DP feathering
           + smooth low-frequency color-drift matching restricted to visible
           pixels, preserving crisp alpha silhouettes.
      4. Concatenate stitched overlap S with untouched interior body
         img[:, ov:W-ov] -> naturally periodic ring of width W - ov.
      5. Optionally resample periodically back to original width W.
    """
    h, w, _ = rgba.shape
    ov = int(round(w * overlap_ratio))
    ov = max(16, min(ov, w // 3))
    margin = max(2, min(feather_px, ov // 4))

    before_disc = measure_horizontal_wrap_discontinuity(rgba)

    patch_a = rgba[:, w - ov : w, :].copy()  # Connects to body right edge
    patch_b = rgba[:, 0:ov, :].copy()        # Connects to body left edge
    body = rgba[:, ov : w - ov, :].copy()

    seam = compute_dp_vertical_seam(
        patch_a, patch_b, margin=margin, alpha_weight=alpha_weight
    )

    xs = np.arange(ov, dtype=np.float32)[None, :]  # (1, ov)
    seam_f = seam[:, None].astype(np.float32)       # (H, 1)

    # Smooth high-frequency cut mask: 1.0 on left (A), 0.0 on right (B)
    f_px = max(1.0, float(feather_px))
    t_narrow = np.clip((xs - (seam_f - f_px)) / (2.0 * f_px), 0.0, 1.0)
    # Cosine smoothstep for C1 continuity
    mask_narrow = 0.5 * (1.0 + np.cos(np.pi * t_narrow))  # 1 -> 0

    # Wide low-frequency ramp across the overlap (for global exposure/color drift)
    t_wide = np.linspace(0.0, 1.0, ov, dtype=np.float32)[None, :]
    mask_wide = 0.5 * (1.0 + np.cos(np.pi * t_wide))  # 1 at col 0, 0 at col ov-1

    alpha_a = patch_a[:, :, 3:4]
    alpha_b = patch_b[:, :, 3:4]
    pm_a = patch_a[:, :, :3] * alpha_a
    pm_b = patch_b[:, :, :3] * alpha_b

    layer_has_alpha = has_meaningful_alpha(rgba)

    if not layer_has_alpha:
        # Opaque layer (sky / solid backdrop): 2-band Laplacian-style blend
        # Eliminates global horizontal color/luminance drift without ghosting
        sigma = max(4.0, ov / 5.0)
        low_a = np.stack(
            [gaussian_filter(patch_a[:, :, c], sigma=(sigma * 0.5, sigma)) for c in range(3)],
            axis=-1,
        )
        low_b = np.stack(
            [gaussian_filter(patch_b[:, :, c], sigma=(sigma * 0.5, sigma)) for c in range(3)],
            axis=-1,
        )
        high_a = patch_a[:, :, :3] - low_a
        high_b = patch_b[:, :, :3] - low_b

        blended_low = low_a * mask_wide[:, :, None] + low_b * (1.0 - mask_wide[:, :, None])
        blended_high = high_a * mask_narrow[:, :, None] + high_b * (1.0 - mask_narrow[:, :, None])
        stitched_rgb = np.clip(blended_low + blended_high, 0.0, 1.0)
        stitched_alpha = np.ones((h, ov, 1), dtype=np.float32)
    else:
        # Transparent layer (mountains / trees / props):
        # 1) Blend alpha strictly along the narrow DP seam cut to preserve crisp silhouettes
        stitched_alpha = alpha_a * mask_narrow[:, :, None] + alpha_b * (1.0 - mask_narrow[:, :, None])

        # 2) Compute smooth per-row color bias along the seam where both sides are opaque
        row_indices = np.arange(h)
        a_at_seam = patch_a[row_indices, seam, :3]
        b_at_seam = patch_b[row_indices, seam, :3]
        both_vis = (patch_a[row_indices, seam, 3] > 0.25) & (patch_b[row_indices, seam, 3] > 0.25)

        bias = np.zeros((h, 3), dtype=np.float32)
        if np.any(both_vis):
            raw_diff = b_at_seam - a_at_seam  # amount to shift A toward B
            bias[both_vis] = raw_diff[both_vis]
            # Smooth vertically so there are no horizontal banding streaks
            weights = gaussian_filter1d(both_vis.astype(np.float32), sigma=max(2.0, h / 32.0))
            for c in range(3):
                num = gaussian_filter1d(bias[:, c], sigma=max(2.0, h / 32.0))
                bias[:, c] = np.where(weights > 1e-3, num / np.maximum(weights, 1e-3), 0.0)

        # Apply half-bias smoothly across A (0 at col 0 -> +0.5*bias at seam)
        # and -0.5*bias across B (-0.5*bias at seam -> 0 at col ov-1)
        ramp_a = np.clip(xs / np.maximum(seam_f, 1.0), 0.0, 1.0)[:, :, None]
        ramp_b = np.clip((ov - 1 - xs) / np.maximum(ov - 1 - seam_f, 1.0), 0.0, 1.0)[:, :, None]

        adj_a = np.clip(patch_a[:, :, :3] + 0.5 * bias[:, None, :] * ramp_a, 0.0, 1.0)
        adj_b = np.clip(patch_b[:, :, :3] - 0.5 * bias[:, None, :] * ramp_b, 0.0, 1.0)

        # Blend in premultiplied space along the narrow DP cut
        pm_adj_a = adj_a * alpha_a
        pm_adj_b = adj_b * alpha_b
        stitched_pm = pm_adj_a * mask_narrow[:, :, None] + pm_adj_b * (1.0 - mask_narrow[:, :, None])
        stitched_rgb = np.where(
            stitched_alpha > 1e-4,
            stitched_pm / np.maximum(stitched_alpha, 1e-4),
            0.0,
        )
        stitched_rgb = np.clip(stitched_rgb, 0.0, 1.0)
        stitched_alpha = np.clip(stitched_alpha, 0.0, 1.0)

    stitched = np.concatenate([stitched_rgb, stitched_alpha], axis=-1)

    # Assemble periodic ring: [stitched_overlap, untouched_body]
    # Leftmost column of stitched is pure patch_a[:, 0] == img[:, w - ov],
    # which is naturally adjacent to body[:, -1] == img[:, w - ov - 1]!
    out = np.concatenate([stitched, body], axis=1)

    # Circularly roll the periodic ring so the UV 0/1 wrap boundary lands on the
    # lowest-energy adjacent column pair (prevents mipmap/filter seams on sharp silhouettes)
    pm_ring = out[:, :, :3] * out[:, :, 3:4]
    col_diff = (
        np.mean(np.abs(pm_ring - np.roll(pm_ring, 1, axis=1)), axis=(0, 2))
        + np.mean(np.abs(out[:, :, 3] - np.roll(out[:, :, 3], 1, axis=1)), axis=0)
    )
    best_cut_col = int(np.argmin(col_diff))
    if best_cut_col != 0:
        out = np.roll(out, -best_cut_col, axis=1)

    if preserve_width and out.shape[1] != w:
        out = periodic_horizontal_resize(out, target_width=w, target_height=h)

    after_disc = measure_horizontal_wrap_discontinuity(out)
    reduction_pct = (
        (1.0 - after_disc / before_disc) * 100.0 if before_disc > 1e-6 else 100.0
    )

    metrics = {
        "input_width": int(w),
        "output_width": int(out.shape[1]),
        "overlap_px": int(ov),
        "discontinuity_before": round(before_disc, 6),
        "discontinuity_after": round(after_disc, 6),
        "discontinuity_reduction_pct": round(reduction_pct, 2),
        "has_alpha": layer_has_alpha,
    }
    return out, metrics


# ---------------------------------------------------------------------------
# 2. Atmospheric Depth Grading (Beer-Lambert Exponential Fog + Aerial Perspective)
# ---------------------------------------------------------------------------

def grade_atmospheric_depth(
    rgba: np.ndarray,
    depth: float,
    fog_color: np.ndarray,
    fog_density: float = 1.2,
    desaturate: float = 0.35,
    contrast_falloff: float = 0.25,
    height_fog: float = 0.0,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Apply physically inspired Beer-Lambert exponential atmospheric perspective:
      T(d) = exp(-fog_density * depth)
      C_fogged = C_graded * T(d) + C_fog * (1 - T(d))
    Preserves the alpha channel identically.

    Parameters:
      depth: Normalized distance in [0.0, 1.0] (0.0 = camera/near, 1.0 = far horizon).
      fog_color: Float32 RGB [0, 1] in-scattering horizon color.
      fog_density: Extinction coefficient sigma (higher = thicker atmosphere).
      desaturate: Max chroma attenuation factor as fog approaches 1.0.
      contrast_falloff: Max contrast compression toward mid-luminance.
      height_fog: Optional [0.0, 1.0] vertical mist pooling toward the bottom/horizon.
    """
    d = float(np.clip(depth, 0.0, 1.0))
    rgb = rgba[:, :, :3].copy()
    alpha = rgba[:, :, 3:4].copy()

    # Beer-Lambert transmittance
    transmittance = math.exp(-fog_density * d)
    fog_amount = 1.0 - transmittance

    if height_fog > 0.0:
        h = rgba.shape[0]
        # Vertical gradient: 0 at top, 1 at bottom (horizon mist)
        y_grad = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
        local_density = fog_density * d * (1.0 + height_fog * y_grad)
        t_map = np.exp(-local_density)
        f_map = 1.0 - t_map
    else:
        t_map = np.float32(transmittance)
        f_map = np.float32(fog_amount)

    # 1. Perceptual luminance & aerial desaturation
    lum = (
        0.2126 * rgb[:, :, 0:1]
        + 0.7152 * rgb[:, :, 1:2]
        + 0.0722 * rgb[:, :, 2:3]
    )
    sat_factor = 1.0 - desaturate * f_map
    rgb = lum + (rgb - lum) * sat_factor

    # 2. Local contrast attenuation toward mean visible luminance
    vis_mask = rgba[:, :, 3] > 0.1
    pivot = float(np.mean(lum[vis_mask])) if np.any(vis_mask) else 0.5
    contrast_factor = 1.0 - contrast_falloff * f_map
    rgb = pivot + (rgb - pivot) * contrast_factor

    # 3. Beer-Lambert in-scattering blend
    fog_c = fog_color.reshape(1, 1, 3)
    rgb = rgb * t_map + fog_c * f_map

    # Keep transparent pixels clean (0 RGB where alpha == 0)
    rgb = np.where(alpha > 1e-4, np.clip(rgb, 0.0, 1.0), 0.0)
    out = np.concatenate([rgb, alpha], axis=-1)

    metrics = {
        "depth": round(d, 4),
        "transmittance": round(transmittance, 4),
        "fog_amount": round(fog_amount, 4),
        "fog_color_hex": "#{:02x}{:02x}{:02x}".format(
            int(round(float(fog_color[0]) * 255)),
            int(round(float(fog_color[1]) * 255)),
            int(round(float(fog_color[2]) * 255)),
        ),
    }
    return out, metrics


def sample_horizon_fog_color(sky_rgba: np.ndarray) -> np.ndarray:
    """Sample median RGB from the lower-middle horizon band of the sky layer."""
    h = sky_rgba.shape[0]
    y0 = int(h * 0.55)
    y1 = max(y0 + 1, int(h * 0.85))
    band = sky_rgba[y0:y1, :, :3]
    return np.median(band.reshape(-1, 3), axis=0).astype(np.float32)


# ---------------------------------------------------------------------------
# 3. Multi-Layer Assembly & Engine Exporters (Godot 4 Parallax2D + Unity JSON)
# ---------------------------------------------------------------------------

def sanitize_node_name(name: str) -> str:
    """Convert a filename stem into a clean PascalCase Godot/Unity node name."""
    parts = re.split(r"[^a-zA-Z0-9]+", name.strip())
    cleaned = "".join(p.capitalize() for p in parts if p)
    return cleaned or "Layer"


def compute_scroll_scales(
    num_layers: int,
    min_scale: float = 0.05,
    max_scale: float = 0.85,
    gamma: float = 1.6,
) -> List[float]:
    """
    Compute depth-ordered horizontal scroll_scale values (farthest -> nearest)
    using a perceptually non-linear power curve so distant layers move slowly
    while closer layers accelerate naturally.
    """
    if num_layers <= 1:
        return [round(min_scale, 4)]
    scales = []
    for i in range(num_layers):
        t = i / (num_layers - 1)  # 0.0 = farthest, 1.0 = nearest
        s = min_scale + (max_scale - min_scale) * (t ** gamma)
        scales.append(round(float(s), 4))
    return scales


def export_godot4_parallax_tscn(
    layers_meta: Sequence[Dict],
    output_tscn: Path,
    res_prefix: str = "res://parallax",
    pixel_art: bool = False,
    repeat_times: int = 2,
) -> str:
    """
    Generate a valid Godot 4.3+ Parallax2D .tscn scene (format=3).
    Sets Sprite2D centered = false so top-left aligns with (0, 0) as required
    by Godot 4 Parallax2D infinite repeat_size.
    """
    load_steps = len(layers_meta) + 1
    lines: List[str] = [f"[gd_scene load_steps={load_steps} format=3]", ""]

    res_prefix_clean = res_prefix.rstrip("/")
    for idx, meta in enumerate(layers_meta, start=1):
        tex_path = f"{res_prefix_clean}/{meta['filename']}"
        lines.append(
            f'[ext_resource type="Texture2D" path="{tex_path}" id="{idx}_{meta["node_name"]}"]'
        )

    lines.append("")
    lines.append('[node name="ParallaxEnvironment" type="Node2D"]')
    lines.append("")

    for idx, meta in enumerate(layers_meta, start=1):
        node_name = f"Layer{idx - 1:02d}_{meta['node_name']}"
        sx = meta["scroll_scale_x"]
        sy = meta["scroll_scale_y"]
        w = meta["width"]
        lines.append(f'[node name="{node_name}" type="Parallax2D" parent="."]')
        lines.append(f"scroll_scale = Vector2({sx}, {sy})")
        lines.append(f"repeat_size = Vector2({w}, 0)")
        lines.append(f"repeat_times = {repeat_times}")
        lines.append("")

        lines.append(f'[node name="Sprite2D" type="Sprite2D" parent="{node_name}"]')
        if pixel_art:
            lines.append("texture_filter = 1")
        lines.append(f'texture = ExtResource("{idx}_{meta["node_name"]}")')
        lines.append("centered = false")
        lines.append("")

    content = "\n".join(lines)
    output_tscn.parent.mkdir(parents=True, exist_ok=True)
    output_tscn.write_text(content, encoding="utf-8")
    return content


def export_unity_parallax_json(
    layers_meta: Sequence[Dict],
    output_json: Path,
    pixels_per_unit: int = 100,
) -> Dict:
    """
    Generate a Unity 2D Parallax configuration JSON describing layer textures,
    sortingOrder, scroll_scale_x, unity_parallax_effect (1 - scroll_scale_x),
    world-unit repeat length, and seam/depth metrics.
    """
    unity_layers = []
    for idx, meta in enumerate(layers_meta):
        sx = meta["scroll_scale_x"]
        unity_layers.append(
            {
                "index": idx,
                "name": meta["node_name"],
                "texture": meta["filename"],
                "sorting_order": idx * 10,
                "z_depth": round(10.0 * (1.0 - sx), 3),
                "scroll_scale_x": sx,
                "scroll_scale_y": meta["scroll_scale_y"],
                "unity_parallax_effect": round(1.0 - sx, 4),
                "repeat_width_px": meta["width"],
                "repeat_height_px": meta["height"],
                "repeat_width_units": round(meta["width"] / float(pixels_per_unit), 4),
                "has_alpha": meta["has_alpha"],
                "depth_normalized": meta["depth_normalized"],
                "seam_metrics": meta["seam_metrics"],
                "depth_metrics": meta.get("depth_metrics"),
            }
        )

    payload = {
        "schema": "unity-2d-parallax-v1",
        "pixels_per_unit": pixels_per_unit,
        "layer_count": len(unity_layers),
        "common_width_px": layers_meta[0]["width"] if layers_meta else 0,
        "common_height_px": layers_meta[0]["height"] if layers_meta else 0,
        "layers": unity_layers,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def assemble_parallax_scene(
    layer_paths: Sequence[str | Path],
    output_dir: str | Path,
    overlap_ratio: float = 0.20,
    feather_px: int = 4,
    target_width: Optional[int] = None,
    apply_depth_grade: bool = True,
    fog_color_hex: Optional[str] = None,
    fog_density: float = 1.1,
    desaturate: float = 0.30,
    contrast_falloff: float = 0.20,
    height_fog: float = 0.0,
    min_scale: float = 0.05,
    max_scale: float = 0.85,
    scroll_scale_y: float = 0.0,
    res_prefix: str = "res://parallax",
    pixel_art: bool = False,
    pixels_per_unit: int = 100,
    repeat_times: int = 2,
) -> Dict:
    """
    Full multi-layer parallax assembly pipeline (layers ordered farthest -> nearest).
    """
    if not layer_paths:
        raise ValueError("At least one layer image is required.")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    loaded = [load_rgba_float(p) for p in layer_paths]
    # Common width: user-specified or first layer's width
    common_w = target_width if target_width is not None else loaded[0].shape[1]
    common_h = loaded[0].shape[0]

    # Auto-sample horizon fog color from the farthest (sky) layer if not specified
    fog_color = (
        parse_hex_color(fog_color_hex)
        if fog_color_hex
        else sample_horizon_fog_color(loaded[0])
    )

    n = len(loaded)
    scroll_scales = compute_scroll_scales(n, min_scale=min_scale, max_scale=max_scale)
    layers_meta: List[Dict] = []

    for i, (src_path, rgba) in enumerate(zip(layer_paths, loaded)):
        stem = Path(src_path).stem
        node_name = sanitize_node_name(stem)

        # 1. Make horizontally seamless
        seamless, seam_metrics = make_horizontal_seamless(
            rgba,
            overlap_ratio=overlap_ratio,
            feather_px=feather_px,
            preserve_width=True,
        )

        # 2. Align width/height periodically across all layers
        if seamless.shape[1] != common_w or seamless.shape[0] != common_h:
            seamless = periodic_horizontal_resize(
                seamless, target_width=common_w, target_height=common_h
            )

        # 3. Atmospheric depth grading (depth=1.0 farthest, 0.0 nearest)
        # Skip grading on layer 0 (sky backdrop itself) so sky remains the reference
        depth_norm = round(1.0 - (i / max(1, n - 1)), 4) if n > 1 else 0.0
        depth_metrics = None
        if apply_depth_grade and i > 0:
            seamless, depth_metrics = grade_atmospheric_depth(
                seamless,
                depth=depth_norm * 0.75,  # Keep midground readable while visibly recessed
                fog_color=fog_color,
                fog_density=fog_density,
                desaturate=desaturate,
                contrast_falloff=contrast_falloff,
                height_fog=height_fog,
            )

        out_filename = f"layer_{i:02d}_{stem}.png"
        out_path = out_dir / out_filename
        save_rgba_float(seamless, out_path)

        layers_meta.append(
            {
                "index": i,
                "source": str(src_path),
                "filename": out_filename,
                "output_path": str(out_path),
                "node_name": node_name,
                "width": int(seamless.shape[1]),
                "height": int(seamless.shape[0]),
                "scroll_scale_x": scroll_scales[i],
                "scroll_scale_y": scroll_scale_y,
                "depth_normalized": depth_norm,
                "has_alpha": has_meaningful_alpha(seamless),
                "seam_metrics": seam_metrics,
                "depth_metrics": depth_metrics,
            }
        )

    tscn_path = out_dir / "parallax_scene.tscn"
    unity_json_path = out_dir / "unity_parallax.json"

    export_godot4_parallax_tscn(
        layers_meta,
        tscn_path,
        res_prefix=res_prefix,
        pixel_art=pixel_art,
        repeat_times=repeat_times,
    )
    export_unity_parallax_json(
        layers_meta,
        unity_json_path,
        pixels_per_unit=pixels_per_unit,
    )

    return {
        "output_dir": str(out_dir),
        "godot_tscn": str(tscn_path),
        "unity_json": str(unity_json_path),
        "layer_count": len(layers_meta),
        "common_width": common_w,
        "common_height": common_h,
        "layers": layers_meta,
    }


# ---------------------------------------------------------------------------
# 4. Self-Test (Synthesizes 3-Layer Side-Scroller Scene & Verifies Pipeline)
# ---------------------------------------------------------------------------

def _synthesize_test_layers(tmp_dir: Path, w: int = 512, h: int = 256) -> List[Path]:
    """
    Create 3 synthetic side-scroller layers with deliberate harsh horizontal
    seam discontinuities at x=0 vs x=W-1:
      0. sky.png            (opaque, strong left-to-right color/luminance jump)
      1. mid_mountains.png  (RGBA with alpha sky, asymmetric jagged ridge + color jump)
      2. near_trees.png     (RGBA with alpha gaps, asymmetric tree silhouettes + jump)
    """
    xs = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]  # (1, W)
    ys = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]  # (H, 1)

    # --- Layer 0: Sky (opaque, harsh horizontal sunset-to-dusk jump) ---
    sky = np.zeros((h, w, 4), dtype=np.float32)
    # Linear non-periodic horizontal ramp creates a strong wrap discontinuity
    sky[:, :, 0] = np.clip(0.85 - 0.55 * xs + 0.10 * ys, 0.0, 1.0)
    sky[:, :, 1] = np.clip(0.55 - 0.25 * xs + 0.20 * ys, 0.0, 1.0)
    sky[:, :, 2] = np.clip(0.35 + 0.45 * xs + 0.15 * ys, 0.0, 1.0)
    # Add soft non-periodic cloud bands
    clouds = 0.08 * np.sin(xs * 9.5 + 0.4) * np.exp(-((ys - 0.35) / 0.12) ** 2)
    sky[:, :, :3] = np.clip(sky[:, :, :3] + clouds[:, :, None], 0.0, 1.0)
    sky[:, :, 3] = 1.0
    sky_path = tmp_dir / "sky.png"
    save_rgba_float(sky, sky_path)

    # --- Layer 1: Mid Mountains (RGBA with transparent sky above ridge) ---
    mtn = np.zeros((h, w, 4), dtype=np.float32)
    # Non-periodic ridge height: high on left (y=0.35), low on right (y=0.72)
    ridge_y = 0.35 + 0.37 * xs[0] + 0.06 * np.sin(xs[0] * 17.0) + 0.03 * np.cos(xs[0] * 31.0)
    mtn_mask = ys >= ridge_y[None, :]
    # Non-periodic color shift from left to right
    mtn[:, :, 0] = np.where(mtn_mask, np.clip(0.45 - 0.25 * xs + 0.1 * ys, 0, 1), 0.0)
    mtn[:, :, 1] = np.where(mtn_mask, np.clip(0.30 + 0.10 * xs + 0.05 * ys, 0, 1), 0.0)
    mtn[:, :, 2] = np.where(mtn_mask, np.clip(0.25 + 0.35 * xs, 0, 1), 0.0)
    mtn[:, :, 3] = np.where(mtn_mask, 1.0, 0.0)
    mtn_path = tmp_dir / "mid_mountains.png"
    save_rgba_float(mtn, mtn_path)

    # --- Layer 2: Near Trees (RGBA with alpha sky gaps + solid ground strip) ---
    trees = np.zeros((h, w, 4), dtype=np.float32)
    # Solid ground at bottom (y >= 0.84) with harsh color jump left-to-right
    ground_mask = np.broadcast_to(ys >= 0.84, (h, w))
    tree_mask = ground_mask.copy()

    # Place distinct silhouettes including a tree harshly sliced at x=0 vs open sky at x=W-1
    tree_centers = [4, 75, 155, 235, 320, 405]
    tree_heights = [0.62, 0.48, 0.55, 0.42, 0.50, 0.38]
    tree_radii = [34, 26, 24, 28, 24, 22]
    px_x = np.arange(w, dtype=np.float32)[None, :]
    px_y = np.arange(h, dtype=np.float32)[:, None]

    for cx, th_frac, rad in zip(tree_centers, tree_heights, tree_radii):
        top_y = h * (0.84 - th_frac)
        base_y = h * 0.84
        # Trunk
        trunk = (np.abs(px_x - cx) <= 5.0) & (px_y >= top_y + 20) & (px_y <= base_y)
        # Canopy cone
        rel_y = np.clip((px_y - top_y) / max(1.0, (base_y - 18 - top_y)), 0.0, 1.0)
        canopy = (
            (px_y >= top_y)
            & (px_y <= base_y - 18)
            & (np.abs(px_x - cx) <= rad * rel_y)
        )
        tree_mask |= trunk | canopy

    # Harsh horizontal color discontinuity on trees & ground
    trees[:, :, 0] = np.where(tree_mask, np.clip(0.10 + 0.30 * xs, 0, 1), 0.0)
    trees[:, :, 1] = np.where(tree_mask, np.clip(0.45 - 0.25 * xs, 0, 1), 0.0)
    trees[:, :, 2] = np.where(tree_mask, np.clip(0.12 + 0.15 * xs, 0, 1), 0.0)
    trees[:, :, 3] = np.where(tree_mask, 1.0, 0.0)
    trees_path = tmp_dir / "near_trees.png"
    save_rgba_float(trees, trees_path)

    return [sky_path, mtn_path, trees_path]


def run_self_test() -> int:
    """Run end-to-end verification on a synthesized 3-layer side-scroller scene."""
    with tempfile.TemporaryDirectory(prefix="parallax_selftest_") as td:
        tmp_path = Path(td)
        src_dir = tmp_path / "src"
        out_dir = tmp_path / "out"
        src_dir.mkdir(parents=True, exist_ok=True)

        layer_paths = _synthesize_test_layers(src_dir, w=512, h=256)
        result = assemble_parallax_scene(
            layer_paths=layer_paths,
            output_dir=out_dir,
            overlap_ratio=0.20,
            feather_px=4,
            apply_depth_grade=True,
        )

        # 1. Verify horizontal seam discontinuity reduction > 70% on every layer
        reductions = [
            layer["seam_metrics"]["discontinuity_reduction_pct"]
            for layer in result["layers"]
        ]
        min_reduction = min(reductions)
        avg_reduction = round(sum(reductions) / len(reductions), 2)
        assert min_reduction > 70.0, (
            f"Expected > 70% seam discontinuity reduction on all layers, got {reductions}"
        )

        # 2. Verify alpha preservation on mid_mountains and near_trees
        sky_out = load_rgba_float(result["layers"][0]["output_path"])
        mtn_out = load_rgba_float(result["layers"][1]["output_path"])
        trees_out = load_rgba_float(result["layers"][2]["output_path"])

        assert not has_meaningful_alpha(sky_out), "Sky layer should remain opaque"
        assert has_meaningful_alpha(mtn_out), "Mid mountains layer must preserve alpha"
        assert has_meaningful_alpha(trees_out), "Near trees layer must preserve alpha"

        mtn_trans_ratio = float(np.mean(mtn_out[:, :, 3] < 0.05))
        trees_trans_ratio = float(np.mean(trees_out[:, :, 3] < 0.05))
        assert 0.20 < mtn_trans_ratio < 0.85, f"Unexpected mountain alpha ratio: {mtn_trans_ratio}"
        assert 0.35 < trees_trans_ratio < 0.90, f"Unexpected trees alpha ratio: {trees_trans_ratio}"

        # 3. Verify Godot 4 Parallax2D .tscn validity
        tscn_text = Path(result["godot_tscn"]).read_text(encoding="utf-8")
        assert "[gd_scene load_steps=4 format=3]" in tscn_text
        assert tscn_text.count('type="Parallax2D"') == 3
        assert tscn_text.count("repeat_size = Vector2(512, 0)") == 3
        assert tscn_text.count("scroll_scale = Vector2(") == 3
        assert tscn_text.count("centered = false") == 3
        assert tscn_text.count('type="Sprite2D"') == 3

        # 4. Verify Unity JSON validity
        unity_data = json.loads(Path(result["unity_json"]).read_text(encoding="utf-8"))
        assert unity_data["layer_count"] == 3
        assert unity_data["common_width_px"] == 512
        scales = [l["scroll_scale_x"] for l in unity_data["layers"]]
        assert scales == sorted(scales) and scales[0] < scales[-1], (
            f"scroll_scale_x must increase from far to near, got {scales}"
        )

        summary = {
            "status": "PASSED",
            "layers_tested": len(result["layers"]),
            "avg_seam_discontinuity_reduction_pct": avg_reduction,
            "min_seam_discontinuity_reduction_pct": round(min_reduction, 2),
            "alpha_preserved": {
                "sky_opaque": not has_meaningful_alpha(sky_out),
                "mid_mountains_transparent_ratio": round(mtn_trans_ratio, 4),
                "near_trees_transparent_ratio": round(trees_trans_ratio, 4),
            },
            "godot_tscn_verified": {
                "format": 3,
                "parallax2d_nodes": tscn_text.count('type="Parallax2D"'),
                "scroll_scales": scales,
                "repeat_size": [512, 0],
            },
            "per_layer_metrics": [
                {
                    "name": l["node_name"],
                    "scroll_scale_x": l["scroll_scale_x"],
                    "discontinuity_before": l["seam_metrics"]["discontinuity_before"],
                    "discontinuity_after": l["seam_metrics"]["discontinuity_after"],
                    "reduction_pct": l["seam_metrics"]["discontinuity_reduction_pct"],
                    "depth_metrics": l["depth_metrics"],
                }
                for l in result["layers"]
            ],
        }

        print("SELF-TEST PASSED")
        print(json.dumps(summary, indent=2))
        return 0


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="2D Horizontal Seamless Parallax Environment Pipeline"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # make-horizontal-seamless
    p_seam = sub.add_parser(
        "make-horizontal-seamless",
        help="Make a 2D side-scroller layer horizontally seamless (preserving alpha & horizon)",
    )
    p_seam.add_argument("input", help="Input PNG/image path")
    p_seam.add_argument("output", help="Output seamless PNG path")
    p_seam.add_argument("--overlap-ratio", type=float, default=0.20, help="Horizontal overlap ratio (default: 0.20)")
    p_seam.add_argument("--feather-px", type=int, default=4, help="Narrow DP seam feather half-width in px (default: 4)")
    p_seam.add_argument("--alpha-weight", type=float, default=3.0, help="DP alpha mismatch penalty weight (default: 3.0)")
    p_seam.add_argument("--no-preserve-width", action="store_true", help="Output natural width (W - overlap) without periodic resize")

    # grade-depth
    p_grade = sub.add_parser(
        "grade-depth",
        help="Apply Beer-Lambert exponential atmospheric fog and aerial desaturation",
    )
    p_grade.add_argument("input", help="Input PNG path")
    p_grade.add_argument("output", help="Output graded PNG path")
    p_grade.add_argument("--depth", type=float, required=True, help="Normalized depth in [0.0=near, 1.0=far]")
    p_grade.add_argument("--fog-color", default="#a8c4e0", help="Horizon fog hex color (default: #a8c4e0)")
    p_grade.add_argument("--fog-density", type=float, default=1.2, help="Beer-Lambert extinction coefficient (default: 1.2)")
    p_grade.add_argument("--desaturate", type=float, default=0.35, help="Aerial desaturation strength [0..1] (default: 0.35)")
    p_grade.add_argument("--contrast-falloff", type=float, default=0.25, help="Contrast attenuation [0..1] (default: 0.25)")
    p_grade.add_argument("--height-fog", type=float, default=0.0, help="Vertical horizon mist falloff [0..1] (default: 0.0)")

    # assemble
    p_asm = sub.add_parser(
        "assemble",
        help="Process ordered layers (farthest->nearest) and export Godot 4 Parallax2D .tscn + Unity JSON",
    )
    p_asm.add_argument("--layers", nargs="+", required=True, help="Ordered layer PNGs (farthest to nearest)")
    p_asm.add_argument("--output-dir", required=True, help="Output directory for PNGs, .tscn, and Unity JSON")
    p_asm.add_argument("--overlap-ratio", type=float, default=0.20, help="Horizontal overlap ratio (default: 0.20)")
    p_asm.add_argument("--feather-px", type=int, default=4, help="DP seam feather half-width in px (default: 4)")
    p_asm.add_argument("--target-width", type=int, default=None, help="Common aligned width in px (default: layer 0 width)")
    p_asm.add_argument("--no-depth-grade", action="store_true", help="Disable automatic atmospheric depth grading")
    p_asm.add_argument("--fog-color", default=None, help="Override horizon fog hex color (default: auto-sampled from layer 0)")
    p_asm.add_argument("--fog-density", type=float, default=1.1, help="Beer-Lambert extinction coefficient (default: 1.1)")
    p_asm.add_argument("--desaturate", type=float, default=0.30, help="Aerial desaturation factor (default: 0.30)")
    p_asm.add_argument("--contrast-falloff", type=float, default=0.20, help="Contrast attenuation factor (default: 0.20)")
    p_asm.add_argument("--height-fog", type=float, default=0.0, help="Vertical mist pooling factor (default: 0.0)")
    p_asm.add_argument("--min-scale", type=float, default=0.05, help="Farthest layer scroll_scale.x (default: 0.05)")
    p_asm.add_argument("--max-scale", type=float, default=0.85, help="Nearest layer scroll_scale.x (default: 0.85)")
    p_asm.add_argument("--scroll-scale-y", type=float, default=0.0, help="Vertical scroll_scale.y (default: 0.0)")
    p_asm.add_argument("--res-prefix", default="res://parallax", help="Godot res:// prefix for textures")
    p_asm.add_argument("--pixel-art", action="store_true", help="Set texture_filter = 1 (Nearest) on Godot Sprite2D nodes")
    p_asm.add_argument("--pixels-per-unit", type=int, default=100, help="Unity Pixels Per Unit (default: 100)")
    p_asm.add_argument("--repeat-times", type=int, default=2, help="Godot Parallax2D repeat_times (default: 2)")

    # self-test
    sub.add_parser("self-test", help="Synthesize 3-layer scene and verify end-to-end pipeline")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "make-horizontal-seamless":
        rgba = load_rgba_float(args.input)
        out, metrics = make_horizontal_seamless(
            rgba,
            overlap_ratio=args.overlap_ratio,
            feather_px=args.feather_px,
            preserve_width=not args.no_preserve_width,
            alpha_weight=args.alpha_weight,
        )
        save_rgba_float(out, args.output)
        print(json.dumps(metrics, indent=2))
        return 0

    if args.command == "grade-depth":
        rgba = load_rgba_float(args.input)
        fog_c = parse_hex_color(args.fog_color)
        out, metrics = grade_atmospheric_depth(
            rgba,
            depth=args.depth,
            fog_color=fog_c,
            fog_density=args.fog_density,
            desaturate=args.desaturate,
            contrast_falloff=args.contrast_falloff,
            height_fog=args.height_fog,
        )
        save_rgba_float(out, args.output)
        print(json.dumps(metrics, indent=2))
        return 0

    if args.command == "assemble":
        report = assemble_parallax_scene(
            layer_paths=args.layers,
            output_dir=args.output_dir,
            overlap_ratio=args.overlap_ratio,
            feather_px=args.feather_px,
            target_width=args.target_width,
            apply_depth_grade=not args.no_depth_grade,
            fog_color_hex=args.fog_color,
            fog_density=args.fog_density,
            desaturate=args.desaturate,
            contrast_falloff=args.contrast_falloff,
            height_fog=args.height_fog,
            min_scale=args.min_scale,
            max_scale=args.max_scale,
            scroll_scale_y=args.scroll_scale_y,
            res_prefix=args.res_prefix,
            pixel_art=args.pixel_art,
            pixels_per_unit=args.pixels_per_unit,
            repeat_times=args.repeat_times,
        )
        print(json.dumps(report, indent=2))
        return 0

    if args.command == "self-test":
        return run_self_test()

    return 1


if __name__ == "__main__":
    sys.exit(main())
