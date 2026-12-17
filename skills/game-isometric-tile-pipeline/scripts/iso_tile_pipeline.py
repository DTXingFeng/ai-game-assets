#!/usr/bin/env python3
"""2.5D Isometric (2:1 Dimetric) Tile & Multi-Tile Building Slicing Pipeline.

Converts flat top-down textures into exact 2:1 dimetric diamond tiles (with optional
3D cliff extrusion and 4x4 tiling previews), slices multi-tile RGBA isometric buildings
into depth-sortable vertical strips with lossless reconstruction, and exports engine-ready
tilesets for Godot 4 (.tres), Tiled (.tsx), and Unity Isometric Tilemap (.json).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates


# ---------------------------------------------------------------------------
# Geometry & Mask Helpers
# ---------------------------------------------------------------------------


def validate_dimetric_size(tile_width: int, tile_height: int) -> None:
    if tile_width <= 0 or tile_height <= 0:
        raise ValueError(f"Tile dimensions must be positive, got {tile_width}x{tile_height}")
    if tile_width != 2 * tile_height:
        raise ValueError(
            f"2:1 dimetric tiles require tile_width == 2 * tile_height, "
            f"got {tile_width}x{tile_height}"
        )
    if tile_height % 2 != 0:
        raise ValueError(f"tile_height must be even for exact pixel symmetry, got {tile_height}")


def exact_diamond_mask_pixel_art(tile_width: int, tile_height: int) -> np.ndarray:
    """Return exact zero-overlap, zero-gap 2:1 dimetric diamond boolean mask (H, W).

    Evaluates |dx| + |dy| <= 1.0 at pixel centers (x + 0.5, y + 0.5), which yields the
    classic 2-px staircase edge with exact pixel area (tile_width * tile_height) // 2.
    """
    validate_dimetric_size(tile_width, tile_height)
    xs = (np.arange(tile_width, dtype=np.float64) + 0.5) / (tile_width * 0.5) - 1.0
    ys = (np.arange(tile_height, dtype=np.float64) + 0.5) / (tile_height * 0.5) - 1.0
    gx, gy = np.meshgrid(xs, ys)
    return (np.abs(gx) + np.abs(gy)) <= 1.0


def diamond_alpha_hd(tile_width: int, tile_height: int, ss: int = 4) -> np.ndarray:
    """Return anti-aliased 2:1 diamond alpha mask (H, W) in uint8 [0, 255].

    Strictly zeros out pixels whose centers lie outside the diamond boundary so there is
    zero corner bleed outside the analytical diamond region while smoothing the inner rim.
    """
    validate_dimetric_size(tile_width, tile_height)
    # Supersampled grid inside each pixel
    sub = (np.arange(ss, dtype=np.float64) + 0.5) / ss
    ys_base = np.arange(tile_height, dtype=np.float64)[:, None] + sub[None, :]
    xs_base = np.arange(tile_width, dtype=np.float64)[:, None] + sub[None, :]

    dy = ys_base / (tile_height * 0.5) - 1.0  # (H, ss)
    dx = xs_base / (tile_width * 0.5) - 1.0  # (W, ss)

    # Compute coverage per pixel: shape (H, W)
    # Broadcast: (H, 1, ss, 1) and (1, W, 1, ss)
    inside = (np.abs(dy[:, None, :, None]) + np.abs(dx[None, :, None, :])) <= 1.0
    cov = inside.mean(axis=(2, 3))

    # Enforce strict zero bleed outside the analytical pixel-center diamond
    strict_mask = exact_diamond_mask_pixel_art(tile_width, tile_height)
    alpha = np.round(cov * 255.0).astype(np.uint8)
    alpha[~strict_mask] = 0
    return alpha


def warp_topdown_to_diamond(
    src_rgba: np.ndarray,
    tile_width: int,
    tile_height: int,
    pixel_art: bool = False,
) -> np.ndarray:
    """Project a flat top-down RGBA texture onto an exact 2:1 dimetric diamond (H, W, 4)."""
    validate_dimetric_size(tile_width, tile_height)
    sh, sw = src_rgba.shape[:2]

    xs = (np.arange(tile_width, dtype=np.float64) + 0.5) / (tile_width * 0.5) - 1.0
    ys = (np.arange(tile_height, dtype=np.float64) + 0.5) / (tile_height * 0.5) - 1.0
    dx, dy = np.meshgrid(xs, ys)

    # Inverse 2:1 isometric projection:
    # Top (0, -1) -> (0, 0), Right (1, 0) -> (1, 0), Bottom (0, 1) -> (1, 1), Left (-1, 0) -> (0, 1)
    u = 0.5 * (dx + dy + 1.0)
    v = 0.5 * (dy - dx + 1.0)

    # Wrap/clamp into source pixel coordinates
    src_x = np.clip(u * sw - 0.5, 0.0, sw - 1.0)
    src_y = np.clip(v * sh - 0.5, 0.0, sh - 1.0)

    out = np.zeros((tile_height, tile_width, 4), dtype=np.uint8)
    order = 0 if pixel_art else 1
    coords = np.array([src_y, src_x])

    for ch in range(4):
        sampled = map_coordinates(
            src_rgba[:, :, ch].astype(np.float64),
            coords,
            order=order,
            mode="nearest",
        )
        out[:, :, ch] = np.clip(np.round(sampled), 0, 255).astype(np.uint8)

    if pixel_art:
        mask = exact_diamond_mask_pixel_art(tile_width, tile_height)
        out[:, :, 3] = np.where(mask, out[:, :, 3], 0)
        # Ensure opaque foreground pixels stay crisp 255 when source is opaque
        out[~mask, :3] = 0
    else:
        aa_alpha = diamond_alpha_hd(tile_width, tile_height, ss=4)
        combined_alpha = np.round(
            (out[:, :, 3].astype(np.float64) * aa_alpha.astype(np.float64)) / 255.0
        ).astype(np.uint8)
        out[:, :, 3] = combined_alpha
        out[combined_alpha == 0, :3] = 0

    return out


def extrude_diamond_tile(
    top_diamond: np.ndarray,
    thickness_px: int,
    left_shade: float = 0.68,
    right_shade: float = 0.86,
) -> np.ndarray:
    """Extrude a 2:1 diamond tile downward by thickness_px to create a 2.5D cliff/block.

    Left face (x < W/2) is shaded darker; right face (x >= W/2) is shaded slightly brighter
    for classic directional isometric lighting.
    """
    if thickness_px <= 0:
        return top_diamond.copy()

    tile_h, tile_w = top_diamond.shape[:2]
    out_h = tile_h + thickness_px
    out = np.zeros((out_h, tile_w, 4), dtype=np.uint8)
    out[:tile_h, :, :] = top_diamond

    half_w = tile_w // 2
    mask = exact_diamond_mask_pixel_art(tile_w, tile_h)

    for x in range(tile_w):
        col_ys = np.where(mask[:, x])[0]
        if col_ys.size == 0:
            continue
        y_bottom = int(col_ys[-1])
        base_rgb = top_diamond[y_bottom, x, :3].astype(np.float64)
        base_a = int(top_diamond[y_bottom, x, 3])
        if base_a == 0:
            continue

        is_left = x < half_w
        shade = left_shade if is_left else right_shade
        # Subtle cool shadow on left face, warm highlight on right face
        tint = np.array([0.96, 0.98, 1.04]) if is_left else np.array([1.03, 1.01, 0.97])

        for dy in range(1, thickness_px + 1):
            # Subtle vertical ambient occlusion gradient towards bottom
            depth_t = dy / max(thickness_px, 1)
            ao = 1.0 - 0.14 * depth_t
            # Subtle strata variation using deterministic sin wave for stone/earth feel
            strata = 1.0 + 0.04 * math.sin((dy * 0.65) + (x * 0.15))
            rgb = np.clip(np.round(base_rgb * shade * tint * ao * strata), 0, 255).astype(np.uint8)
            out[y_bottom + dy, x, :3] = rgb
            out[y_bottom + dy, x, 3] = base_a

    return out


def alpha_composite_onto(
    canvas: np.ndarray,
    sprite: np.ndarray,
    dst_x: int,
    dst_y: int,
) -> None:
    """Alpha-over composite RGBA sprite onto RGBA canvas in place."""
    ch, cw = canvas.shape[:2]
    sh, sw = sprite.shape[:2]

    x0 = max(0, dst_x)
    y0 = max(0, dst_y)
    x1 = min(cw, dst_x + sw)
    y1 = min(ch, dst_y + sh)
    if x0 >= x1 or y0 >= y1:
        return

    sx0 = x0 - dst_x
    sy0 = y0 - dst_y
    sx1 = sx0 + (x1 - x0)
    sy1 = sy0 + (y1 - y0)

    src = sprite[sy0:sy1, sx0:sx1].astype(np.float64) / 255.0
    dst = canvas[y0:y1, x0:x1].astype(np.float64) / 255.0

    sa = src[:, :, 3:4]
    da = dst[:, :, 3:4]
    out_a = sa + da * (1.0 - sa)
    safe_a = np.where(out_a > 1e-8, out_a, 1.0)
    out_rgb = (src[:, :, :3] * sa + dst[:, :, :3] * da * (1.0 - sa)) / safe_a

    canvas[y0:y1, x0:x1, :3] = np.clip(np.round(out_rgb * 255.0), 0, 255).astype(np.uint8)
    canvas[y0:y1, x0:x1, 3] = np.clip(np.round(out_a[:, :, 0] * 255.0), 0, 255).astype(np.uint8)


def render_tiling_preview(
    tile_rgba: np.ndarray,
    tile_width: int,
    tile_height: int,
    grid_n: int = 4,
) -> np.ndarray:
    """Render an N x N seamless isometric tiling verification preview in painter's order."""
    th, tw = tile_rgba.shape[:2]
    thickness = max(0, th - tile_height)
    half_w = tile_width // 2
    half_h = tile_height // 2

    canvas_w = grid_n * tile_width
    canvas_h = grid_n * tile_height + thickness
    canvas = np.zeros((canvas_h, canvas_w, 4), dtype=np.uint8)

    origin_x = (grid_n - 1) * half_w
    origin_y = 0

    # Painter's order: draw back-to-front by (r + c)
    coords = [(r, c) for r in range(grid_n) for c in range(grid_n)]
    coords.sort(key=lambda rc: (rc[0] + rc[1], rc[0]))

    for r, c in coords:
        px = origin_x + (c - r) * half_w
        py = origin_y + (c + r) * half_h
        alpha_composite_onto(canvas, tile_rgba, px, py)

    return canvas


# ---------------------------------------------------------------------------
# Subcommand 1: ground
# ---------------------------------------------------------------------------


def run_ground(
    input_path: Path,
    output_path: Path,
    tile_width: int = 128,
    tile_height: int = 64,
    thickness_px: int = 0,
    pixel_art: bool = False,
    preview_path: Optional[Path] = None,
) -> Dict[str, Any]:
    validate_dimetric_size(tile_width, tile_height)
    src = np.array(Image.open(input_path).convert("RGBA"))
    diamond = warp_topdown_to_diamond(src, tile_width, tile_height, pixel_art=pixel_art)
    final_tile = extrude_diamond_tile(diamond, thickness_px=thickness_px)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(final_tile, mode="RGBA").save(output_path)

    if preview_path is None:
        preview_path = output_path.with_name(f"{output_path.stem}_preview_4x4.png")
    preview = render_tiling_preview(final_tile, tile_width, tile_height, grid_n=4)
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(preview, mode="RGBA").save(preview_path)

    # Quantitative verification of top diamond mask
    strict_mask = exact_diamond_mask_pixel_art(tile_width, tile_height)
    outside_bleed = int(np.count_nonzero(diamond[:, :, 3][~strict_mask]))
    inside_area = int(np.count_nonzero(diamond[:, :, 3][strict_mask]))

    return {
        "input": str(input_path),
        "output": str(output_path),
        "preview": str(preview_path),
        "tile_width": tile_width,
        "tile_height": tile_height,
        "thickness_px": thickness_px,
        "output_width": int(final_tile.shape[1]),
        "output_height": int(final_tile.shape[0]),
        "pixel_art": pixel_art,
        "diamond_inside_pixels": inside_area,
        "diamond_expected_area": (tile_width * tile_height) // 2,
        "outside_diamond_bleed_pixels": outside_bleed,
    }


# ---------------------------------------------------------------------------
# Subcommand 2: prop-slice
# ---------------------------------------------------------------------------


def compute_prop_anchor(
    rgba: np.ndarray,
    rows: int,
    cols: int,
    tile_width: int,
    tile_height: int,
) -> Dict[str, Any]:
    """Compute exact bottom-diamond Y-sort anchor and footprint geometry for an N x M prop."""
    validate_dimetric_size(tile_width, tile_height)
    h, w = rgba.shape[:2]
    ys, xs = np.where(rgba[:, :, 3] > 0)
    if ys.size == 0:
        raise ValueError("Input prop sprite is completely transparent.")

    bbox_x0, bbox_x1 = int(xs.min()), int(xs.max())
    bbox_y0, bbox_y1 = int(ys.min()), int(ys.max())
    bbox_cx = 0.5 * (bbox_x0 + bbox_x1 + 1)

    half_w = tile_width / 2.0
    half_h = tile_height / 2.0

    # Footprint diamond top vertex X derived from horizontal midpoint of footprint:
    # Leftmost vertex = x_top - rows * half_w; Rightmost = x_top + cols * half_w
    # Horizontal midpoint = x_top + (cols - rows) * half_w / 2.0
    x_top = bbox_cx - (cols - rows) * (half_w * 0.5)
    # Bottom-most diamond vertex (r=rows, c=cols):
    origin_x = int(round(x_top + (cols - rows) * half_w))
    origin_y = int(bbox_y1 + 1)

    y_top = origin_y - (rows + cols) * half_h

    # Compute center of each footprint tile (r, c)
    tile_centers: List[Dict[str, Any]] = []
    for r in range(rows):
        for c in range(cols):
            # Center of tile (r, c) is at (r + 0.5, c + 0.5)
            cx = x_top + ((c + 0.5) - (r + 0.5)) * half_w
            cy = y_top + ((c + 0.5) + (r + 0.5)) * half_h
            tile_centers.append(
                {
                    "row": r,
                    "col": c,
                    "center_x": round(cx, 2),
                    "center_y": round(cy, 2),
                    "bottom_y": round(cy + half_h, 2),
                    "depth_key": r + c,
                }
            )

    return {
        "canvas_width": w,
        "canvas_height": h,
        "bbox": [bbox_x0, bbox_y0, bbox_x1, bbox_y1],
        "rows": rows,
        "cols": cols,
        "tile_width": tile_width,
        "tile_height": tile_height,
        "origin_x": origin_x,
        "origin_y": origin_y,
        "top_vertex_x": round(x_top, 2),
        "top_vertex_y": round(y_top, 2),
        "footprint_width_px": int((rows + cols) * half_w),
        "footprint_height_px": int((rows + cols) * half_h),
        "tile_centers": tile_centers,
    }


def run_prop_slice(
    input_path: Path,
    output_dir: Path,
    rows: int = 2,
    cols: int = 2,
    tile_width: int = 128,
    tile_height: int = 64,
    slice_mode: str = "strips",
) -> Dict[str, Any]:
    """Slice a transparent 2.5D isometric building/prop into depth-sortable tile strips.

    slice_mode:
      - 'strips': N + M - 1 vertical depth-sortable strips anchored along the front edges.
      - 'grid': N * M mutually exclusive tile slices covering the full footprint.

    In both modes, pixel ownership is a strict partition so compositing all slices back
    recovers the original RGBA image with max_diff == 0.
    """
    validate_dimetric_size(tile_width, tile_height)
    if rows <= 0 or cols <= 0:
        raise ValueError(f"Footprint rows/cols must be positive, got {rows}x{cols}")
    if slice_mode not in ("strips", "grid"):
        raise ValueError(f"slice_mode must be 'strips' or 'grid', got {slice_mode}")

    rgba = np.array(Image.open(input_path).convert("RGBA"))
    h, w = rgba.shape[:2]
    anchor = compute_prop_anchor(rgba, rows, cols, tile_width, tile_height)

    half_w = tile_width / 2.0
    half_h = tile_height / 2.0
    x_top = anchor["top_vertex_x"]
    y_top = anchor["top_vertex_y"]

    xs = np.arange(w, dtype=np.float64) + 0.5
    ys = np.arange(h, dtype=np.float64) + 0.5
    gx, gy = np.meshgrid(xs, ys)

    # Diagonal strip index d = c - r in [-(rows-1), +(cols-1)]
    # Each diagonal strip has center X = x_top + d * half_w and width half_w
    # Boundary between d and d+1 is x_top + (d + 0.5) * half_w
    d_float = (gx - x_top) / half_w
    d_idx = np.floor(d_float + 0.5).astype(np.int32)
    d_idx = np.clip(d_idx, -(rows - 1), cols - 1)

    parts_dir = output_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    slices_meta: List[Dict[str, Any]] = []

    if slice_mode == "strips":
        # Map each diagonal d in [-(rows-1) .. (cols-1)] to its front-most footprint tile (r, c)
        strip_targets: List[Tuple[int, int, int]] = []
        for d in range(-(rows - 1), cols):
            if d <= cols - rows:
                # Left/bottom-left front edge: r = rows - 1, c = r + d
                r_t = rows - 1
                c_t = r_t + d
            else:
                # Right/bottom-right front edge: c = cols - 1, r = c - d
                c_t = cols - 1
                r_t = c_t - d
            strip_targets.append((d, r_t, c_t))

        for d, r_t, c_t in strip_targets:
            mask = d_idx == d
            slice_rgba = np.zeros_like(rgba)
            slice_rgba[mask] = rgba[mask]

            # Crop to non-transparent bounding box (or empty 1x1 if strip has no pixels)
            sy, sx = np.where(slice_rgba[:, :, 3] > 0)
            if sy.size == 0:
                continue
            x0, x1 = int(sx.min()), int(sx.max()) + 1
            y0, y1 = int(sy.min()), int(sy.max()) + 1
            cropped = slice_rgba[y0:y1, x0:x1]

            fname = f"slice_r{r_t}_c{c_t}.png"
            fpath = parts_dir / fname
            Image.fromarray(cropped, mode="RGBA").save(fpath)

            tile_cx = x_top + ((c_t + 0.5) - (r_t + 0.5)) * half_w
            tile_cy = y_top + ((c_t + 0.5) + (r_t + 0.5)) * half_h

            slices_meta.append(
                {
                    "filename": f"parts/{fname}",
                    "name": f"{input_path.stem}_r{r_t}_c{c_t}",
                    "row": r_t,
                    "col": c_t,
                    "diagonal": d,
                    "depth_key": r_t + c_t,
                    "canvas_offset_x": x0,
                    "canvas_offset_y": y0,
                    "width": int(x1 - x0),
                    "height": int(y1 - y0),
                    "local_anchor_x": round(tile_cx - x0, 2),
                    "local_anchor_y": round((tile_cy + half_h) - y0, 2),
                }
            )
    else:
        # Full N x M partition using isometric (r, c) coordinates clamped to [0..rows-1, 0..cols-1]
        # Invert: gx - x_top = (c - r) * half_w, gy - y_top = (c + r) * half_h
        dx_iso = (gx - x_top) / half_w
        dy_iso = (gy - y_top) / half_h
        c_f = 0.5 * (dy_iso + dx_iso)
        r_f = 0.5 * (dy_iso - dx_iso)
        c_idx = np.clip(np.floor(c_f).astype(np.int32), 0, cols - 1)
        r_idx = np.clip(np.floor(r_f).astype(np.int32), 0, rows - 1)

        for r_t in range(rows):
            for c_t in range(cols):
                mask = (r_idx == r_t) & (c_idx == c_t)
                slice_rgba = np.zeros_like(rgba)
                slice_rgba[mask] = rgba[mask]

                sy, sx = np.where(slice_rgba[:, :, 3] > 0)
                if sy.size == 0:
                    continue
                x0, x1 = int(sx.min()), int(sx.max()) + 1
                y0, y1 = int(sy.min()), int(sy.max()) + 1
                cropped = slice_rgba[y0:y1, x0:x1]

                fname = f"slice_r{r_t}_c{c_t}.png"
                fpath = parts_dir / fname
                Image.fromarray(cropped, mode="RGBA").save(fpath)

                tile_cx = x_top + ((c_t + 0.5) - (r_t + 0.5)) * half_w
                tile_cy = y_top + ((c_t + 0.5) + (r_t + 0.5)) * half_h

                slices_meta.append(
                    {
                        "filename": f"parts/{fname}",
                        "name": f"{input_path.stem}_r{r_t}_c{c_t}",
                        "row": r_t,
                        "col": c_t,
                        "diagonal": c_t - r_t,
                        "depth_key": r_t + c_t,
                        "canvas_offset_x": x0,
                        "canvas_offset_y": y0,
                        "width": int(x1 - x0),
                        "height": int(y1 - y0),
                        "local_anchor_x": round(tile_cx - x0, 2),
                        "local_anchor_y": round((tile_cy + half_h) - y0, 2),
                    }
                )

    # Verify lossless pixel reconstruction
    recon = np.zeros_like(rgba)
    for item in slices_meta:
        part_img = np.array(Image.open(output_dir / item["filename"]).convert("RGBA"))
        ox = item["canvas_offset_x"]
        oy = item["canvas_offset_y"]
        ph, pw = part_img.shape[:2]
        # Disjoint masks -> direct non-zero placement
        nz = part_img[:, :, 3] > 0
        region = recon[oy : oy + ph, ox : ox + pw]
        region[nz] = part_img[nz]

    # Compare only visible pixels (and verify transparent pixels remain 0 alpha)
    diff = np.abs(rgba.astype(np.int16) - recon.astype(np.int16))
    # For pixels where original alpha == 0, RGB is irrelevant if alpha is 0 in both
    orig_opaque = rgba[:, :, 3] > 0
    rgb_diff_opaque = int(diff[orig_opaque, :3].max()) if np.any(orig_opaque) else 0
    alpha_diff = int(diff[:, :, 3].max())
    max_diff = max(rgb_diff_opaque, alpha_diff)

    meta = {
        "source": str(input_path),
        "slice_mode": slice_mode,
        "anchor": anchor,
        "slice_count": len(slices_meta),
        "reconstruction_max_diff": max_diff,
        "slices": slices_meta,
    }
    meta_path = output_dir / "prop_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    meta["metadata_path"] = str(meta_path)
    return meta


# ---------------------------------------------------------------------------
# Subcommand 3: export
# ---------------------------------------------------------------------------


def _collect_export_entries(
    ground_paths: List[Path],
    prop_dirs: List[Path],
    tile_width: int,
    tile_height: int,
) -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []

    for gp in ground_paths:
        img = np.array(Image.open(gp).convert("RGBA"))
        ih, iw = img.shape[:2]
        thickness = max(0, ih - tile_height)
        entries.append(
            {
                "name": gp.stem,
                "kind": "ground",
                "source_path": str(gp),
                "image": img,
                "width": iw,
                "height": ih,
                "thickness_px": thickness,
                "footprint_rows": 1,
                "footprint_cols": 1,
                "slice_row": 0,
                "slice_col": 0,
                # Anchor at bottom-center of top diamond (or bottom of flat tile)
                "local_anchor_x": iw / 2.0,
                "local_anchor_y": float(tile_height),
            }
        )

    for pd in prop_dirs:
        meta_path = pd / "prop_metadata.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            rows = int(meta["anchor"]["rows"])
            cols = int(meta["anchor"]["cols"])
            for sl in meta["slices"]:
                sp = pd / sl["filename"]
                img = np.array(Image.open(sp).convert("RGBA"))
                ih, iw = img.shape[:2]
                entries.append(
                    {
                        "name": sl["name"],
                        "kind": "prop_slice",
                        "source_path": str(sp),
                        "image": img,
                        "width": iw,
                        "height": ih,
                        "thickness_px": 0,
                        "footprint_rows": rows,
                        "footprint_cols": cols,
                        "slice_row": int(sl["row"]),
                        "slice_col": int(sl["col"]),
                        "local_anchor_x": float(sl["local_anchor_x"]),
                        "local_anchor_y": float(sl["local_anchor_y"]),
                    }
                )
        else:
            # Fallback: load all PNGs directly in directory
            for sp in sorted(pd.glob("*.png")):
                img = np.array(Image.open(sp).convert("RGBA"))
                ih, iw = img.shape[:2]
                entries.append(
                    {
                        "name": sp.stem,
                        "kind": "prop",
                        "source_path": str(sp),
                        "image": img,
                        "width": iw,
                        "height": ih,
                        "thickness_px": 0,
                        "footprint_rows": 1,
                        "footprint_cols": 1,
                        "slice_row": 0,
                        "slice_col": 0,
                        "local_anchor_x": iw / 2.0,
                        "local_anchor_y": float(ih),
                    }
                )

    return entries


def run_export(
    ground_paths: List[Path],
    prop_dirs: List[Path],
    output_dir: Path,
    tile_width: int = 128,
    tile_height: int = 64,
    name: str = "isometric_tileset",
    godot_res_path: Optional[str] = None,
    columns: Optional[int] = None,
) -> Dict[str, Any]:
    validate_dimetric_size(tile_width, tile_height)
    entries = _collect_export_entries(ground_paths, prop_dirs, tile_width, tile_height)
    if not entries:
        raise ValueError("No ground tiles or prop slices provided to export.")

    output_dir.mkdir(parents=True, exist_ok=True)

    # Uniform atlas cell size so Godot TileSetAtlasSource & Tiled TSX share one clean grid
    cell_w = max(tile_width, max(e["width"] for e in entries))
    cell_h = max(tile_height, max(e["height"] for e in entries))

    n_tiles = len(entries)
    cols = columns if columns and columns > 0 else max(1, math.ceil(math.sqrt(n_tiles)))
    rows = math.ceil(n_tiles / cols)

    atlas_w = cols * cell_w
    atlas_h = rows * cell_h
    atlas = np.zeros((atlas_h, atlas_w, 4), dtype=np.uint8)

    atlas_filename = f"{name}.png"
    atlas_path = output_dir / atlas_filename
    res_path = godot_res_path or f"res://assets/{atlas_filename}"

    placed_tiles: List[Dict[str, Any]] = []

    for idx, entry in enumerate(entries):
        col = idx % cols
        row = idx // cols
        cell_x = col * cell_w
        cell_y = row * cell_h

        img = entry["image"]
        iw, ih = entry["width"], entry["height"]

        # Place sprite horizontally centered and bottom-aligned inside its uniform atlas cell
        pad_x = (cell_w - iw) // 2
        pad_y = cell_h - ih
        atlas[cell_y + pad_y : cell_y + pad_y + ih, cell_x + pad_x : cell_x + pad_x + iw] = img

        # Anchor inside the (cell_w, cell_h) cell
        cell_anchor_x = pad_x + entry["local_anchor_x"]
        cell_anchor_y = pad_y + entry["local_anchor_y"]

        # Godot 4 texture_origin: positive Y moves the sprite UP so the ground diamond aligns
        # with the isometric cell center (cell_h / 2 vs ground diamond center at cell_anchor_y - tile_height / 2)
        diamond_center_y = cell_anchor_y - (tile_height / 2.0)
        godot_origin_x = int(round(cell_anchor_x - (cell_w / 2.0)))
        godot_origin_y = int(round(diamond_center_y - (cell_h / 2.0)))
        y_sort_origin = int(round(tile_height / 2.0))

        # Unity bottom-left Y-up coordinates
        unity_rect_x = cell_x
        unity_rect_y = atlas_h - (cell_y + cell_h)
        unity_pivot_x = round(cell_anchor_x / float(cell_w), 6)
        unity_pivot_y = round((cell_h - cell_anchor_y) / float(cell_h), 6)

        placed_tiles.append(
            {
                "id": idx,
                "name": entry["name"],
                "kind": entry["kind"],
                "atlas_col": col,
                "atlas_row": row,
                "atlas_rect_top_left": {
                    "x": cell_x,
                    "y": cell_y,
                    "width": cell_w,
                    "height": cell_h,
                },
                "sprite_size": {"width": iw, "height": ih},
                "thickness_px": entry["thickness_px"],
                "footprint": {
                    "rows": entry["footprint_rows"],
                    "cols": entry["footprint_cols"],
                    "slice_row": entry["slice_row"],
                    "slice_col": entry["slice_col"],
                },
                "godot": {
                    "atlas_coords": [col, row],
                    "texture_origin": [godot_origin_x, godot_origin_y],
                    "y_sort_origin": y_sort_origin,
                },
                "unity": {
                    "rect": {
                        "x": unity_rect_x,
                        "y": unity_rect_y,
                        "width": cell_w,
                        "height": cell_h,
                    },
                    "pivot": {"x": unity_pivot_x, "y": unity_pivot_y},
                    "ySortAnchorPx": {
                        "x": round(cell_anchor_x, 2),
                        "y": round(cell_anchor_y, 2),
                    },
                },
            }
        )

    Image.fromarray(atlas, mode="RGBA").save(atlas_path)

    # 1. Export Godot 4 TileSet (.tres)
    tres_lines = [
        '[gd_resource type="TileSet" load_steps=3 format=3]',
        "",
        f'[ext_resource type="Texture2D" path="{res_path}" id="1_atlas"]',
        "",
        '[sub_resource type="TileSetAtlasSource" id="TileSetAtlasSource_0"]',
        'texture = ExtResource("1_atlas")',
        f"texture_region_size = Vector2i({cell_w}, {cell_h})",
    ]
    for t in placed_tiles:
        c, r = t["godot"]["atlas_coords"]
        ox, oy = t["godot"]["texture_origin"]
        ysort = t["godot"]["y_sort_origin"]
        tres_lines.append(f"{c}:{r}/0 = 0")
        if ox != 0 or oy != 0:
            tres_lines.append(f"{c}:{r}/0/texture_origin = Vector2i({ox}, {oy})")
        tres_lines.append(f"{c}:{r}/0/y_sort_origin = {ysort}")

    tres_lines.extend(
        [
            "",
            "[resource]",
            "tile_shape = 1",
            "tile_layout = 4",
            f"tile_size = Vector2i({tile_width}, {tile_height})",
            'sources/0 = SubResource("TileSetAtlasSource_0")',
            "",
        ]
    )
    tres_path = output_dir / f"{name}.tres"
    tres_path.write_text("\n".join(tres_lines), encoding="utf-8")

    # 2. Export Tiled Tileset (.tsx)
    tileset_el = ET.Element(
        "tileset",
        {
            "version": "1.10",
            "tiledversion": "1.11.0",
            "name": name,
            "tilewidth": str(cell_w),
            "tileheight": str(cell_h),
            "tilecount": str(n_tiles),
            "columns": str(cols),
            "objectalignment": "bottom",
        },
    )
    ET.SubElement(tileset_el, "tileoffset", {"x": "0", "y": "0"})
    ET.SubElement(
        tileset_el,
        "grid",
        {"orientation": "isometric", "width": str(tile_width), "height": str(tile_height)},
    )
    ET.SubElement(
        tileset_el,
        "image",
        {"source": atlas_filename, "width": str(atlas_w), "height": str(atlas_h)},
    )

    for t in placed_tiles:
        tile_el = ET.SubElement(
            tileset_el,
            "tile",
            {"id": str(t["id"]), "type": t["kind"]},
        )
        props_el = ET.SubElement(tile_el, "properties")
        ET.SubElement(props_el, "property", {"name": "name", "value": t["name"]})
        ET.SubElement(
            props_el,
            "property",
            {"name": "footprint_rows", "type": "int", "value": str(t["footprint"]["rows"])},
        )
        ET.SubElement(
            props_el,
            "property",
            {"name": "footprint_cols", "type": "int", "value": str(t["footprint"]["cols"])},
        )
        ET.SubElement(
            props_el,
            "property",
            {"name": "slice_row", "type": "int", "value": str(t["footprint"]["slice_row"])},
        )
        ET.SubElement(
            props_el,
            "property",
            {"name": "slice_col", "type": "int", "value": str(t["footprint"]["slice_col"])},
        )

    ET.indent(tileset_el, space=" ")
    tsx_path = output_dir / f"{name}.tsx"
    tsx_xml = '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(
        tileset_el, encoding="unicode"
    ) + "\n"
    tsx_path.write_text(tsx_xml, encoding="utf-8")

    # 3. Export Unity 2D Isometric Tilemap JSON
    unity_payload = {
        "schema": "unity-isometric-tilemap-v1",
        "tilesetName": name,
        "texture": atlas_filename,
        "textureSize": {"width": atlas_w, "height": atlas_h},
        "tileWidth": tile_width,
        "tileHeight": tile_height,
        "cellRegionSize": {"width": cell_w, "height": cell_h},
        "aspectRatio": "2:1",
        "pixelsPerUnit": tile_width,
        "grid": {
            "cellLayout": "Isometric",
            "cellSize": {"x": 1.0, "y": round(tile_height / float(tile_width), 6), "z": 1.0},
            "cellSwizzle": "XYZ",
        },
        "renderer": {
            "transparencySortMode": "CustomAxis",
            "transparencySortAxis": {"x": 0.0, "y": 1.0, "z": 0.0},
        },
        "tileCount": n_tiles,
        "columns": cols,
        "rows": rows,
        "tiles": placed_tiles,
    }
    json_path = output_dir / f"{name}.json"
    json_path.write_text(json.dumps(unity_payload, indent=2), encoding="utf-8")

    return {
        "atlas_png": str(atlas_path),
        "godot_tres": str(tres_path),
        "tiled_tsx": str(tsx_path),
        "unity_json": str(json_path),
        "atlas_width": atlas_w,
        "atlas_height": atlas_h,
        "cell_width": cell_w,
        "cell_height": cell_h,
        "tile_width": tile_width,
        "tile_height": tile_height,
        "tile_count": n_tiles,
        "columns": cols,
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# Subcommand 4: self-test
# ---------------------------------------------------------------------------


def _synthesize_stone_grass_texture(size: int = 256) -> np.ndarray:
    """Synthesize a deterministic top-down cobblestone & grass texture."""
    ys, xs = np.mgrid[0:size, 0:size].astype(np.float64)
    # Base grass green with subtle organic wave
    wave = 0.5 + 0.5 * np.sin(xs * 0.08) * np.cos(ys * 0.08)
    r = 76.0 + 24.0 * wave
    g = 132.0 + 34.0 * wave
    b = 58.0 + 16.0 * wave

    # Add cobblestone paving blocks
    brick_h, brick_w = 32, 32
    row_id = (ys // brick_h).astype(np.int32)
    shifted_x = (xs + (row_id % 2) * (brick_w // 2)) % size
    local_x = shifted_x % brick_w
    local_y = ys % brick_h
    mortar = (local_x < 3) | (local_y < 3)

    # Stone path down the center diagonal
    stone_zone = (np.abs(xs - ys) < 52) | (np.abs((xs + ys) - size) < 36)
    stone_mask = stone_zone & (~mortar)
    stone_shade = 148.0 + 22.0 * np.sin(xs * 0.25 + ys * 0.17)

    r = np.where(stone_mask, stone_shade, r)
    g = np.where(stone_mask, stone_shade * 0.98, g)
    b = np.where(stone_mask, stone_shade * 0.94, b)

    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    rgba[:, :, 0] = np.clip(np.round(r), 0, 255).astype(np.uint8)
    rgba[:, :, 1] = np.clip(np.round(g), 0, 255).astype(np.uint8)
    rgba[:, :, 2] = np.clip(np.round(b), 0, 255).astype(np.uint8)
    rgba[:, :, 3] = 255
    return rgba


def _synthesize_isometric_tower_2x2(
    tile_width: int = 128,
    tile_height: int = 64,
    tower_wall_height: int = 104,
) -> np.ndarray:
    """Synthesize a clean 2x2 footprint 2.5D isometric tower RGBA sprite."""
    # 2x2 footprint width = 2 * W = 256, footprint height = 2 * H = 128
    fp_w = 2 * tile_width
    fp_h = 2 * tile_height
    canvas_w = fp_w
    canvas_h = fp_h + tower_wall_height + 24
    img = np.zeros((canvas_h, canvas_w, 4), dtype=np.uint8)

    cx = canvas_w // 2
    base_bottom_y = canvas_h - 8
    base_mid_y = base_bottom_y - fp_h // 2
    base_top_y = base_bottom_y - fp_h

    ys, xs = np.mgrid[0:canvas_h, 0:canvas_w]

    # Footprint diamond centered at (cx, base_mid_y) with half-width fp_w/2, half-height fp_h/2
    hw = fp_w / 2.0
    hh = fp_h / 2.0

    # Left wall: x in [cx - hw, cx), bottom edge slopes from (cx - hw, base_mid_y) to (cx, base_bottom_y)
    left_bottom = base_mid_y + (xs - (cx - hw)) * (hh / hw)
    left_top = left_bottom - tower_wall_height
    left_wall = (xs >= cx - hw) & (xs < cx) & (ys >= left_top) & (ys <= left_bottom)

    # Right wall: x in [cx, cx + hw], bottom edge slopes from (cx, base_bottom_y) to (cx + hw, base_mid_y)
    right_bottom = base_bottom_y - (xs - cx) * (hh / hw)
    right_top = right_bottom - tower_wall_height
    right_wall = (xs >= cx) & (xs <= cx + hw) & (ys >= right_top) & (ys <= right_bottom)

    # Roof diamond shifted up by tower_wall_height
    roof_cy = base_mid_y - tower_wall_height
    roof_mask = (np.abs(xs - cx) / hw + np.abs(ys - roof_cy) / hh) <= 1.0

    # Fill left wall (darker stone)
    img[left_wall] = [112, 118, 134, 255]
    # Add window on left wall
    win_l = (
        left_wall
        & (xs >= cx - hw * 0.62)
        & (xs <= cx - hw * 0.36)
        & (ys >= left_top + 28)
        & (ys <= left_top + 62)
    )
    img[win_l] = [44, 52, 70, 255]

    # Fill right wall (lighter stone)
    img[right_wall] = [158, 162, 174, 255]
    # Add arched door on right wall
    door_r = (
        right_wall
        & (xs >= cx + hw * 0.32)
        & (xs <= cx + hw * 0.60)
        & (ys >= right_bottom - 48)
        & (ys <= right_bottom)
    )
    img[door_r] = [96, 62, 38, 255]

    # Fill roof diamond (warm terracotta roof with subtle ridge shading)
    roof_left = roof_mask & (xs < cx)
    roof_right = roof_mask & (xs >= cx)
    img[roof_left] = [174, 78, 66, 255]
    img[roof_right] = [204, 98, 82, 255]

    return img


def run_self_test(work_dir: Optional[Path] = None, keep_artifacts: bool = False) -> Dict[str, Any]:
    tile_w, tile_h = 128, 64
    tmp_ctx = None
    if work_dir is None:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="iso_tile_selftest_")
        base_dir = Path(tmp_ctx.name)
    else:
        base_dir = work_dir
        base_dir.mkdir(parents=True, exist_ok=True)

    try:
        # 1. Synthesize test assets
        tex_path = base_dir / "test_stone_grass.png"
        tower_path = base_dir / "test_tower_2x2.png"
        Image.fromarray(_synthesize_stone_grass_texture(256), mode="RGBA").save(tex_path)
        Image.fromarray(_synthesize_isometric_tower_2x2(tile_w, tile_h), mode="RGBA").save(
            tower_path
        )

        # 2. Run `ground` (flat pixel-art + extruded HD)
        ground_flat_path = base_dir / "ground_flat_pixel.png"
        ground_extruded_path = base_dir / "ground_extruded_hd.png"
        res_flat = run_ground(
            tex_path,
            ground_flat_path,
            tile_width=tile_w,
            tile_height=tile_h,
            thickness_px=0,
            pixel_art=True,
        )
        res_extruded = run_ground(
            tex_path,
            ground_extruded_path,
            tile_width=tile_w,
            tile_height=tile_h,
            thickness_px=24,
            pixel_art=False,
        )

        # Verify exact 2:1 diamond geometry and zero corner bleed
        assert res_flat["output_width"] == tile_w and res_flat["output_height"] == tile_h
        assert res_flat["diamond_inside_pixels"] == (tile_w * tile_h) // 2
        assert res_flat["outside_diamond_bleed_pixels"] == 0
        assert res_extruded["output_width"] == tile_w and res_extruded["output_height"] == tile_h + 24
        assert res_extruded["outside_diamond_bleed_pixels"] == 0

        # 3. Run `prop-slice` on 2x2 tower
        prop_out_dir = base_dir / "tower_slices"
        res_prop = run_prop_slice(
            tower_path,
            prop_out_dir,
            rows=2,
            cols=2,
            tile_width=tile_w,
            tile_height=tile_h,
            slice_mode="strips",
        )
        assert res_prop["slice_count"] == 3, f"Expected 3 strips for 2x2, got {res_prop['slice_count']}"
        assert (
            res_prop["reconstruction_max_diff"] == 0
        ), f"Expected exact reconstruction max_diff == 0, got {res_prop['reconstruction_max_diff']}"

        # 4. Run `export`
        export_dir = base_dir / "export"
        res_export = run_export(
            ground_paths=[ground_flat_path, ground_extruded_path],
            prop_dirs=[prop_out_dir],
            output_dir=export_dir,
            tile_width=tile_w,
            tile_height=tile_h,
            name="isometric_tileset",
        )

        # 5. Validate Tiled .tsx XML
        tsx_tree = ET.parse(res_export["tiled_tsx"])
        tsx_root = tsx_tree.getroot()
        assert tsx_root.tag == "tileset"
        grid_el = tsx_root.find("grid")
        assert grid_el is not None
        assert grid_el.attrib.get("orientation") == "isometric"
        assert int(grid_el.attrib["width"]) == tile_w
        assert int(grid_el.attrib["height"]) == tile_h
        assert tsx_root.find("tileoffset") is not None
        assert int(tsx_root.attrib["tilecount"]) == res_export["tile_count"]

        # 6. Validate Godot 4 .tres headers & fields
        tres_text = Path(res_export["godot_tres"]).read_text(encoding="utf-8")
        assert '[gd_resource type="TileSet"' in tres_text
        assert '[sub_resource type="TileSetAtlasSource"' in tres_text
        assert "tile_shape = 1" in tres_text
        assert f"tile_size = Vector2i({tile_w}, {tile_h})" in tres_text
        assert f"texture_region_size = Vector2i({res_export['cell_width']}, {res_export['cell_height']})" in tres_text

        # 7. Validate Unity JSON
        unity_data = json.loads(Path(res_export["unity_json"]).read_text(encoding="utf-8"))
        assert unity_data["tileWidth"] == tile_w
        assert unity_data["tileHeight"] == tile_h
        assert unity_data["pixelsPerUnit"] == tile_w
        assert unity_data["grid"]["cellSize"]["x"] == 1.0
        assert unity_data["grid"]["cellSize"]["y"] == 0.5
        assert len(unity_data["tiles"]) == res_export["tile_count"]

        metrics = {
            "status": "SELF-TEST PASSED",
            "tile_geometry": f"{tile_w}x{tile_h} (2:1 dimetric)",
            "ground_flat_pixel_art": {
                "diamond_area_px": res_flat["diamond_inside_pixels"],
                "expected_area_px": res_flat["diamond_expected_area"],
                "outside_bleed_px": res_flat["outside_diamond_bleed_pixels"],
            },
            "ground_extruded_hd": {
                "output_size": f"{res_extruded['output_width']}x{res_extruded['output_height']}",
                "thickness_px": res_extruded["thickness_px"],
                "outside_bleed_px": res_extruded["outside_diamond_bleed_pixels"],
            },
            "prop_slice_2x2": {
                "slice_count": res_prop["slice_count"],
                "origin": [res_prop["anchor"]["origin_x"], res_prop["anchor"]["origin_y"]],
                "reconstruction_max_diff": res_prop["reconstruction_max_diff"],
            },
            "export": {
                "tile_count": res_export["tile_count"],
                "atlas_size": f"{res_export['atlas_width']}x{res_export['atlas_height']}",
                "cell_size": f"{res_export['cell_width']}x{res_export['cell_height']}",
                "godot_tres_valid": True,
                "tiled_tsx_xml_valid": True,
                "unity_json_valid": True,
            },
        }
        return metrics
    finally:
        if tmp_ctx is not None and not keep_artifacts:
            tmp_ctx.cleanup()


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="2.5D Isometric (2:1 Dimetric) Tile & Multi-Tile Building Slicing Pipeline"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ground
    p_ground = sub.add_parser("ground", help="Convert top-down texture into a 2:1 diamond tile")
    p_ground.add_argument("input", type=Path, help="Input top-down texture image")
    p_ground.add_argument("output", type=Path, help="Output isometric tile PNG")
    p_ground.add_argument("--tile-width", type=int, default=128, help="Diamond width (must be 2*H)")
    p_ground.add_argument("--tile-height", type=int, default=64, help="Diamond height (even)")
    p_ground.add_argument(
        "--thickness-px", type=int, default=0, help="Optional 3D extruded cliff thickness in pixels"
    )
    p_ground.add_argument(
        "--pixel-art",
        action="store_true",
        help="Use crisp 2-px staircase pixel-art diamond mask with nearest sampling",
    )
    p_ground.add_argument(
        "--preview", type=Path, default=None, help="Optional path for 4x4 seamless tiling preview PNG"
    )

    # prop-slice
    p_prop = sub.add_parser(
        "prop-slice", help="Compute Y-sort anchor and slice N x M isometric building into strips"
    )
    p_prop.add_argument("input", type=Path, help="Input transparent RGBA isometric building sprite")
    p_prop.add_argument("output_dir", type=Path, help="Output directory for parts/ and metadata JSON")
    p_prop.add_argument("--rows", type=int, default=2, help="Footprint rows (down-left tiles)")
    p_prop.add_argument("--cols", type=int, default=2, help="Footprint cols (down-right tiles)")
    p_prop.add_argument("--tile-width", type=int, default=128, help="Diamond tile width")
    p_prop.add_argument("--tile-height", type=int, default=64, help="Diamond tile height")
    p_prop.add_argument(
        "--slice-mode",
        choices=["strips", "grid"],
        default="strips",
        help="strips (N+M-1 vertical strips) or grid (N*M tile slices)",
    )

    # export
    p_exp = sub.add_parser(
        "export", help="Pack ground tiles + prop slices and export Godot 4 / Tiled / Unity files"
    )
    p_exp.add_argument("output_dir", type=Path, help="Output directory for atlas and engine files")
    p_exp.add_argument(
        "--ground", type=Path, nargs="*", default=[], help="Ground tile PNG files to include"
    )
    p_exp.add_argument(
        "--prop-dir",
        type=Path,
        nargs="*",
        default=[],
        help="Prop slice output directories (containing prop_metadata.json) to include",
    )
    p_exp.add_argument("--tile-width", type=int, default=128, help="Diamond tile width")
    p_exp.add_argument("--tile-height", type=int, default=64, help="Diamond tile height")
    p_exp.add_argument("--name", type=str, default="isometric_tileset", help="Base tileset filename")
    p_exp.add_argument(
        "--godot-res-path",
        type=str,
        default=None,
        help="Godot res:// path for the atlas PNG (default: res://assets/<name>.png)",
    )
    p_exp.add_argument("--columns", type=int, default=None, help="Atlas columns (auto if omitted)")

    # self-test
    p_test = sub.add_parser("self-test", help="Run full synthetic verification suite")
    p_test.add_argument(
        "--work-dir", type=Path, default=None, help="Optional directory to inspect test outputs"
    )

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "ground":
        res = run_ground(
            input_path=args.input,
            output_path=args.output,
            tile_width=args.tile_width,
            tile_height=args.tile_height,
            thickness_px=args.thickness_px,
            pixel_art=args.pixel_art,
            preview_path=args.preview,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "prop-slice":
        res = run_prop_slice(
            input_path=args.input,
            output_dir=args.output_dir,
            rows=args.rows,
            cols=args.cols,
            tile_width=args.tile_width,
            tile_height=args.tile_height,
            slice_mode=args.slice_mode,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "export":
        res = run_export(
            ground_paths=args.ground,
            prop_dirs=args.prop_dir,
            output_dir=args.output_dir,
            tile_width=args.tile_width,
            tile_height=args.tile_height,
            name=args.name,
            godot_res_path=args.godot_res_path,
            columns=args.columns,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "self-test":
        metrics = run_self_test(work_dir=args.work_dir, keep_artifacts=args.work_dir is not None)
        print(json.dumps(metrics, indent=2))
        print("SELF-TEST PASSED")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
