#!/usr/bin/env python3
"""
Seamless Terrain & Dual-Grid Tileset Tools

Implements:
1. cross-prepare: 50% X/Y wraparound offset + magenta cross mask for AI inpainting.
2. quilt: Image Quilting (20%-25% overlap + DP minimum-error seam carving) for
   seamless organic textures without blurry edge feathering.
3. dual-grid: 16-tile (4x4) Dual-Grid spritesheet generator for Godot/Unity.
4. self-test: Synthetic smoke test verifying all subcommands.
"""

import argparse
import os
import sys
import tempfile
import numpy as np
from PIL import Image


def cross_prepare(input_path: str, output_path: str, mask_output_path: str | None = None, mask_width: int | None = None) -> None:
    img = Image.open(input_path).convert("RGBA")
    arr = np.array(img)
    h, w, _ = arr.shape

    shifted = np.roll(arr, shift=(h // 2, w // 2), axis=(0, 1))
    mw = mask_width if mask_width is not None else max(16, min(w, h) // 8)
    half_mw = mw // 2

    cy, cx = h // 2, w // 2
    y0, y1 = max(0, cy - half_mw), min(h, cy + half_mw)
    x0, x1 = max(0, cx - half_mw), min(w, cx + half_mw)

    masked = shifted.copy()
    masked[y0:y1, :, :3] = [255, 0, 255]
    masked[y0:y1, :, 3] = 255
    masked[:, x0:x1, :3] = [255, 0, 255]
    masked[:, x0:x1, 3] = 255

    Image.fromarray(masked, mode="RGBA").save(output_path)

    if mask_output_path:
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[y0:y1, :] = 255
        mask[:, x0:x1] = 255
        Image.fromarray(mask, mode="L").save(mask_output_path)


def _min_cut_vertical(err: np.ndarray) -> np.ndarray:
    """Find minimum-cost vertical seam path through an (H, W) error matrix."""
    h, w = err.shape
    dp = err.astype(np.float64).copy()
    back = np.zeros((h, w), dtype=np.int32)

    for y in range(1, h):
        prev = dp[y - 1]
        left = np.concatenate(([np.inf], prev[:-1]))
        mid = prev
        right = np.concatenate((prev[1:], [np.inf]))
        stacked = np.stack([left, mid, right], axis=0)
        best_dir = np.argmin(stacked, axis=0)  # 0: left (-1), 1: mid (0), 2: right (+1)
        dp[y] += np.min(stacked, axis=0)
        back[y] = np.arange(w) + (best_dir - 1)

    path = np.zeros(h, dtype=np.int32)
    path[-1] = int(np.argmin(dp[-1]))
    for y in range(h - 1, 0, -1):
        path[y - 1] = np.clip(back[y, path[y]], 0, w - 1)
    return path


def _seam_blend_horizontal(left_img: np.ndarray, right_img: np.ndarray, overlap: int) -> np.ndarray:
    """Stitch left_img and right_img horizontally along a DP minimum-error seam."""
    h = left_img.shape[0]
    a_ov = left_img[:, -overlap:, :3].astype(np.float64)
    b_ov = right_img[:, :overlap, :3].astype(np.float64)
    err = np.sum((a_ov - b_ov) ** 2, axis=2)
    cut = _min_cut_vertical(err)

    out_w = left_img.shape[1] + right_img.shape[1] - overlap
    out = np.zeros((h, out_w, left_img.shape[2]), dtype=left_img.dtype)
    out[:, : left_img.shape[1]] = left_img
    out[:, left_img.shape[1] :] = right_img[:, overlap:]

    ov_start = left_img.shape[1] - overlap
    for y in range(h):
        c = cut[y]
        out[y, ov_start + c : left_img.shape[1]] = right_img[y, c:overlap]
    return out


def _seam_blend_vertical(top_img: np.ndarray, bottom_img: np.ndarray, overlap: int) -> np.ndarray:
    """Stitch top_img and bottom_img vertically along a DP minimum-error seam."""
    return np.transpose(
        _seam_blend_horizontal(
            np.transpose(top_img, (1, 0, 2)),
            np.transpose(bottom_img, (1, 0, 2)),
            overlap,
        ),
        (1, 0, 2),
    )


def make_seamless_quilt(src_arr: np.ndarray, tile_size: int, overlap_ratio: float, rng: np.random.Generator) -> np.ndarray:
    """Create a seamless tile_size x tile_size texture via Image Quilting DP seams."""
    sh, sw, ch = src_arr.shape
    ov = max(12, min(tile_size // 3, int(round(tile_size * overlap_ratio))))

    # Sample a patch larger than tile_size so we can wrap-stitch both X and Y borders
    need = tile_size + ov
    if sh < need or sw < need:
        # Tile source if smaller than needed patch
        rep_y = (need // sh) + 2
        rep_x = (need // sw) + 2
        src_arr = np.tile(src_arr, (rep_y, rep_x, 1))
        sh, sw, _ = src_arr.shape

    # Sample 4 sub-patches to break repetition, then stitch 2x2 + wraparound
    half = (tile_size // 2) + ov
    patches = []
    for _ in range(4):
        y0 = int(rng.integers(0, sh - half + 1))
        x0 = int(rng.integers(0, sw - half + 1))
        patches.append(src_arr[y0 : y0 + half, x0 : x0 + half].copy())

    top_row = _seam_blend_horizontal(patches[0], patches[1], ov)
    bot_row = _seam_blend_horizontal(patches[2], patches[3], ov)
    combined = _seam_blend_vertical(top_row, bot_row, ov)

    # Wraparound horizontal seam: overlap rightmost `ov` onto leftmost `ov`
    cur_h, cur_w, _ = combined.shape
    if cur_w < tile_size + ov:
        combined = combined[:, :tile_size]
    else:
        left_part = combined[:, :tile_size]
        right_tail = combined[:, tile_size : tile_size + ov]
        a_ov = right_tail[:, :, :3].astype(np.float64)
        b_ov = left_part[:, :ov, :3].astype(np.float64)
        cut_x = _min_cut_vertical(np.sum((a_ov - b_ov) ** 2, axis=2))
        for y in range(cur_h):
            c = cut_x[y]
            left_part[y, :c] = right_tail[y, :c]
        combined = left_part

    # Wraparound vertical seam: overlap bottommost `ov` onto topmost `ov`
    cur_h, cur_w, _ = combined.shape
    if cur_h < tile_size + ov:
        combined = combined[:tile_size, :]
    else:
        top_part = combined[:tile_size, :]
        bot_tail = combined[tile_size : tile_size + ov, :]
        a_ov = np.transpose(bot_tail[:, :, :3], (1, 0, 2)).astype(np.float64)
        b_ov = np.transpose(top_part[:ov, :, :3], (1, 0, 2)).astype(np.float64)
        cut_y = _min_cut_vertical(np.sum((a_ov - b_ov) ** 2, axis=2))
        for x in range(cur_w):
            c = cut_y[x]
            top_part[:c, x] = bot_tail[:c, x]
        combined = top_part

    return combined[:tile_size, :tile_size]


def quilt_cmd(input_path: str, output_path: str, tile_size: int, overlap_ratio: float, variants: int, seed: int) -> None:
    if not (0.10 <= overlap_ratio <= 0.40):
        raise ValueError("overlap_ratio should typically be between 0.20 and 0.25 (allowed 0.10-0.40).")

    img = Image.open(input_path).convert("RGBA")
    src_arr = np.array(img)
    rng = np.random.default_rng(seed)

    base, ext = os.path.splitext(output_path)
    if variants <= 1:
        out_arr = make_seamless_quilt(src_arr, tile_size, overlap_ratio, rng)
        Image.fromarray(out_arr, mode="RGBA").save(output_path)
    else:
        for i in range(variants):
            out_arr = make_seamless_quilt(src_arr, tile_size, overlap_ratio, rng)
            var_path = f"{base}_v{i + 1}{ext}"
            Image.fromarray(out_arr, mode="RGBA").save(var_path)


def _corner_mask(cell_size: int, tl: int, tr: int, br: int, bl: int, pixel_art: bool) -> np.ndarray:
    """
    Generate an alpha mask (0..255) for a Dual-Grid tile given 4 corner bits (TL, TR, BR, BL).
    """
    yy, xx = np.mgrid[0:cell_size, 0:cell_size]
    # Normalize coordinates to [-1, 1]
    ny = (yy + 0.5) / cell_size * 2.0 - 1.0
    nx = (xx + 0.5) / cell_size * 2.0 - 1.0

    # Bilinear interpolation of corner weights
    u = (nx + 1.0) * 0.5
    v = (ny + 1.0) * 0.5
    val = (
        tl * (1.0 - u) * (1.0 - v)
        + tr * u * (1.0 - v)
        + bl * (1.0 - u) * v
        + br * u * v
    )

    if pixel_art:
        return np.where(val >= 0.5, 255, 0).astype(np.uint8)
    else:
        # Crisp anti-aliased transition band (1-2px) without wide blurry feathering
        edge = np.clip((val - 0.5) * (cell_size * 0.35) + 0.5, 0.0, 1.0)
        return (edge * 255.0).astype(np.uint8)


def dual_grid_cmd(input_path: str, output_path: str, cell_size: int, pixel_art: bool) -> None:
    img = Image.open(input_path).convert("RGBA")
    if img.size != (cell_size, cell_size):
        resample = Image.Resampling.NEAREST if pixel_art else Image.Resampling.LANCZOS
        img = img.resize((cell_size, cell_size), resample=resample)
    base_arr = np.array(img)

    sheet = np.zeros((cell_size * 4, cell_size * 4, 4), dtype=np.uint8)
    for idx in range(16):
        tl = (idx >> 3) & 1
        tr = (idx >> 2) & 1
        br = (idx >> 1) & 1
        bl = idx & 1
        alpha = _corner_mask(cell_size, tl, tr, br, bl, pixel_art)

        tile = base_arr.copy()
        tile[:, :, 3] = np.minimum(tile[:, :, 3], alpha)

        row, col = divmod(idx, 4)
        sheet[row * cell_size : (row + 1) * cell_size, col * cell_size : (col + 1) * cell_size] = tile

    Image.fromarray(sheet, mode="RGBA").save(output_path)


def self_test() -> None:
    rng = np.random.default_rng(42)
    synth = rng.integers(40, 200, size=(128, 128, 4), dtype=np.uint8)
    synth[:, :, 3] = 255

    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "src.png")
        shifted = os.path.join(tmp, "shifted.png")
        mask = os.path.join(tmp, "mask.png")
        quilted = os.path.join(tmp, "quilted.png")
        dg = os.path.join(tmp, "dual_grid.png")

        Image.fromarray(synth, mode="RGBA").save(src)
        cross_prepare(src, shifted, mask)
        quilt_cmd(src, quilted, tile_size=64, overlap_ratio=0.22, variants=1, seed=42)
        dual_grid_cmd(quilted, dg, cell_size=32, pixel_art=True)

        assert Image.open(shifted).size == (128, 128)
        assert Image.open(mask).size == (128, 128)
        assert Image.open(quilted).size == (64, 64)
        assert Image.open(dg).size == (128, 128)

    print("SELF-TEST PASSED")


def main() -> None:
    parser = argparse.ArgumentParser(description="Seamless Terrain & Dual-Grid Tileset Tools")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_cross = sub.add_parser("cross-prepare", help="Shift 50% and paint magenta cross mask for AI inpainting")
    p_cross.add_argument("--input", required=True)
    p_cross.add_argument("--output", required=True)
    p_cross.add_argument("--mask-output", default=None)
    p_cross.add_argument("--mask-width", type=int, default=None)

    p_quilt = sub.add_parser("quilt", help="Image Quilting DP seam carving for seamless organic tiles")
    p_quilt.add_argument("--input", required=True)
    p_quilt.add_argument("--output", required=True)
    p_quilt.add_argument("--tile-size", type=int, default=256)
    p_quilt.add_argument("--overlap-ratio", type=float, default=0.22)
    p_quilt.add_argument("--variants", type=int, default=1)
    p_quilt.add_argument("--seed", type=int, default=0)

    p_dg = sub.add_parser("dual-grid", help="Generate 16-tile (4x4) Dual-Grid spritesheet")
    p_dg.add_argument("--input", required=True)
    p_dg.add_argument("--output", required=True)
    p_dg.add_argument("--cell-size", type=int, default=64)
    p_dg.add_argument("--pixel-art", action="store_true")

    sub.add_parser("self-test", help="Run built-in verification test")

    args = parser.parse_args()
    if args.cmd == "cross-prepare":
        cross_prepare(args.input, args.output, args.mask_output, args.mask_width)
    elif args.cmd == "quilt":
        quilt_cmd(args.input, args.output, args.tile_size, args.overlap_ratio, args.variants, args.seed)
    elif args.cmd == "dual-grid":
        dual_grid_cmd(args.input, args.output, args.cell_size, args.pixel_art)
    elif args.cmd == "self-test":
        self_test()


if __name__ == "__main__":
    main()
