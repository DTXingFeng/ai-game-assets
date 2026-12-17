#!/usr/bin/env python3
"""
AI Pixel Art Fixer (v2)

Turns messy, blurry, anti-aliased, off-grid AI-generated pixel art into true 1x1
pixel-perfect game sprites and textures via:
1. Full-resolution border BFS background removal BEFORE downscaling (seals 1px
   outlines so flood-fill never leaks into bright interior highlights).
2. FFT gradient-spectrum fractional grid detection + FFT phase locking (finds
   exact non-integer pseudo-pixel steps like 10.25px and aligns cell boundaries).
3. Foreground-only K-Means++ quantization (never wastes palette slots on the
   background, preserving rare 1px gold/vivid accents even at 16 colors).
4. Two-stage decoupled reconstruction (quantized structural majority vote +
   true-color winning-label recovery, or strict palette snapping).
"""

import argparse
import collections
import glob
import json
import os
import tempfile
import numpy as np
from PIL import Image, ImageFilter


def _gradient_profile(gray: np.ndarray, axis: int) -> np.ndarray:
    """Compute 1D edge magnitude profile along x (axis=1) or y (axis=0)."""
    if axis == 1:
        diff = np.abs(np.diff(gray, axis=1))
        prof = np.mean(diff, axis=0)
    else:
        diff = np.abs(np.diff(gray, axis=0))
        prof = np.mean(diff, axis=1)
    return prof


def _detect_step_and_phase_fft(profile: np.ndarray, min_step: float = 2.0, max_step: float = 64.0) -> tuple[float, float, float]:
    """
    Detect exact fractional pixel step and sub-pixel grid boundary phase offset
    using the FFT spectrum of the 1D gradient profile.
    Returns (step, phase_offset_px, snr).
    """
    n = len(profile)
    max_s = min(max_step, max(min_step + 1.0, n / 6.0))
    if n < 16:
        return 1.0, 0.0, 0.0

    p = profile - np.mean(profile)
    # Hann window reduces spectral leakage for non-integer cycles
    win = np.hanning(n)
    fft_vals = np.fft.rfft(p * win)
    mag = np.abs(fft_vals)
    freqs = np.fft.rfftfreq(n, d=1.0)

    mask = (freqs >= 1.0 / max_s) & (freqs <= 1.0 / min_step)
    idxs = np.where(mask)[0]
    if len(idxs) == 0:
        return 1.0, 0.0, 0.0

    med = float(np.median(mag[idxs])) + 1e-12
    # Score candidate frequencies: favor fundamental period (if f/2 also has strong energy, prefer f/2!)
    best_idx = int(idxs[np.argmax(mag[idxs])])
    best_snr = float(mag[best_idx] / med)

    # Check if the half-frequency (double step = fundamental if best_idx was a 2nd harmonic) is also strong
    half_idx = best_idx // 2
    if half_idx >= 1 and (1.0 / freqs[half_idx]) <= max_s:
        lo = max(1, half_idx - 1)
        hi = min(len(mag) - 1, half_idx + 1)
        local_half = lo + int(np.argmax(mag[lo : hi + 1]))
        half_snr = float(mag[local_half] / med)
        if half_snr >= max(6.0, best_snr * 0.55):
            best_idx = local_half
            best_snr = half_snr

    # Parabolic interpolation in frequency domain for sub-bin accuracy
    peak_bin = float(best_idx)
    if 1 <= best_idx < len(mag) - 1:
        y0, y1, y2 = mag[best_idx - 1], mag[best_idx], mag[best_idx + 1]
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            delta = 0.5 * (y0 - y2) / denom
            if abs(delta) < 0.5:
                peak_bin = best_idx + delta

    step = float(n / max(peak_bin, 1e-6))

    # Refine phase offset by maximizing gradient energy directly on lattice lines (off + k * step)
    best_off = 0.0
    best_edge_score = -1e9
    num_phases = max(12, min(48, int(round(step * 2))))
    for off in np.linspace(0.0, step, num_phases, endpoint=False):
        k_max = int((n - 1 - off) / step)
        if k_max < 2:
            continue
        ks = np.arange(0, k_max + 1, dtype=np.float64)
        edge_idx = np.clip(np.round(off + ks * step).astype(int), 0, n - 1)
        mid_idx = np.clip(np.round(off + (ks + 0.5) * step).astype(int), 0, n - 1)
        score = float(np.mean(profile[edge_idx]) - np.mean(profile[mid_idx]))
        if score > best_edge_score:
            best_edge_score = score
            best_off = float(off)

    return step, best_off, best_snr


def detect_grid(img: Image.Image, pixel_size_override: float | None = None) -> dict:
    """Detect fractional pseudo-pixel step_x, step_y, phase offsets, and native (cols, rows)."""
    w, h = img.size
    if pixel_size_override is not None and pixel_size_override >= 1.0:
        step = float(pixel_size_override)
        cols = max(1, int(round(w / step)))
        rows = max(1, int(round(h / step)))
        return {
            "input_size": [w, h],
            "step_x": round(step, 3),
            "step_y": round(step, 3),
            "offset_x": 0.0,
            "offset_y": 0.0,
            "native_cols": cols,
            "native_rows": rows,
            "snr": 99.0,
            "method": "manual_override",
        }

    rgb = np.array(img.convert("RGB"), dtype=np.float64)
    gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]

    prof_x = _gradient_profile(gray, axis=1)
    prof_y = _gradient_profile(gray, axis=0)

    sx, ox, snr_x = _detect_step_and_phase_fft(prof_x)
    sy, oy, snr_y = _detect_step_and_phase_fft(prof_y)

    # Cross-axis reconciliation for square pixel art
    lo, hi = min(sx, sy), max(sx, sy)
    ratio = hi / max(lo, 1e-6)
    nearest_mult = round(ratio)
    if nearest_mult >= 2 and abs(ratio - nearest_mult) <= 0.12:
        # Prefer whichever axis has significantly higher SNR, or fundamental lo
        if snr_x > snr_y * 1.4:
            sy = sx
        elif snr_y > snr_x * 1.4:
            sx = sy
        else:
            sx = sy = lo
    elif abs(sx - sy) / max(sx, sy, 1.0) <= 0.12:
        step = (sx * snr_x + sy * snr_y) / max(snr_x + snr_y, 1e-6)
        sx = sy = step

    cols = max(1, int(round((w - ox) / sx)))
    rows = max(1, int(round((h - oy) / sy)))
    return {
        "input_size": [w, h],
        "step_x": round(float(sx), 3),
        "step_y": round(float(sy), 3),
        "offset_x": round(float(ox), 2),
        "offset_y": round(float(oy), 2),
        "native_cols": cols,
        "native_rows": rows,
        "snr": round(float((snr_x + snr_y) * 0.5), 2),
        "method": "fft_phase_locked",
    }


def _parse_hex_palette(hex_str: str) -> np.ndarray:
    colors = []
    for token in hex_str.split(","):
        t = token.strip().lstrip("#")
        if len(t) != 6:
            raise ValueError(f"Invalid hex color: {token}")
        colors.append([int(t[0:2], 16), int(t[2:4], 16), int(t[4:6], 16)])
    if not colors:
        raise ValueError("Custom palette cannot be empty.")
    return np.array(colors, dtype=np.float64)


def _kmeans_pp_palette(fg_pixels: np.ndarray, k: int, seed: int = 42, iters: int = 12) -> np.ndarray:
    """
    Deterministic K-Means++ on foreground-only RGB pixels.
    Farthest-first seeding guarantees small vivid accents (gold hilts, gems, highlights)
    always get represented instead of being drowned out by large gray/flat regions.
    """
    n = len(fg_pixels)
    if n == 0:
        return np.zeros((1, 3), dtype=np.float64)
    # Subsample deterministically for speed on large images
    rng = np.random.default_rng(seed)
    if n > 24000:
        idx = rng.choice(n, size=24000, replace=False)
        pts = fg_pixels[idx].astype(np.float64)
    else:
        pts = fg_pixels.astype(np.float64)

    k = max(1, min(k, len(pts)))
    # Farthest-point seeding (deterministic max-min distance) preserves rare accent colors!
    centers = np.empty((k, 3), dtype=np.float64)
    centers[0] = np.median(pts, axis=0)
    min_d2 = np.sum((pts - centers[0]) ** 2, axis=1)
    for c in range(1, k):
        next_idx = int(np.argmax(min_d2))
        centers[c] = pts[next_idx]
        d2 = np.sum((pts - centers[c]) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, d2)

    # Lloyd refinement iterations
    for _ in range(iters):
        dists = np.sum((pts[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        assign = np.argmin(dists, axis=1)
        changed = False
        for c in range(k):
            mask = assign == c
            if np.any(mask):
                new_c = np.mean(pts[mask], axis=0)
                if np.sum((new_c - centers[c]) ** 2) > 0.25:
                    centers[c] = new_c
                    changed = True
        if not changed:
            break

    return np.clip(np.round(centers), 0, 255)


def _assign_palette(rgb: np.ndarray, palette: np.ndarray) -> np.ndarray:
    """Assign each pixel in (H, W, 3) to nearest color index in palette (K, 3)."""
    h, w, _ = rgb.shape
    flat = rgb.reshape(-1, 3).astype(np.float64)
    pal_f = palette.astype(np.float64)
    labels = np.empty(flat.shape[0], dtype=np.int32)
    chunk = 65536
    for i in range(0, flat.shape[0], chunk):
        sub = flat[i : i + chunk]
        dists = np.sum((sub[:, None, :] - pal_f[None, :, :]) ** 2, axis=2)
        labels[i : i + chunk] = np.argmin(dists, axis=1)
    return labels.reshape(h, w)


def _flood_fill_transparent(rgba: np.ndarray, tolerance: int = 18) -> np.ndarray:
    """Remove solid/noisy outer background via 4-connected BFS flood-fill from borders."""
    out = rgba.copy()
    h, w, _ = out.shape
    visited = np.zeros((h, w), dtype=bool)
    queue: collections.deque[tuple[int, int]] = collections.deque()

    corners = np.array(
        [out[0, 0, :3], out[0, -1, :3], out[-1, 0, :3], out[-1, -1, :3]], dtype=np.float64
    )
    bg_rgb = np.median(corners, axis=0)
    tol_sq = float(tolerance * tolerance * 3)

    rgb_f = out[:, :, :3].astype(np.float64)
    diff = rgb_f - bg_rgb[None, None, :]
    is_bg = (out[:, :, 3] < 128) | (np.sum(diff * diff, axis=2) <= tol_sq)

    for x in range(w):
        for y in (0, h - 1):
            if not visited[y, x] and is_bg[y, x]:
                visited[y, x] = True
                queue.append((y, x))
    for y in range(h):
        for x in (0, w - 1):
            if not visited[y, x] and is_bg[y, x]:
                visited[y, x] = True
                queue.append((y, x))

    while queue:
        cy, cx = queue.popleft()
        out[cy, cx] = [0, 0, 0, 0]
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and is_bg[ny, nx]:
                visited[ny, nx] = True
                queue.append((ny, nx))

    return out


def fix_pixel_art(
    img: Image.Image,
    pixel_size: float | None = None,
    mode: str = "true-color",
    num_colors: int = 24,
    custom_palette_hex: str | None = None,
    transparent_bg: bool = False,
    bg_tolerance: int = 18,
    upscale: int = 1,
) -> tuple[Image.Image, dict]:
    """
    Reconstruct native 1x1 pixel art using:
    1. Full-res border BFS background removal (before downscaling!)
    2. FFT phase-locked fractional grid detection
    3. Foreground-only K-Means++ quantization + two-stage decoupled placement/color
    """
    grid_info = detect_grid(img, pixel_size_override=pixel_size)
    rgba = np.array(img.convert("RGBA"), dtype=np.uint8)

    # Remove background at FULL resolution first so 1px dark outlines stay 100% sealed!
    if transparent_bg:
        rgba = _flood_fill_transparent(rgba, tolerance=bg_tolerance)

    sx = grid_info["step_x"]
    sy = grid_info["step_y"]
    ox = grid_info["offset_x"]
    oy = grid_info["offset_y"]
    cols = grid_info["native_cols"]
    rows = grid_info["native_rows"]
    h, w, _ = rgba.shape

    custom_pal = _parse_hex_palette(custom_palette_hex) if custom_palette_hex else None
    if custom_pal is not None:
        mode = "palette"

    fg_mask = rgba[:, :, 3] >= 128
    fg_pixels = rgba[:, :, :3][fg_mask]
    struct_k = len(custom_pal) if custom_pal is not None else max(8, min(48, num_colors))

    if custom_pal is not None:
        palette = custom_pal.astype(np.uint8)
    else:
        palette = _kmeans_pp_palette(fg_pixels, k=struct_k).astype(np.uint8)

    labels = _assign_palette(rgba[:, :, :3], palette)
    out = np.zeros((rows, cols, 4), dtype=np.uint8)

    for r in range(rows):
        y0 = max(0, int(np.floor(oy + r * sy)))
        y1 = min(h, max(y0 + 1, int(np.ceil(oy + (r + 1) * sy))))
        if y0 >= h:
            continue
        ch = y1 - y0
        wy = np.exp(-2.2 * (np.linspace(-1.0, 1.0, ch) ** 2)) if ch > 1 else np.array([1.0])

        for c in range(cols):
            x0 = max(0, int(np.floor(ox + c * sx)))
            x1 = min(w, max(x0 + 1, int(np.ceil(ox + (c + 1) * sx))))
            if x0 >= w:
                continue
            cw = x1 - x0
            wx = np.exp(-2.2 * (np.linspace(-1.0, 1.0, cw) ** 2)) if cw > 1 else np.array([1.0])

            weights = wy[:, None] * wx[None, :]
            cell_rgba = rgba[y0:y1, x0:x1]
            opaque_mask = cell_rgba[:, :, 3] >= 128

            if float(np.sum(weights[opaque_mask])) < float(np.sum(weights)) * 0.45:
                out[r, c] = [0, 0, 0, 0]
                continue

            # Stage 1: Center-weighted majority vote on quantized foreground labels
            cell_labels = labels[y0:y1, x0:x1][opaque_mask]
            cell_w = weights[opaque_mask]
            uniq, inv = np.unique(cell_labels, return_inverse=True)
            sums = np.bincount(inv, weights=cell_w)
            win_label = uniq[int(np.argmax(sums))]

            # Stage 2: Color recovery
            if mode == "palette":
                out[r, c, :3] = palette[win_label]
            else:
                win_mask = opaque_mask & (labels[y0:y1, x0:x1] == win_label)
                w_win = weights[win_mask][:, None]
                orig_rgb = cell_rgba[:, :, :3][win_mask].astype(np.float64)
                mean_rgb = np.sum(orig_rgb * w_win, axis=0) / max(float(np.sum(w_win)), 1e-8)
                out[r, c, :3] = np.clip(np.round(mean_rgb), 0, 255).astype(np.uint8)
            out[r, c, 3] = 255

    result_img = Image.fromarray(out, mode="RGBA")
    if upscale > 1:
        result_img = result_img.resize((cols * upscale, rows * upscale), Image.Resampling.NEAREST)

    grid_info["output_size"] = list(result_img.size)
    grid_info["mode"] = mode
    return result_img, grid_info


def self_test() -> None:
    """Synthetic verification: anti-aliased 8x AI pixel-art sprite with rare 1px gold accent."""
    native = np.full((16, 16, 4), [220, 224, 230, 255], dtype=np.uint8)
    native[2:14, 3:13] = [24, 24, 36, 255]
    for y in range(3, 13):
        for x in range(4, 12):
            native[y, x] = [56, 128, 210, 255] if (x + y) % 2 == 0 else [82, 162, 238, 255]
    native[4:12, 7:9] = [210, 64, 72, 255]
    native[5, 6] = [255, 220, 64, 255]
    native[6, 6] = [255, 220, 64, 255]

    rng = np.random.default_rng(7)
    upscaled = Image.fromarray(native, mode="RGBA").resize((128, 128), Image.Resampling.NEAREST)
    blurred = upscaled.filter(ImageFilter.GaussianBlur(radius=1.0))
    noisy = np.array(blurred, dtype=np.int16)
    noisy[:, :, :3] = np.clip(noisy[:, :, :3] + rng.integers(-4, 5, size=(128, 128, 3)), 0, 255)
    messy_img = Image.fromarray(noisy.astype(np.uint8), mode="RGBA")

    with tempfile.TemporaryDirectory() as tmp:
        info = detect_grid(messy_img)
        assert abs(info["step_x"] - 8.0) < 0.4, f"Expected step ~8.0, got {info}"

        fixed_true, _ = fix_pixel_art(messy_img, mode="true-color", transparent_bg=True)
        arr_true = np.array(fixed_true)
        assert arr_true[0, 0, 3] == 0
        assert set(np.unique(arr_true[:, :, 3]).tolist()).issubset({0, 255})
        # Check gold highlight survived both true-color AND 8-color foreground-only K-Means++!
        fixed_pal, _ = fix_pixel_art(messy_img, mode="palette", num_colors=8, transparent_bg=True)
        arr_pal = np.array(fixed_pal)
        has_gold = np.any((arr_pal[:, :, 0] > 200) & (arr_pal[:, :, 1] > 180) & (arr_pal[:, :, 2] < 110) & (arr_pal[:, :, 3] == 255))
        assert has_gold, "Foreground-only K-Means++ lost rare gold accent!"
        fixed_pal.save(os.path.join(tmp, "out.png"))

    print("SELF-TEST PASSED", json.dumps(info))


def main() -> None:
    parser = argparse.ArgumentParser(description="AI Pixel Art Fixer v2 (FFT Phase-Locked Grid & Foreground K-Means++)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_det = sub.add_parser("detect", help="Detect fractional pseudo-pixel step and phase offset")
    p_det.add_argument("--input", required=True)

    p_fix = sub.add_parser("fix", help="Fix a single AI pixel art image")
    p_fix.add_argument("--input", required=True)
    p_fix.add_argument("--output", required=True)
    p_fix.add_argument("--pixel-size", type=float, default=None)
    p_fix.add_argument("--mode", choices=["true-color", "palette"], default="true-color")
    p_fix.add_argument("--colors", type=int, default=24)
    p_fix.add_argument("--palette", default=None, help="Comma-separated 6-digit hex colors")
    p_fix.add_argument("--transparent-bg", action="store_true")
    p_fix.add_argument("--bg-tolerance", type=int, default=18)
    p_fix.add_argument("--upscale", type=int, default=1)

    p_bat = sub.add_parser("batch", help="Batch fix all PNG/JPG images in a directory")
    p_bat.add_argument("--input-dir", required=True)
    p_bat.add_argument("--output-dir", required=True)
    p_bat.add_argument("--pixel-size", type=float, default=None)
    p_bat.add_argument("--mode", choices=["true-color", "palette"], default="true-color")
    p_bat.add_argument("--colors", type=int, default=24)
    p_bat.add_argument("--palette", default=None)
    p_bat.add_argument("--transparent-bg", action="store_true")
    p_bat.add_argument("--bg-tolerance", type=int, default=18)
    p_bat.add_argument("--upscale", type=int, default=1)

    sub.add_parser("self-test", help="Run synthetic verification test")

    args = parser.parse_args()
    if args.cmd == "detect":
        print(json.dumps(detect_grid(Image.open(args.input)), indent=2))
    elif args.cmd == "fix":
        out_img, info = fix_pixel_art(
            Image.open(args.input),
            pixel_size=args.pixel_size,
            mode=args.mode,
            num_colors=args.colors,
            custom_palette_hex=args.palette,
            transparent_bg=args.transparent_bg,
            bg_tolerance=args.bg_tolerance,
            upscale=args.upscale,
        )
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        out_img.save(args.output)
        print(json.dumps(info, indent=2))
    elif args.cmd == "batch":
        os.makedirs(args.output_dir, exist_ok=True)
        files = sorted(
            glob.glob(os.path.join(args.input_dir, "*.png"))
            + glob.glob(os.path.join(args.input_dir, "*.jpg"))
            + glob.glob(os.path.join(args.input_dir, "*.jpeg"))
        )
        results = []
        for f in files:
            out_img, info = fix_pixel_art(
                Image.open(f),
                pixel_size=args.pixel_size,
                mode=args.mode,
                num_colors=args.colors,
                custom_palette_hex=args.palette,
                transparent_bg=args.transparent_bg,
                bg_tolerance=args.bg_tolerance,
                upscale=args.upscale,
            )
            stem = os.path.splitext(os.path.basename(f))[0]
            out_img.save(os.path.join(args.output_dir, f"{stem}.png"))
            info["file"] = os.path.basename(f)
            results.append(info)
        print(json.dumps({"processed": len(results), "items": results}, indent=2))
    elif args.cmd == "self-test":
        self_test()


if __name__ == "__main__":
    main()
