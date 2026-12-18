#!/usr/bin/env python3
"""
AI Pixel Art Fixer (v3)

Turns messy, blurry, anti-aliased, off-grid AI-generated pixel art into true 1x1
pixel-perfect game sprites, icons, badges, and textures via:
1. Full-resolution border BFS background removal BEFORE downscaling (seals 1px
   outlines so flood-fill never leaks into bright interior highlights).
2. FFT gradient-spectrum fractional grid detection + FFT phase locking (finds
   exact non-integer pseudo-pixel steps like 10.25px and aligns cell boundaries).
3. Perceptual OKLab (or sRGB) foreground-only K-Means++ quantization and palette
   locking (prevents warm/cool metallic hue drift and preserves rare 1px accents).
4. Two-stage decoupled reconstruction with configurable silhouette coverage
   (--coverage 0.45), plus optional multi-pass contrast-protected denoise
   (--denoise-passes / --keep-contrast) that removes isolated muddy noise while
   locking 1px rivets and star-tip highlights untouched.
5. Optional floating-speck pruning (--prune-specks), 1px dark outline
   (--outline-color), and transparent safe-margin padding (--safe-margin).
"""

import argparse
import collections
import glob
import json
import os
import tempfile
import numpy as np
from PIL import Image, ImageFilter


def _srgb_to_oklab(rgb: np.ndarray) -> np.ndarray:
    """
    Convert sRGB uint8/float [0..255] array of shape (..., 3) to perceptual OKLab.
    Exact Bjorn Ottosson formulation for hue-accurate palette locking.
    """
    c = np.clip(rgb.astype(np.float64) / 255.0, 0.0, 1.0)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]

    l_ = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m_ = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s_ = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b

    l_c = np.cbrt(np.maximum(l_, 0.0))
    m_c = np.cbrt(np.maximum(m_, 0.0))
    s_c = np.cbrt(np.maximum(s_, 0.0))

    L = 0.2104542553 * l_c + 0.7936177850 * m_c - 0.0040720468 * s_c
    a = 1.9779984951 * l_c - 2.4285922050 * m_c + 0.4505937099 * s_c
    b_out = 0.0259040371 * l_c + 0.7827717662 * m_c - 0.8086757660 * s_c
    return np.stack([L, a, b_out], axis=-1)


def _oklab_to_srgb(lab: np.ndarray) -> np.ndarray:
    """Convert OKLab array of shape (..., 3) back to sRGB [0..255] float64."""
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    l_c = L + 0.3963377774 * a + 0.2158037573 * b
    m_c = L - 0.1055613458 * a - 0.0638541728 * b
    s_c = L - 0.0894841775 * a - 1.2914855480 * b

    l_ = l_c ** 3
    m_ = m_c ** 3
    s_ = s_c ** 3

    r = +4.0767416621 * l_ - 3.3077115913 * m_ + 0.2309699292 * s_
    g = -1.2684380046 * l_ + 2.6097574011 * m_ - 0.3413193965 * s_
    b_lin = -0.0041960863 * l_ - 0.7034186147 * m_ + 1.7076147010 * s_
    lin = np.clip(np.stack([r, g, b_lin], axis=-1), 0.0, 1.0)
    srgb = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * (lin ** (1.0 / 2.4)) - 0.055)
    return np.clip(srgb * 255.0, 0.0, 255.0)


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
    win = np.hanning(n)
    fft_vals = np.fft.rfft(p * win)
    mag = np.abs(fft_vals)
    freqs = np.fft.rfftfreq(n, d=1.0)

    mask = (freqs >= 1.0 / max_s) & (freqs <= 1.0 / min_step)
    idxs = np.where(mask)[0]
    if len(idxs) == 0:
        return 1.0, 0.0, 0.0

    med = float(np.median(mag[idxs])) + 1e-12
    best_idx = int(idxs[np.argmax(mag[idxs])])
    best_snr = float(mag[best_idx] / med)

    half_idx = best_idx // 2
    if half_idx >= 1 and (1.0 / freqs[half_idx]) <= max_s:
        lo = max(1, half_idx - 1)
        hi = min(len(mag) - 1, half_idx + 1)
        local_half = lo + int(np.argmax(mag[lo : hi + 1]))
        half_snr = float(mag[local_half] / med)
        if half_snr >= max(6.0, best_snr * 0.55):
            best_idx = local_half
            best_snr = half_snr

    peak_bin = float(best_idx)
    if 1 <= best_idx < len(mag) - 1:
        y0, y1, y2 = mag[best_idx - 1], mag[best_idx], mag[best_idx + 1]
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            delta = 0.5 * (y0 - y2) / denom
            if abs(delta) < 0.5:
                peak_bin = best_idx + delta

    step = float(n / max(peak_bin, 1e-6))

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

    lo, hi = min(sx, sy), max(sx, sy)
    ratio = hi / max(lo, 1e-6)
    nearest_mult = round(ratio)
    if nearest_mult >= 2 and abs(ratio - nearest_mult) <= 0.12:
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


def _parse_hex_color(token: str) -> np.ndarray:
    t = token.strip().lstrip("#")
    if len(t) != 6:
        raise ValueError(f"Invalid hex color: {token}")
    return np.array([int(t[0:2], 16), int(t[2:4], 16), int(t[4:6], 16)], dtype=np.uint8)


def _parse_hex_palette(hex_str: str) -> np.ndarray:
    colors = []
    for token in hex_str.split(","):
        if token.strip():
            colors.append(_parse_hex_color(token))
    if not colors:
        raise ValueError("Custom palette cannot be empty.")
    return np.array(colors, dtype=np.float64)


def _kmeans_pp_palette(
    fg_pixels: np.ndarray,
    k: int,
    color_space: str = "oklab",
    seed: int = 42,
    iters: int = 12,
) -> np.ndarray:
    """
    Deterministic farthest-point K-Means++ on foreground-only pixels in OKLab or sRGB.
    """
    n = len(fg_pixels)
    if n == 0:
        return np.zeros((1, 3), dtype=np.float64)
    rng = np.random.default_rng(seed)
    if n > 24000:
        idx = rng.choice(n, size=24000, replace=False)
        rgb_pts = fg_pixels[idx].astype(np.float64)
    else:
        rgb_pts = fg_pixels.astype(np.float64)

    pts = _srgb_to_oklab(rgb_pts) if color_space == "oklab" else rgb_pts
    tol_sq = 1e-6 if color_space == "oklab" else 0.25

    k = max(1, min(k, len(pts)))
    centers = np.empty((k, 3), dtype=np.float64)
    centers[0] = np.median(pts, axis=0)
    min_d2 = np.sum((pts - centers[0]) ** 2, axis=1)
    for c in range(1, k):
        next_idx = int(np.argmax(min_d2))
        centers[c] = pts[next_idx]
        d2 = np.sum((pts - centers[c]) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, d2)

    for _ in range(iters):
        dists = np.sum((pts[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        assign = np.argmin(dists, axis=1)
        changed = False
        for c in range(k):
            mask = assign == c
            if np.any(mask):
                new_c = np.mean(pts[mask], axis=0)
                if np.sum((new_c - centers[c]) ** 2) > tol_sq:
                    centers[c] = new_c
                    changed = True
        if not changed:
            break

    rgb_centers = _oklab_to_srgb(centers) if color_space == "oklab" else centers
    return np.clip(np.round(rgb_centers), 0, 255)


def _assign_palette(rgb: np.ndarray, palette: np.ndarray, color_space: str = "oklab") -> np.ndarray:
    """Assign each pixel in (H, W, 3) to nearest color index in palette (K, 3) using OKLab or RGB."""
    h, w, _ = rgb.shape
    flat_rgb = rgb.reshape(-1, 3).astype(np.float64)
    pal_f = _srgb_to_oklab(palette) if color_space == "oklab" else palette.astype(np.float64)
    labels = np.empty(flat_rgb.shape[0], dtype=np.int32)
    chunk = 65536
    for i in range(0, flat_rgb.shape[0], chunk):
        sub_rgb = flat_rgb[i : i + chunk]
        sub = _srgb_to_oklab(sub_rgb) if color_space == "oklab" else sub_rgb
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


def _denoise_contrast_protected(
    rgba: np.ndarray,
    passes: int = 2,
    keep_contrast: float = 90.0,
) -> tuple[np.ndarray, int]:
    """
    Multi-pass 4-neighbor isolated pixel denoise with luminance contrast lock.
    Swallows low-contrast same-hue stray noise pixels while preserving high-contrast
    1px metallic rivets, eyes, and star-tip highlights (|lum - neighbor_lum| >= keep_contrast).
    """
    out = rgba.copy()
    h, w, _ = out.shape
    total_replaced = 0

    for _ in range(max(0, passes)):
        prev = out.copy()
        lum = 0.299 * prev[:, :, 0] + 0.587 * prev[:, :, 1] + 0.114 * prev[:, :, 2]
        changed_this_pass = 0
        for y in range(h):
            for x in range(w):
                if prev[y, x, 3] < 128:
                    continue
                cur_rgb = tuple(int(v) for v in prev[y, x, :3])
                nbrs = []
                nbr_lums = []
                for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                    if 0 <= ny < h and 0 <= nx < w and prev[ny, nx, 3] >= 128:
                        nbrs.append(tuple(int(v) for v in prev[ny, nx, :3]))
                        nbr_lums.append(float(lum[ny, nx]))
                if len(nbrs) < 3:
                    continue
                # If any neighbor matches this pixel exactly, it is not isolated noise
                if cur_rgb in nbrs:
                    continue
                # Contrast lock: protect 1px highlights / rivets / dark eyes
                med_lum = float(np.median(nbr_lums))
                if abs(float(lum[y, x]) - med_lum) >= keep_contrast:
                    continue
                # Replace with majority neighbor color if >= 2 neighbors agree
                counts = collections.Counter(nbrs)
                top_color, top_count = counts.most_common(1)[0]
                if top_count >= 2:
                    out[y, x, :3] = top_color
                    changed_this_pass += 1
        total_replaced += changed_this_pass
        if changed_this_pass == 0:
            break

    return out, total_replaced


def _prune_tiny_specks(rgba: np.ndarray, min_pixels: int) -> tuple[np.ndarray, int]:
    """Remove detached 4-connected opaque islands smaller than min_pixels (preserving largest)."""
    if min_pixels <= 1:
        return rgba, 0
    out = rgba.copy()
    h, w, _ = out.shape
    visited = np.zeros((h, w), dtype=bool)
    components: list[list[tuple[int, int]]] = []

    for y in range(h):
        for x in range(w):
            if out[y, x, 3] >= 128 and not visited[y, x]:
                comp: list[tuple[int, int]] = []
                q = collections.deque([(y, x)])
                visited[y, x] = True
                while q:
                    cy, cx = q.popleft()
                    comp.append((cy, cx))
                    for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                        if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and out[ny, nx, 3] >= 128:
                            visited[ny, nx] = True
                            q.append((ny, nx))
                components.append(comp)

    if len(components) <= 1:
        return out, 0

    largest_len = max(len(c) for c in components)
    pruned = 0
    for comp in components:
        if len(comp) < min_pixels and len(comp) < largest_len:
            for cy, cx in comp:
                out[cy, cx] = [0, 0, 0, 0]
            pruned += len(comp)
    return out, pruned


def _apply_outline_and_margin(
    rgba: np.ndarray,
    outline_hex: str | None = None,
    safe_margin: int = 0,
) -> np.ndarray:
    """Optionally add transparent safe margin and a crisp 1px 4-connected dark outline."""
    out = rgba
    if safe_margin > 0:
        h, w, _ = out.shape
        padded = np.zeros((h + 2 * safe_margin, w + 2 * safe_margin, 4), dtype=np.uint8)
        padded[safe_margin : safe_margin + h, safe_margin : safe_margin + w] = out
        out = padded

    if outline_hex:
        col = _parse_hex_color(outline_hex)
        opaque = out[:, :, 3] >= 128
        dilated = opaque.copy()
        dilated[1:, :] |= opaque[:-1, :]
        dilated[:-1, :] |= opaque[1:, :]
        dilated[:, 1:] |= opaque[:, :-1]
        dilated[:, :-1] |= opaque[:, 1:]
        ring = dilated & (~opaque)
        out = out.copy()
        out[ring, :3] = col
        out[ring, 3] = 255

    return out


def fix_pixel_art(
    img: Image.Image,
    pixel_size: float | None = None,
    mode: str = "true-color",
    num_colors: int = 24,
    custom_palette_hex: str | None = None,
    color_space: str = "oklab",
    coverage: float = 0.45,
    denoise_passes: int = 0,
    keep_contrast: float = 90.0,
    prune_specks: int = 0,
    outline_color: str | None = None,
    safe_margin: int = 0,
    transparent_bg: bool = False,
    bg_tolerance: int = 18,
    upscale: int = 1,
) -> tuple[Image.Image, dict]:
    """
    Reconstruct native 1x1 pixel art with FFT phase-locked grid, perceptual OKLab
    palette snapping, optional contrast-protected denoise, and crisp outline/margin.
    """
    grid_info = detect_grid(img, pixel_size_override=pixel_size)
    rgba = np.array(img.convert("RGBA"), dtype=np.uint8)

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
        palette = _kmeans_pp_palette(fg_pixels, k=struct_k, color_space=color_space).astype(np.uint8)

    labels = _assign_palette(rgba[:, :, :3], palette, color_space=color_space)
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

            if float(np.sum(weights[opaque_mask])) < float(np.sum(weights)) * coverage:
                out[r, c] = [0, 0, 0, 0]
                continue

            cell_labels = labels[y0:y1, x0:x1][opaque_mask]
            cell_w = weights[opaque_mask]
            uniq, inv = np.unique(cell_labels, return_inverse=True)
            sums = np.bincount(inv, weights=cell_w)
            win_label = uniq[int(np.argmax(sums))]

            if mode == "palette":
                out[r, c, :3] = palette[win_label]
            else:
                win_mask = opaque_mask & (labels[y0:y1, x0:x1] == win_label)
                w_win = weights[win_mask][:, None]
                orig_rgb = cell_rgba[:, :, :3][win_mask].astype(np.float64)
                mean_rgb = np.sum(orig_rgb * w_win, axis=0) / max(float(np.sum(w_win)), 1e-8)
                out[r, c, :3] = np.clip(np.round(mean_rgb), 0, 255).astype(np.uint8)
            out[r, c, 3] = 255

    denoised_px = 0
    if denoise_passes > 0:
        out, denoised_px = _denoise_contrast_protected(
            out, passes=denoise_passes, keep_contrast=keep_contrast
        )
        if mode == "palette":
            # Re-snap in case needed (denoise copies neighbor RGBs, already in palette)
            pass

    pruned_px = 0
    if prune_specks > 1:
        out, pruned_px = _prune_tiny_specks(out, min_pixels=prune_specks)

    if outline_color or safe_margin > 0:
        out = _apply_outline_and_margin(out, outline_hex=outline_color, safe_margin=safe_margin)

    final_h, final_w, _ = out.shape
    result_img = Image.fromarray(out, mode="RGBA")
    if upscale > 1:
        result_img = result_img.resize((final_w * upscale, final_h * upscale), Image.Resampling.NEAREST)

    grid_info["output_size"] = list(result_img.size)
    grid_info["mode"] = mode
    grid_info["color_space"] = color_space
    grid_info["coverage"] = coverage
    grid_info["denoised_pixels"] = denoised_px
    grid_info["pruned_speck_pixels"] = pruned_px
    return result_img, grid_info


def self_test() -> None:
    """Synthetic verification: FFT grid, OKLab palette lock, contrast-protected denoise, outline."""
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

        # Verify OKLab foreground-only K-Means++ preserves rare gold accent
        fixed_pal, info_pal = fix_pixel_art(
            messy_img,
            mode="palette",
            num_colors=8,
            color_space="oklab",
            transparent_bg=True,
            outline_color="080710",
            safe_margin=2,
        )
        arr_pal = np.array(fixed_pal)
        has_gold = np.any(
            (arr_pal[:, :, 0] > 200)
            & (arr_pal[:, :, 1] > 180)
            & (arr_pal[:, :, 2] < 110)
            & (arr_pal[:, :, 3] == 255)
        )
        assert has_gold, "OKLab foreground-only K-Means++ lost rare gold accent!"
        assert arr_pal.shape[0] == info["native_rows"] + 4, "Safe margin not applied!"

        # Verify contrast-protected denoise: swallows low-contrast noise, keeps 1px bright rivet
        patch = np.full((7, 7, 4), [90, 60, 40, 255], dtype=np.uint8)
        patch[2, 2] = [105, 72, 48, 255]  # low-contrast isolated noise (delta lum ~13 < 90)
        patch[4, 4] = [255, 245, 210, 255]  # high-contrast 1px rivet (delta lum ~180 >= 90)
        cleaned, replaced = _denoise_contrast_protected(patch, passes=2, keep_contrast=90.0)
        assert replaced == 1, f"Expected 1 low-contrast pixel replaced, got {replaced}"
        assert tuple(cleaned[2, 2, :3]) == (90, 60, 40), "Low-contrast noise was not removed!"
        assert tuple(cleaned[4, 4, :3]) == (255, 245, 210), "High-contrast 1px rivet was erased!"

        fixed_pal.save(os.path.join(tmp, "out.png"))

    print("SELF-TEST PASSED", json.dumps(info_pal))


def _add_common_fix_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--pixel-size", type=float, default=None)
    p.add_argument("--mode", choices=["true-color", "palette"], default="true-color")
    p.add_argument("--colors", type=int, default=24)
    p.add_argument("--palette", default=None, help="Comma-separated 6-digit hex colors")
    p.add_argument("--color-space", choices=["oklab", "rgb"], default="oklab")
    p.add_argument("--coverage", type=float, default=0.45, help="Opaque weight threshold per cell (default 0.45)")
    p.add_argument("--denoise-passes", type=int, default=0, help="4-neighbor contrast-protected denoise passes (e.g. 2)")
    p.add_argument("--keep-contrast", type=float, default=90.0, help="Luminance delta lock protecting 1px highlights")
    p.add_argument("--prune-specks", type=int, default=0, help="Remove detached foreground islands smaller than N px")
    p.add_argument("--outline-color", default=None, help="Optional 6-digit hex 1px dark outline (e.g. 080710)")
    p.add_argument("--safe-margin", type=int, default=0, help="Optional transparent safe margin in native px (e.g. 2)")
    p.add_argument("--transparent-bg", action="store_true")
    p.add_argument("--bg-tolerance", type=int, default=18)
    p.add_argument("--upscale", type=int, default=1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="AI Pixel Art Fixer v3 (FFT Phase-Locked Grid, OKLab Palette & Highlight-Protected Denoise)"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_det = sub.add_parser("detect", help="Detect fractional pseudo-pixel step and phase offset")
    p_det.add_argument("--input", required=True)

    p_fix = sub.add_parser("fix", help="Fix a single AI pixel art image")
    p_fix.add_argument("--input", required=True)
    p_fix.add_argument("--output", required=True)
    _add_common_fix_args(p_fix)

    p_bat = sub.add_parser("batch", help="Batch fix all PNG/JPG images in a directory")
    p_bat.add_argument("--input-dir", required=True)
    p_bat.add_argument("--output-dir", required=True)
    _add_common_fix_args(p_bat)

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
            color_space=args.color_space,
            coverage=args.coverage,
            denoise_passes=args.denoise_passes,
            keep_contrast=args.keep_contrast,
            prune_specks=args.prune_specks,
            outline_color=args.outline_color,
            safe_margin=args.safe_margin,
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
                color_space=args.color_space,
                coverage=args.coverage,
                denoise_passes=args.denoise_passes,
                keep_contrast=args.keep_contrast,
                prune_specks=args.prune_specks,
                outline_color=args.outline_color,
                safe_margin=args.safe_margin,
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
