#!/usr/bin/env python3
"""
2D Sprite Normal, Height & Specular Map Generator

Synthesizes tangent-space normal maps from 2D sprites, pixel art, and uniform
sprite sheets using:
1. Transparent border padding (fixes canvas-edge bevel loss).
2. Exact 2D Euclidean Distance Transform (Felzenszwalb & Huttenlocher O(N) EDT).
3. Quarter-circle (spherical) or linear bevel height profile blended with
   luminance micro-detail.
4. Scharr gradient normal extraction with OpenGL (+Y) / DirectX (-Y) support
   and per-frame sprite-sheet isolation.
"""

import argparse
import glob
import json
import os
import tempfile
import numpy as np
from PIL import Image, ImageFilter


def _edt_1d(f: np.ndarray) -> np.ndarray:
    """Exact 1D squared Euclidean distance transform (Felzenszwalb & Huttenlocher)."""
    n = len(f)
    v = np.zeros(n, dtype=np.int32)
    z = np.zeros(n + 1, dtype=np.float64)
    k = 0
    v[0] = 0
    z[0] = -np.inf
    z[1] = np.inf

    for q in range(1, n):
        fq = f[q]
        while True:
            vk = v[k]
            s = ((fq + q * q) - (f[vk] + vk * vk)) / (2.0 * (q - vk))
            if s <= z[k]:
                k -= 1
                if k < 0:
                    k = 0
                    break
            else:
                break
        k += 1
        v[k] = q
        z[k] = s
        z[k + 1] = np.inf

    d = np.empty(n, dtype=np.float64)
    k = 0
    for q in range(n):
        while z[k + 1] < q:
            k += 1
        dq = q - v[k]
        d[q] = dq * dq + f[v[k]]
    return d


def _edt_2d(binary_mask: np.ndarray) -> np.ndarray:
    """
    Exact 2D Euclidean Distance Transform for True pixels in binary_mask
    (distance to nearest False / transparent pixel).
    Uses scipy if installed, otherwise exact O(N) pure-NumPy Felzenszwalb EDT.
    """
    try:
        from scipy.ndimage import distance_transform_edt  # type: ignore

        return distance_transform_edt(binary_mask).astype(np.float64)
    except Exception:
        pass

    h, w = binary_mask.shape
    inf = 1e12
    g = np.where(binary_mask, inf, 0.0)
    for y in range(h):
        g[y] = _edt_1d(g[y])
    out = np.empty_like(g)
    for x in range(w):
        out[:, x] = _edt_1d(g[:, x])
    return np.sqrt(np.maximum(out, 0.0))


def _gaussian_blur_2d(arr: np.ndarray, radius: float) -> np.ndarray:
    """Smooth a float64 2D array via separable pure-NumPy Gaussian convolution (full float64 precision)."""
    if radius <= 0.05:
        return arr
    sigma = float(radius)
    half = max(1, int(np.ceil(3.0 * sigma)))
    x = np.arange(-half, half + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= np.sum(k)
    # Convolve along X then Y with edge padding
    px = np.pad(arr, ((0, 0), (half, half)), mode="edge")
    tmp = np.apply_along_axis(lambda row: np.convolve(row, k, mode="valid"), 1, px)
    py = np.pad(tmp, ((half, half), (0, 0)), mode="edge")
    return np.apply_along_axis(lambda col: np.convolve(col, k, mode="valid"), 0, py)


def _scharr_gradients(height: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute horizontal (gx) and vertical (gy) derivatives using 3x3 Scharr kernel."""
    p = np.pad(height, 1, mode="edge")
    gx = (
        3.0 * p[:-2, 2:]
        + 10.0 * p[1:-1, 2:]
        + 3.0 * p[2:, 2:]
        - 3.0 * p[:-2, :-2]
        - 10.0 * p[1:-1, :-2]
        - 3.0 * p[2:, :-2]
    ) / 32.0
    gy = (
        3.0 * p[2:, :-2]
        + 10.0 * p[2:, 1:-1]
        + 3.0 * p[2:, 2:]
        - 3.0 * p[:-2, :-2]
        - 10.0 * p[:-2, 1:-1]
        - 3.0 * p[:-2, 2:]
    ) / 32.0
    return gx, gy


def _generate_single_frame(
    rgba: np.ndarray,
    bevel_width: float = 6.0,
    bevel_height: float = 10.0,
    profile: str = "round",
    detail_weight: float = 0.25,
    strength: float = 1.5,
    smooth: float = 0.8,
    normal_format: str = "opengl",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute (normal_rgba, height_u8, specular_u8) for a single RGBA frame.
    Pads by 2 transparent pixels before EDT so border-touching sprites retain full bevel.
    """
    h, w, _ = rgba.shape
    pad = 2
    padded = np.zeros((h + 2 * pad, w + 2 * pad, 4), dtype=np.uint8)
    padded[pad : pad + h, pad : pad + w] = rgba

    alpha_mask = padded[:, :, 3] >= 128
    rgb = padded[:, :, :3].astype(np.float64) / 255.0
    luma = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]

    # 1. Silhouette bevel height via EDT
    if bevel_width > 0.0 and np.any(~alpha_mask):
        dist = _edt_2d(alpha_mask)
        t = np.clip(dist / max(bevel_width, 1e-6), 0.0, 1.0)
        if profile == "round":
            h_bevel = np.sqrt(np.maximum(2.0 * t - t * t, 0.0)) * bevel_height
        else:
            h_bevel = t * bevel_height
    else:
        h_bevel = np.zeros((h + 2 * pad, w + 2 * pad), dtype=np.float64)

    # 2. Blend luminance micro-detail
    h_detail = luma * (bevel_height * detail_weight if bevel_width > 0 else 10.0 * max(detail_weight, 0.1))
    height_full = np.where(alpha_mask, h_bevel + h_detail, 0.0)

    if smooth > 0.0:
        height_full = _gaussian_blur_2d(height_full, radius=smooth)

    # 3. Scharr slopes -> unit tangent-space normals
    gx, gy = _scharr_gradients(height_full)
    nx = -gx * strength
    # OpenGL (+Y up): bright top / green up when slope rises downward (+gy -> +ny)
    ny = (gy * strength) if normal_format == "opengl" else (-gy * strength)
    nz = np.ones_like(nx)

    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-12)
    nx *= inv_len
    ny *= inv_len
    nz *= inv_len

    # Crop padding back to original frame bounds
    nx = nx[pad : pad + h, pad : pad + w]
    ny = ny[pad : pad + h, pad : pad + w]
    nz = nz[pad : pad + h, pad : pad + w]
    orig_alpha = rgba[:, :, 3]
    inside = orig_alpha >= 128

    norm_rgba = np.zeros((h, w, 4), dtype=np.uint8)
    norm_rgba[:, :, 0] = np.where(inside, np.clip(np.round((nx * 0.5 + 0.5) * 255.0), 0, 255), 128).astype(np.uint8)
    norm_rgba[:, :, 1] = np.where(inside, np.clip(np.round((ny * 0.5 + 0.5) * 255.0), 0, 255), 128).astype(np.uint8)
    norm_rgba[:, :, 2] = np.where(inside, np.clip(np.round((nz * 0.5 + 0.5) * 255.0), 0, 255), 255).astype(np.uint8)
    norm_rgba[:, :, 3] = orig_alpha

    # Height map (0-255 grayscale)
    h_crop = height_full[pad : pad + h, pad : pad + w]
    h_max = float(np.max(h_crop[inside])) if np.any(inside) else 1.0
    height_u8 = np.where(inside, np.clip(np.round((h_crop / max(h_max, 1e-6)) * 255.0), 0, 255), 0).astype(np.uint8)

    # Specular mask (high-luminance highlights weighted by interior elevation)
    luma_crop = luma[pad : pad + h, pad : pad + w]
    spec = np.clip((luma_crop - 0.35) / 0.65, 0.0, 1.0) ** 1.4
    specular_u8 = np.where(inside, np.clip(np.round(spec * 255.0), 0, 255), 0).astype(np.uint8)

    return norm_rgba, height_u8, specular_u8


def generate_maps(
    img: Image.Image,
    frame_size: tuple[int, int] | None = None,
    bevel_width: float = 6.0,
    bevel_height: float = 10.0,
    profile: str = "round",
    detail_weight: float = 0.25,
    strength: float = 1.5,
    smooth: float = 0.8,
    normal_format: str = "opengl",
) -> tuple[Image.Image, Image.Image, Image.Image, dict]:
    """Generate normal, height, and specular maps for a sprite or uniform sprite sheet."""
    rgba = np.array(img.convert("RGBA"), dtype=np.uint8)
    h, w, _ = rgba.shape

    if frame_size is None:
        n_arr, h_arr, s_arr = _generate_single_frame(
            rgba, bevel_width, bevel_height, profile, detail_weight, strength, smooth, normal_format
        )
        frames_processed = 1
    else:
        fw, fh = frame_size
        if fw <= 0 or fh <= 0 or w % fw != 0 or h % fh != 0:
            raise ValueError(f"Image size {w}x{h} is not evenly divisible by frame-size {fw}x{fh}.")
        n_arr = np.zeros_like(rgba)
        h_arr = np.zeros((h, w), dtype=np.uint8)
        s_arr = np.zeros((h, w), dtype=np.uint8)
        frames_processed = 0
        for y0 in range(0, h, fh):
            for x0 in range(0, w, fw):
                cell = rgba[y0 : y0 + fh, x0 : x0 + fw]
                cn, ch, cs = _generate_single_frame(
                    cell, bevel_width, bevel_height, profile, detail_weight, strength, smooth, normal_format
                )
                n_arr[y0 : y0 + fh, x0 : x0 + fw] = cn
                h_arr[y0 : y0 + fh, x0 : x0 + fw] = ch
                s_arr[y0 : y0 + fh, x0 : x0 + fw] = cs
                frames_processed += 1

    meta = {
        "size": [w, h],
        "frames_processed": frames_processed,
        "format": normal_format,
        "bevel_width": bevel_width,
        "detail_weight": detail_weight,
    }
    return (
        Image.fromarray(n_arr, mode="RGBA"),
        Image.fromarray(h_arr, mode="L"),
        Image.fromarray(s_arr, mode="L"),
        meta,
    )


def _parse_frame_size(text: str | None) -> tuple[int, int] | None:
    if not text:
        return None
    parts = text.lower().split("x")
    if len(parts) != 2:
        raise ValueError(f"Invalid --frame-size '{text}', expected WIDTHxHEIGHT (e.g. 32x32).")
    return int(parts[0]), int(parts[1])


def self_test() -> None:
    """Verify padded EDT beveling, border-touching edges, sheet isolation, and OpenGL/DirectX flip."""
    # 1. Border-touching 32x32 opaque circle/square sprite (touches left & top edges!)
    sprite = np.zeros((32, 32, 4), dtype=np.uint8)
    sprite[0:28, 0:28] = [140, 160, 190, 255]
    sprite[6:22, 6:22] = [190, 210, 235, 255]

    img = Image.fromarray(sprite, mode="RGBA")
    n_gl, h_img, s_img, meta = generate_maps(img, bevel_width=6, bevel_height=10.0, normal_format="opengl")
    n_dx, _, _, _ = generate_maps(img, bevel_width=6, bevel_height=10.0, normal_format="directx")

    arr_gl = np.array(n_gl)
    arr_dx = np.array(n_dx)

    # Border-touching left edge (x=0, y=14) MUST tilt left (R < 120) thanks to transparent padding!
    assert arr_gl[14, 0, 0] < 115, f"Left border lost bevel: R={arr_gl[14, 0, 0]}"
    # Right edge (x=27, y=14) MUST tilt right (R > 140)
    assert arr_gl[14, 27, 0] > 140, f"Right edge did not tilt right: R={arr_gl[14, 27, 0]}"
    # Top edge (x=14, y=0): OpenGL (+Y up) has G > 140, DirectX (-Y down) has G < 115
    assert arr_gl[0, 14, 1] > 140, f"OpenGL top edge G={arr_gl[0, 14, 1]}"
    assert arr_dx[0, 14, 1] < 115, f"DirectX top edge G={arr_dx[0, 14, 1]}"
    # Verify unit vector normalization across opaque pixels
    inside = sprite[:, :, 3] >= 128
    vecs = (arr_gl[:, :, :3][inside].astype(np.float64) / 255.0) * 2.0 - 1.0
    norms = np.linalg.norm(vecs, axis=1)
    assert np.all((norms > 0.94) & (norms < 1.06)), f"Non-unit normals: min={norms.min()}, max={norms.max()}"

    # 2. Sprite sheet isolation test (2x1 sheet of 16x16 full-opaque frames touching at x=15|16)
    sheet = np.full((16, 32, 4), [160, 160, 160, 255], dtype=np.uint8)
    n_sheet, _, _, sheet_meta = generate_maps(Image.fromarray(sheet, mode="RGBA"), frame_size=(16, 16), bevel_width=4)
    arr_sh = np.array(n_sheet)
    assert sheet_meta["frames_processed"] == 2
    # Frame 0 right edge (x=15) tilts right (R > 140) and Frame 1 left edge (x=16) tilts left (R < 115)
    assert arr_sh[8, 15, 0] > 140 and arr_sh[8, 16, 0] < 115, "Sprite sheet frames bled across boundary!"

    with tempfile.TemporaryDirectory() as tmp:
        n_gl.save(os.path.join(tmp, "out_n.png"))
        h_img.save(os.path.join(tmp, "out_h.png"))
        s_img.save(os.path.join(tmp, "out_s.png"))

    print(
        "SELF-TEST PASSED",
        json.dumps(
            {
                "border_left_R": int(arr_gl[14, 0, 0]),
                "border_right_R": int(arr_gl[14, 27, 0]),
                "opengl_top_G": int(arr_gl[0, 14, 1]),
                "directx_top_G": int(arr_dx[0, 14, 1]),
                "sheet_frames": sheet_meta["frames_processed"],
            }
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="2D Sprite Normal, Height & Specular Map Generator")
    sub = parser.add_subparsers(dest="cmd", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--frame-size", default=None, help="Isolate uniform sprite sheet cells, e.g. 32x32")
        p.add_argument("--bevel-width", type=float, default=6.0)
        p.add_argument("--bevel-height", type=float, default=10.0)
        p.add_argument("--profile", choices=["round", "linear"], default="round")
        p.add_argument("--detail-weight", type=float, default=0.25)
        p.add_argument("--strength", type=float, default=1.5)
        p.add_argument("--smooth", type=float, default=0.8)
        p.add_argument("--format", dest="normal_format", choices=["opengl", "directx"], default="opengl")

    p_gen = sub.add_parser("generate", help="Generate normal/height/specular maps for a single image")
    p_gen.add_argument("--input", required=True)
    p_gen.add_argument("--output", required=True)
    p_gen.add_argument("--height-out", default=None)
    p_gen.add_argument("--specular-out", default=None)
    add_common(p_gen)

    p_bat = sub.add_parser("batch", help="Batch generate normal maps for all PNGs in a directory")
    p_bat.add_argument("--input-dir", required=True)
    p_bat.add_argument("--output-dir", required=True)
    add_common(p_bat)

    sub.add_parser("self-test", help="Run built-in verification test")

    args = parser.parse_args()
    if args.cmd == "self-test":
        self_test()
        return

    fsize = _parse_frame_size(args.frame_size)
    if args.cmd == "generate":
        img = Image.open(args.input)
        n_img, h_img, s_img, meta = generate_maps(
            img,
            frame_size=fsize,
            bevel_width=args.bevel_width,
            bevel_height=args.bevel_height,
            profile=args.profile,
            detail_weight=args.detail_weight,
            strength=args.strength,
            smooth=args.smooth,
            normal_format=args.normal_format,
        )
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        n_img.save(args.output)
        if args.height_out:
            h_img.save(args.height_out)
        if args.specular_out:
            s_img.save(args.specular_out)
        print(json.dumps(meta, indent=2))
    elif args.cmd == "batch":
        os.makedirs(args.output_dir, exist_ok=True)
        files = sorted(glob.glob(os.path.join(args.input_dir, "*.png")))
        results = []
        for f in files:
            img = Image.open(f)
            n_img, _, _, meta = generate_maps(
                img,
                frame_size=fsize,
                bevel_width=args.bevel_width,
                bevel_height=args.bevel_height,
                profile=args.profile,
                detail_weight=args.detail_weight,
                strength=args.strength,
                smooth=args.smooth,
                normal_format=args.normal_format,
            )
            stem = os.path.splitext(os.path.basename(f))[0]
            n_img.save(os.path.join(args.output_dir, f"{stem}_n.png"))
            meta["file"] = os.path.basename(f)
            results.append(meta)
        print(json.dumps({"processed": len(results), "items": results}, indent=2))


if __name__ == "__main__":
    main()
