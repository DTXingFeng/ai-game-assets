#!/usr/bin/env python3
"""
3D Color Grading LUT Generation & Cross-Asset Style Palette Unification Pipeline
Supports Godot 4 (256x16 strip), Unreal Engine (256x16 strip), Unity URP/HDRP (1024x32 strip & .cube),
and Adobe Cube LUT Specification v1.0 (.cube).

Dependencies: numpy, scipy, Pillow (PIL)
"""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from PIL import Image


# =============================================================================
# Color Space Conversions (IEC 61966-2-1 sRGB <-> Linear <-> XYZ <-> CIE Lab)
# =============================================================================

# sRGB (D65) to CIE XYZ matrix
_M_RGB_TO_XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=np.float64,
)

# CIE XYZ (D65) to sRGB matrix
_M_XYZ_TO_RGB = np.array(
    [
        [3.2404542, -1.5371385, -0.4985314],
        [-0.9692660, 1.8760108, 0.0415560],
        [0.0556434, -0.2040259, 1.0572252],
    ],
    dtype=np.float64,
)

# CIE D65 reference white point
_D65_WHITE = np.array([0.95047, 1.00000, 1.08883], dtype=np.float64)


def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    """Convert sRGB [0, 1] to linear RGB [0, 1] per IEC 61966-2-1."""
    rgb = np.clip(rgb, 0.0, 1.0).astype(np.float64)
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    """Convert linear RGB [0, 1] to sRGB [0, 1] per IEC 61966-2-1."""
    lin = np.clip(lin, 0.0, 1.0).astype(np.float64)
    return np.where(
        lin <= 0.0031308,
        12.92 * lin,
        1.055 * np.power(np.maximum(lin, 1e-12), 1.0 / 2.4) - 0.055,
    )


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert sRGB [0, 1] (..., 3) to CIE L*a*b* (D65)."""
    lin = srgb_to_linear(rgb)
    xyz = np.tensordot(lin, _M_RGB_TO_XYZ.T, axes=([-1], [0]))
    xyz_n = xyz / _D65_WHITE

    eps = 216.0 / 24389.0  # (6/29)^3
    kappa = 24389.0 / 27.0  # (29/3)^3

    f = np.where(xyz_n > eps, np.cbrt(np.maximum(xyz_n, 0.0)), (kappa * xyz_n + 16.0) / 116.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def lab_to_srgb(lab: np.ndarray) -> np.ndarray:
    """Convert CIE L*a*b* (D65) (..., 3) to sRGB [0, 1]."""
    L = lab[..., 0]
    a = lab[..., 1]
    b = lab[..., 2]

    fy = (L + 16.0) / 116.0
    fx = a / 500.0 + fy
    fz = fy - b / 200.0

    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0

    fx3 = fx ** 3
    fz3 = fz ** 3

    xr = np.where(fx3 > eps, fx3, (116.0 * fx - 16.0) / kappa)
    yr = np.where(L > kappa * eps, ((L + 16.0) / 116.0) ** 3, L / kappa)
    zr = np.where(fz3 > eps, fz3, (116.0 * fz - 16.0) / kappa)

    xyz = np.stack([xr, yr, zr], axis=-1) * _D65_WHITE
    lin = np.tensordot(xyz, _M_XYZ_TO_RGB.T, axes=([-1], [0]))
    return linear_to_srgb(lin)


# =============================================================================
# 3D LUT Creation, I/O (.png Horizontal Strip & Adobe .cube), and Interpolation
# =============================================================================


def make_identity_lut(size: int = 16) -> np.ndarray:
    """
    Create an exact neutral identity 3D LUT of shape (size, size, size, 3)
    indexed as lut[b, g, r, channel] with float64 values in [0.0, 1.0].
    """
    if size < 2 or size > 256:
        raise ValueError(f"LUT size must be in [2, 256], got {size}")
    grid = np.linspace(0.0, 1.0, size, dtype=np.float64)
    b, g, r = np.meshgrid(grid, grid, grid, indexing="ij")
    return np.stack([r, g, b], axis=-1)


def lut_to_strip_image(lut: np.ndarray) -> Image.Image:
    """
    Pack a (N, N, N, 3) LUT indexed as [b, g, r, c] into an (N*N, N) horizontal strip PNG.
    Layout matches Godot 4 WorldEnvironment, Unreal Engine Post-Process (256x16),
    and Unity URP/HDRP (1024x32):
      - X = b * N + r  (Blue tiles left-to-right, Red increases left-to-right per tile)
      - Y = g          (Green increases top-to-bottom)
    """
    n = lut.shape[0]
    if lut.shape != (n, n, n, 3):
        raise ValueError(f"Expected LUT shape (N, N, N, 3), got {lut.shape}")
    # Transpose [b, g, r, c] -> [g, b, r, c] -> reshape to (N, N*N, 3)
    strip = np.transpose(lut, (1, 0, 2, 3)).reshape(n, n * n, 3)
    strip_u8 = np.rint(np.clip(strip, 0.0, 1.0) * 255.0).astype(np.uint8)
    return Image.fromarray(strip_u8, mode="RGB")


def strip_image_to_lut(img: Image.Image) -> np.ndarray:
    """
    Unpack an (N*N, N) horizontal strip PNG into a (N, N, N, 3) float64 LUT [b, g, r, c].
    """
    rgb_img = img.convert("RGB")
    w, h = rgb_img.size
    if w != h * h:
        raise ValueError(
            f"Invalid horizontal strip LUT dimensions {w}x{h}; expected width == height^2 (e.g., 256x16 or 1024x32)."
        )
    n = h
    arr = np.asarray(rgb_img, dtype=np.float64) / 255.0  # (N, N*N, 3)
    lut = arr.reshape(n, n, n, 3)  # [g, b, r, c]
    return np.transpose(lut, (1, 0, 2, 3)).copy()  # [b, g, r, c]


def save_cube_lut(
    lut: np.ndarray,
    path: Path,
    title: str = "Game Color Grading LUT",
    domain_min: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    domain_max: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> None:
    """
    Write a 3D LUT in Adobe Cube LUT Specification Version 1.0 format (.cube).
    Table ordering: Red changes fastest, then Green, then Blue slowest.
    Uses LF ('\\n') line endings strictly per spec.
    """
    n = lut.shape[0]
    if lut.shape != (n, n, n, 3):
        raise ValueError(f"Expected LUT shape (N, N, N, 3), got {lut.shape}")

    clean_title = title.replace('"', "'").replace("\n", " ").replace("\r", " ")
    flat = np.clip(lut, 0.0, 1.0).reshape(-1, 3)

    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f'TITLE "{clean_title}"',
        f"LUT_3D_SIZE {n}",
        f"DOMAIN_MIN {domain_min[0]:.6f} {domain_min[1]:.6f} {domain_min[2]:.6f}",
        f"DOMAIN_MAX {domain_max[0]:.6f} {domain_max[1]:.6f} {domain_max[2]:.6f}",
    ]
    lines.extend(f"{row[0]:.6f} {row[1]:.6f} {row[2]:.6f}" for row in flat)
    with open(path, "w", encoding="ascii", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def load_cube_lut(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Parse an Adobe .cube 3D LUT file.
    Returns (lut [N, N, N, 3], domain_min [3], domain_max [3]).
    """
    size: Optional[int] = None
    domain_min = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    domain_max = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    data_rows = []

    with open(path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            tokens = line.split()
            key = tokens[0].upper()
            if key == "TITLE":
                continue
            elif key == "LUT_3D_SIZE":
                size = int(tokens[1])
            elif key == "LUT_1D_SIZE":
                raise ValueError("1D .cube LUTs are not supported; expected LUT_3D_SIZE.")
            elif key == "DOMAIN_MIN":
                domain_min = np.array([float(tokens[1]), float(tokens[2]), float(tokens[3])], dtype=np.float64)
            elif key == "DOMAIN_MAX":
                domain_max = np.array([float(tokens[1]), float(tokens[2]), float(tokens[3])], dtype=np.float64)
            else:
                if len(tokens) >= 3:
                    data_rows.append((float(tokens[0]), float(tokens[1]), float(tokens[2])))

    if size is None:
        raise ValueError(f"Missing LUT_3D_SIZE in {path}")
    expected = size ** 3
    if len(data_rows) != expected:
        raise ValueError(f"Expected {expected} data rows for LUT_3D_SIZE {size}, found {len(data_rows)}")

    lut = np.asarray(data_rows, dtype=np.float64).reshape(size, size, size, 3)
    return lut, domain_min, domain_max


def load_lut(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load either a .cube 3D LUT or a horizontal strip PNG LUT."""
    ext = path.suffix.lower()
    if ext == ".cube":
        return load_cube_lut(path)
    img = Image.open(path)
    lut = strip_image_to_lut(img)
    return lut, np.zeros(3, dtype=np.float64), np.ones(3, dtype=np.float64)


def apply_lut_trilinear(
    rgb: np.ndarray,
    lut: np.ndarray,
    domain_min: Optional[np.ndarray] = None,
    domain_max: Optional[np.ndarray] = None,
    strength: float = 1.0,
) -> np.ndarray:
    """
    Apply a (N, N, N, 3) 3D LUT indexed [b, g, r, c] to an sRGB float image [..., 3]
    using exact 8-corner trilinear interpolation.
    """
    n = lut.shape[0]
    rgb_f = np.asarray(rgb, dtype=np.float64)
    if domain_min is None:
        domain_min = np.zeros(3, dtype=np.float64)
    if domain_max is None:
        domain_max = np.ones(3, dtype=np.float64)

    denom = np.maximum(domain_max - domain_min, 1e-12)
    norm = np.clip((rgb_f - domain_min) / denom, 0.0, 1.0)
    coords = norm * (n - 1)

    u = coords[..., 0]
    v = coords[..., 1]
    w = coords[..., 2]

    r0 = np.floor(u).astype(np.int32)
    g0 = np.floor(v).astype(np.int32)
    b0 = np.floor(w).astype(np.int32)

    r1 = np.minimum(r0 + 1, n - 1)
    g1 = np.minimum(g0 + 1, n - 1)
    b1 = np.minimum(b0 + 1, n - 1)

    dr = (u - r0)[..., None]
    dg = (v - g0)[..., None]
    db = (w - b0)[..., None]

    # 8 surrounding cube corners
    c000 = lut[b0, g0, r0]
    c100 = lut[b0, g0, r1]
    c010 = lut[b0, g1, r0]
    c110 = lut[b0, g1, r1]
    c001 = lut[b1, g0, r0]
    c101 = lut[b1, g0, r1]
    c011 = lut[b1, g1, r0]
    c111 = lut[b1, g1, r1]

    # Interpolate along R
    c00 = c000 * (1.0 - dr) + c100 * dr
    c10 = c010 * (1.0 - dr) + c110 * dr
    c01 = c001 * (1.0 - dr) + c101 * dr
    c11 = c011 * (1.0 - dr) + c111 * dr

    # Interpolate along G
    c0 = c00 * (1.0 - dg) + c10 * dg
    c1 = c01 * (1.0 - dg) + c11 * dg

    # Interpolate along B
    graded = c0 * (1.0 - db) + c1 * db
    graded = np.clip(graded, 0.0, 1.0)

    if strength < 1.0:
        s = float(np.clip(strength, 0.0, 1.0))
        graded = rgb_f * (1.0 - s) + graded * s
    return np.clip(graded, 0.0, 1.0)


# =============================================================================
# Grading Operators: Reinhard Lab Color Transfer, Lift/Gamma/Gain, ACES Filmic
# =============================================================================


def _compute_image_lab_stats(img: Image.Image) -> Tuple[np.ndarray, np.ndarray]:
    """Compute perceptual CIE Lab (mean, std) over opaque pixels (alpha >= 128)."""
    rgba = img.convert("RGBA")
    arr = np.asarray(rgba, dtype=np.float64) / 255.0
    mask = arr[..., 3] >= 0.5
    if not np.any(mask):
        pixels = arr[..., :3].reshape(-1, 3)
    else:
        pixels = arr[..., :3][mask]
    lab = srgb_to_lab(pixels)
    mean = np.mean(lab, axis=0)
    std = np.maximum(np.std(lab, axis=0), 1e-4)
    return mean, std


def apply_lift_gamma_gain(
    rgb_srgb: np.ndarray,
    lift: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    gamma: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    gain: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> np.ndarray:
    """
    Apply 3-way Lift / Gamma / Gain in linear RGB space.
    - lift: shadow offset (0 = neutral), fades out at peak white via lift * (1 - c)
    - gamma: midtone power (>1 brightens midtones, <1 darkens midtones; 1 = neutral)
    - gain: highlight multiplier (1 = neutral)
    """
    lift_a = np.asarray(lift, dtype=np.float64)
    gamma_a = np.maximum(np.asarray(gamma, dtype=np.float64), 1e-4)
    gain_a = np.asarray(gain, dtype=np.float64)

    if np.allclose(lift_a, 0.0) and np.allclose(gamma_a, 1.0) and np.allclose(gain_a, 1.0):
        return rgb_srgb

    lin = srgb_to_linear(rgb_srgb)
    lin = np.clip(lin * gain_a + lift_a * (1.0 - lin), 0.0, 1.0)
    lin = np.power(np.maximum(lin, 0.0), 1.0 / gamma_a)
    return linear_to_srgb(lin)


def apply_aces_narkowicz(rgb_srgb: np.ndarray, exposure: float = 1.0) -> np.ndarray:
    """
    Apply Krzysztof Narkowicz (2016) ACES Filmic Tone Mapping Curve in linear RGB:
      f(x) = saturate((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14))
    """
    lin = srgb_to_linear(rgb_srgb) * float(exposure)
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    mapped = (lin * (a * lin + b)) / (lin * (c * lin + d) + e)
    return linear_to_srgb(np.clip(mapped, 0.0, 1.0))


def build_style_lut(
    reference_img: Image.Image,
    source_img: Optional[Image.Image] = None,
    size: int = 16,
    strength: float = 1.0,
    luma_strength: float = 0.35,
    lift: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    gamma: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    gain: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    aces: bool = False,
    aces_exposure: float = 1.0,
) -> Tuple[np.ndarray, dict]:
    """
    Bake a cohesive 3D LUT matching the perceptual CIE Lab palette of `reference_img`
    (Reinhard et al. 2001 statistical color transfer), plus optional 3-way lift/gamma/gain,
    optional ACES Narkowicz filmic curve, and identity strength blending.
    """
    identity = make_identity_lut(size)
    ref_mean, ref_std = _compute_image_lab_stats(reference_img)

    if source_img is not None:
        src_mean, src_std = _compute_image_lab_stats(source_img)
        source_mode = "image"
    else:
        # Calibrated natural-image neutral Lab prior (avoids over-damping chroma from uniform RGB cube corners)
        src_mean = np.array([50.0, 0.0, 0.0], dtype=np.float64)
        src_std = np.array([22.0, 16.0, 16.0], dtype=np.float64)
        source_mode = "neutral_prior"

    # Compute Reinhard transfer on the 3D LUT lattice in CIE Lab
    lut_lab = srgb_to_lab(identity)
    std_ratio = np.clip(ref_std / np.maximum(src_std, 1e-4), 0.35, 2.2)

    transferred_lab = np.empty_like(lut_lab)
    # Luminance: blend transferred L* with original L* to preserve scene dynamic range & readability
    l_transfer = (lut_lab[..., 0] - src_mean[0]) * std_ratio[0] + ref_mean[0]
    lw = float(np.clip(luma_strength, 0.0, 1.0))
    transferred_lab[..., 0] = np.clip(lut_lab[..., 0] * (1.0 - lw) + l_transfer * lw, 0.0, 100.0)

    # Chromaticity (a*, b*): full Reinhard mean/std transfer
    transferred_lab[..., 1] = np.clip((lut_lab[..., 1] - src_mean[1]) * std_ratio[1] + ref_mean[1], -128.0, 127.0)
    transferred_lab[..., 2] = np.clip((lut_lab[..., 2] - src_mean[2]) * std_ratio[2] + ref_mean[2], -128.0, 127.0)

    graded = lab_to_srgb(transferred_lab)

    # Optional 3-way Lift / Gamma / Gain
    graded = apply_lift_gamma_gain(graded, lift=lift, gamma=gamma, gain=gain)

    # Optional ACES Narkowicz Filmic Tone Mapping
    if aces:
        graded = apply_aces_narkowicz(graded, exposure=aces_exposure)

    # Blend with identity by strength
    s = float(np.clip(strength, 0.0, 1.0))
    final_lut = np.clip(identity * (1.0 - s) + graded * s, 0.0, 1.0)

    stats = {
        "source_mode": source_mode,
        "source_lab_mean": [round(float(x), 3) for x in src_mean],
        "source_lab_std": [round(float(x), 3) for x in src_std],
        "reference_lab_mean": [round(float(x), 3) for x in ref_mean],
        "reference_lab_std": [round(float(x), 3) for x in ref_std],
        "std_ratio_clamped": [round(float(x), 3) for x in std_ratio],
        "lut_size": size,
        "strength": s,
        "luma_strength": lw,
        "aces": aces,
    }
    return final_lut, stats


# =============================================================================
# CLI Helpers & Subcommands
# =============================================================================


def _parse_vec3(raw: str, name: str) -> Tuple[float, float, float]:
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) == 1:
        v = float(parts[0])
        return (v, v, v)
    if len(parts) == 3:
        return (float(parts[0]), float(parts[1]), float(parts[2]))
    raise ValueError(f"--{name} expects 1 or 3 comma-separated floats (e.g. '1,1,1'), got '{raw}'")


def _apply_lut_to_pil(
    img: Image.Image,
    lut: np.ndarray,
    dmin: np.ndarray,
    dmax: np.ndarray,
    strength: float = 1.0,
) -> Image.Image:
    """Apply 3D LUT to a PIL image while strictly preserving any alpha channel."""
    has_alpha = img.mode in ("RGBA", "LA") or ("transparency" in img.info)
    if has_alpha:
        rgba = img.convert("RGBA")
        arr = np.asarray(rgba, dtype=np.float64) / 255.0
        rgb_out = apply_lut_trilinear(arr[..., :3], lut, dmin, dmax, strength=strength)
        out_u8 = np.empty_like(np.asarray(rgba), dtype=np.uint8)
        out_u8[..., :3] = np.rint(rgb_out * 255.0).astype(np.uint8)
        out_u8[..., 3] = np.asarray(rgba)[..., 3]  # exact alpha preservation
        return Image.fromarray(out_u8, mode="RGBA")
    else:
        rgb = img.convert("RGB")
        arr = np.asarray(rgb, dtype=np.float64) / 255.0
        rgb_out = apply_lut_trilinear(arr, lut, dmin, dmax, strength=strength)
        out_u8 = np.rint(rgb_out * 255.0).astype(np.uint8)
        return Image.fromarray(out_u8, mode="RGB")


def cmd_identity(args: argparse.Namespace) -> int:
    lut = make_identity_lut(args.size)
    outputs = {}
    if args.out_png:
        out_png = Path(args.out_png)
        out_png.parent.mkdir(parents=True, exist_ok=True)
        img = lut_to_strip_image(lut)
        img.save(out_png)
        outputs["png"] = str(out_png)
        outputs["png_dimensions"] = [img.width, img.height]
    if args.out_cube:
        out_cube = Path(args.out_cube)
        save_cube_lut(lut, out_cube, title=args.title)
        outputs["cube"] = str(out_cube)
    if not outputs:
        raise ValueError("Provide at least one of --out-png or --out-cube.")
    print(json.dumps({"status": "ok", "size": args.size, "outputs": outputs}, indent=2))
    return 0


def cmd_match_style(args: argparse.Namespace) -> int:
    ref_img = Image.open(args.reference)
    src_img = Image.open(args.source) if args.source else None

    lift = _parse_vec3(args.lift, "lift")
    gamma = _parse_vec3(args.gamma, "gamma")
    gain = _parse_vec3(args.gain, "gain")

    lut, stats = build_style_lut(
        reference_img=ref_img,
        source_img=src_img,
        size=args.size,
        strength=args.strength,
        luma_strength=args.luma_strength,
        lift=lift,
        gamma=gamma,
        gain=gain,
        aces=args.aces,
        aces_exposure=args.aces_exposure,
    )

    outputs = {}
    if args.out_png:
        out_png = Path(args.out_png)
        out_png.parent.mkdir(parents=True, exist_ok=True)
        strip_img = lut_to_strip_image(lut)
        strip_img.save(out_png)
        outputs["png"] = str(out_png)
        outputs["png_dimensions"] = [strip_img.width, strip_img.height]
    if args.out_cube:
        out_cube = Path(args.out_cube)
        save_cube_lut(lut, out_cube, title=args.title)
        outputs["cube"] = str(out_cube)
    if args.preview_out and src_img is not None:
        prev_path = Path(args.preview_out)
        prev_path.parent.mkdir(parents=True, exist_ok=True)
        dmin = np.zeros(3, dtype=np.float64)
        dmax = np.ones(3, dtype=np.float64)
        graded = _apply_lut_to_pil(src_img, lut, dmin, dmax, strength=1.0)
        graded.save(prev_path)
        outputs["preview"] = str(prev_path)
    if not outputs:
        raise ValueError("Provide at least one of --out-png or --out-cube.")

    print(json.dumps({"status": "ok", "stats": stats, "outputs": outputs}, indent=2))
    return 0


def cmd_apply(args: argparse.Namespace) -> int:
    lut_path = Path(args.lut)
    lut, dmin, dmax = load_lut(lut_path)

    in_path = Path(args.input)
    out_path = Path(args.output)
    supported_exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tga"}

    processed = []
    if in_path.is_dir():
        out_path.mkdir(parents=True, exist_ok=True)
        files = sorted(p for p in in_path.iterdir() if p.is_file() and p.suffix.lower() in supported_exts)
        for fp in files:
            img = Image.open(fp)
            graded = _apply_lut_to_pil(img, lut, dmin, dmax, strength=args.strength)
            dst = out_path / fp.name
            graded.save(dst)
            processed.append(str(dst))
    else:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        img = Image.open(in_path)
        graded = _apply_lut_to_pil(img, lut, dmin, dmax, strength=args.strength)
        graded.save(out_path)
        processed.append(str(out_path))

    print(
        json.dumps(
            {
                "status": "ok",
                "lut": str(lut_path),
                "lut_size": int(lut.shape[0]),
                "strength": float(args.strength),
                "processed_count": len(processed),
                "outputs": processed,
            },
            indent=2,
        )
    )
    return 0


# =============================================================================
# Built-in Self-Test
# =============================================================================


def _make_synthetic_cool_image(width: int = 128, height: int = 128) -> Image.Image:
    """Synthesize a cool-blue structured RGBA test image with luminance gradients and shapes."""
    y, x = np.mgrid[0:height, 0:width].astype(np.float64)
    nx = x / (width - 1)
    ny = y / (height - 1)

    # Cool blue-teal base with smooth vertical & horizontal luminance variation
    luma_pattern = 0.25 + 0.55 * (0.6 * (1.0 - ny) + 0.4 * np.sin(nx * np.pi))
    # Add geometric contrast block
    circle = ((nx - 0.5) ** 2 + (ny - 0.45) ** 2) < 0.06
    luma_pattern = np.where(circle, np.clip(luma_pattern + 0.22, 0.0, 0.95), luma_pattern)

    r = np.clip(luma_pattern * 0.42, 0.0, 1.0)
    g = np.clip(luma_pattern * 0.72, 0.0, 1.0)
    b = np.clip(luma_pattern * 1.15, 0.0, 1.0)

    # Alpha mask (opaque interior + transparent corners) to verify alpha preservation
    alpha = np.where((nx > 0.05) & (nx < 0.95) & (ny > 0.05) & (ny < 0.95), 255, 0).astype(np.uint8)
    rgb_u8 = np.rint(np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)
    rgba = np.concatenate([rgb_u8, alpha[..., None]], axis=-1)
    return Image.fromarray(rgba, mode="RGBA")


def _make_synthetic_warm_sunset_reference(width: int = 128, height: int = 128) -> Image.Image:
    """Synthesize a warm-sunset concept-art reference image (golden amber + crimson twilight)."""
    y, x = np.mgrid[0:height, 0:width].astype(np.float64)
    nx = x / (width - 1)
    ny = y / (height - 1)

    # Warm golden horizon transitioning to rich amber-crimson
    r = np.clip(0.92 - 0.30 * ny + 0.06 * np.sin(nx * 2.0 * np.pi), 0.0, 1.0)
    g = np.clip(0.68 - 0.42 * ny + 0.04 * np.cos(nx * np.pi), 0.0, 1.0)
    b = np.clip(0.28 - 0.18 * ny, 0.0, 1.0)
    rgb_u8 = np.rint(np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)
    return Image.fromarray(rgb_u8, mode="RGB")


def cmd_self_test(_args: argparse.Namespace) -> int:
    with tempfile.TemporaryDirectory(prefix="lut_pipeline_selftest_") as tmp:
        tmp_dir = Path(tmp)

        # 1. Generate & validate 16x16x16 (256x16) and 32x32x32 (1024x32) identity LUTs
        id16 = make_identity_lut(16)
        id16_png = tmp_dir / "identity_256x16.png"
        id16_cube = tmp_dir / "identity_16.cube"
        lut_to_strip_image(id16).save(id16_png)
        save_cube_lut(id16, id16_cube, title="Neutral Identity 16")

        id32 = make_identity_lut(32)
        id32_png = tmp_dir / "identity_1024x32.png"
        id32_cube = tmp_dir / "identity_32.cube"
        lut_to_strip_image(id32).save(id32_png)
        save_cube_lut(id32, id32_cube, title="Neutral Identity 32")

        # Validate PNG strip dimensions
        w16, h16 = Image.open(id16_png).size
        w32, h32 = Image.open(id32_png).size
        assert (w16, h16) == (256, 16), f"Expected 256x16 strip, got {w16}x{h16}"
        assert (w32, h32) == (1024, 32), f"Expected 1024x32 strip, got {w32}x{h32}"

        # Validate .cube spec format (headers, LF endings, exact row count)
        cube_text = id16_cube.read_text(encoding="ascii")
        assert "\r" not in cube_text, ".cube file must use LF line endings without CR"
        assert "LUT_3D_SIZE 16" in cube_text
        assert "DOMAIN_MIN 0.000000 0.000000 0.000000" in cube_text
        assert "DOMAIN_MAX 1.000000 1.000000 1.000000" in cube_text
        loaded_id16_cube, dmin16, dmax16 = load_lut(id16_cube)
        loaded_id16_png, _, _ = load_lut(id16_png)
        assert loaded_id16_cube.shape == (16, 16, 16, 3)
        assert loaded_id16_png.shape == (16, 16, 16, 3)

        # 2. Verify identity LUT round-trip error == 0.0
        cool_img = _make_synthetic_cool_image(128, 128)
        cool_arr = np.asarray(cool_img, dtype=np.float64)

        rt_png = np.asarray(_apply_lut_to_pil(cool_img, loaded_id16_png, dmin16, dmax16), dtype=np.float64)
        rt_cube = np.asarray(_apply_lut_to_pil(cool_img, loaded_id16_cube, dmin16, dmax16), dtype=np.float64)

        identity_png_max_err = float(np.max(np.abs(rt_png - cool_arr)))
        identity_cube_max_err = float(np.max(np.abs(rt_cube - cool_arr)))
        assert identity_png_max_err == 0.0, f"Identity 256x16 PNG round-trip error != 0: {identity_png_max_err}"
        assert identity_cube_max_err == 0.0, f"Identity .cube round-trip error != 0: {identity_cube_max_err}"

        # 3. Build warm-sunset style LUT from synthetic concept-art reference
        warm_ref = _make_synthetic_warm_sunset_reference(128, 128)
        style_lut, style_stats = build_style_lut(
            reference_img=warm_ref,
            source_img=cool_img,
            size=16,
            strength=1.0,
            luma_strength=0.35,
            aces=False,
        )

        style_png_path = tmp_dir / "warm_sunset_256x16.png"
        style_cube_path = tmp_dir / "warm_sunset_16.cube"
        lut_to_strip_image(style_lut).save(style_png_path)
        save_cube_lut(style_lut, style_cube_path, title="Warm Sunset Style LUT")

        # Validate saved style LUT formats
        sw, sh = Image.open(style_png_path).size
        assert (sw, sh) == (256, 16), f"Style PNG expected 256x16, got {sw}x{sh}"
        loaded_style_png, smin_p, smax_p = load_lut(style_png_path)
        loaded_style_cube, smin_c, smax_c = load_lut(style_cube_path)

        # 4. Apply style LUT to cool-blue test image via trilinear interpolation
        graded_from_png = _apply_lut_to_pil(cool_img, loaded_style_png, smin_p, smax_p)
        graded_from_cube = _apply_lut_to_pil(cool_img, loaded_style_cube, smin_c, smax_c)

        # Verify alpha preservation
        alpha_orig = np.asarray(cool_img)[..., 3]
        alpha_graded = np.asarray(graded_from_png)[..., 3]
        alpha_max_err = float(np.max(np.abs(alpha_graded.astype(np.float64) - alpha_orig.astype(np.float64))))
        assert alpha_max_err == 0.0, f"Alpha channel modified: max_err={alpha_max_err}"

        # Verify PNG strip vs .cube consistency
        png_vs_cube_mae = float(
            np.mean(
                np.abs(
                    np.asarray(graded_from_png, dtype=np.float64)[..., :3]
                    - np.asarray(graded_from_cube, dtype=np.float64)[..., :3]
                )
            )
            / 255.0
        )
        assert png_vs_cube_mae < 0.005, f"PNG vs .cube divergence too high: {png_vs_cube_mae}"

        # 5. Verify Lab color distance drops substantially toward reference while preserving luminance structure
        opaque_mask = alpha_orig >= 128
        ref_mean_lab, _ = _compute_image_lab_stats(warm_ref)

        orig_lab = srgb_to_lab(np.asarray(cool_img, dtype=np.float64)[..., :3] / 255.0)
        graded_lab = srgb_to_lab(np.asarray(graded_from_png, dtype=np.float64)[..., :3] / 255.0)

        orig_mean_lab = np.mean(orig_lab[opaque_mask], axis=0)
        graded_mean_lab = np.mean(graded_lab[opaque_mask], axis=0)

        delta_e_before = float(np.linalg.norm(orig_mean_lab - ref_mean_lab))
        delta_e_after = float(np.linalg.norm(graded_mean_lab - ref_mean_lab))
        delta_e_reduction_pct = (1.0 - delta_e_after / max(delta_e_before, 1e-6)) * 100.0

        # Luminance structure preservation (Pearson correlation on L* over opaque pixels)
        l_orig = orig_lab[opaque_mask, 0]
        l_graded = graded_lab[opaque_mask, 0]
        luma_corr = float(np.corrcoef(l_orig, l_graded)[0, 1])

        assert delta_e_reduction_pct > 60.0, (
            f"Expected >60% Lab distance reduction toward reference, got {delta_e_reduction_pct:.2f}%"
        )
        assert luma_corr > 0.95, f"Expected luminance correlation >0.95, got {luma_corr:.4f}"

        # 6. Also verify ACES Narkowicz + Lift/Gamma/Gain path runs cleanly within [0, 1]
        aces_lut, _ = build_style_lut(
            reference_img=warm_ref,
            source_img=None,
            size=16,
            strength=0.85,
            luma_strength=0.25,
            lift=(0.01, 0.0, -0.01),
            gamma=(1.02, 1.0, 0.98),
            gain=(1.05, 1.0, 0.95),
            aces=True,
            aces_exposure=1.0,
        )
        assert np.all((aces_lut >= 0.0) & (aces_lut <= 1.0))

        metrics = {
            "identity_png_256x16_roundtrip_max_error": identity_png_max_err,
            "identity_cube_16_roundtrip_max_error": identity_cube_max_err,
            "identity_1024x32_dimensions": [w32, h32],
            "style_strip_256x16_dimensions": [sw, sh],
            "lab_delta_e_before": round(delta_e_before, 3),
            "lab_delta_e_after": round(delta_e_after, 3),
            "lab_delta_e_reduction_pct": round(delta_e_reduction_pct, 2),
            "luminance_structure_pearson_r": round(luma_corr, 4),
            "png_vs_cube_mae": round(png_vs_cube_mae, 6),
            "alpha_max_error": alpha_max_err,
            "aces_and_lgg_lut_valid": True,
        }
        print("SELF-TEST PASSED")
        print(json.dumps(metrics, indent=2))
        return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="3D Color Grading LUT Generation & Cross-Asset Style Palette Unification Pipeline"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # identity
    p_id = sub.add_parser("identity", help="Generate neutral identity 3D LUT (.png strip and/or .cube)")
    p_id.add_argument("--size", type=int, default=16, help="Cube edge size N (16 -> 256x16, 32 -> 1024x32)")
    p_id.add_argument("--out-png", type=str, default=None, help="Output horizontal strip PNG path")
    p_id.add_argument("--out-cube", type=str, default=None, help="Output Adobe .cube file path")
    p_id.add_argument("--title", type=str, default="Neutral Identity LUT", help="TITLE header for .cube")
    p_id.set_defaults(func=cmd_identity)

    # match-style
    p_ms = sub.add_parser(
        "match-style",
        help="Bake Reinhard Lab color transfer + optional Lift/Gamma/Gain + ACES filmic curve into a 3D LUT",
    )
    p_ms.add_argument("--reference", type=str, required=True, help="Reference concept-art image path")
    p_ms.add_argument("--source", type=str, default=None, help="Optional source asset/screenshot image path")
    p_ms.add_argument("--out-png", type=str, default=None, help="Output horizontal strip PNG path")
    p_ms.add_argument("--out-cube", type=str, default=None, help="Output Adobe .cube file path")
    p_ms.add_argument("--size", type=int, default=16, help="Cube edge size N (16 -> 256x16, 32 -> 1024x32)")
    p_ms.add_argument("--strength", type=float, default=1.0, help="Blend factor against identity LUT [0.0..1.0]")
    p_ms.add_argument(
        "--luma-strength",
        type=float,
        default=0.35,
        help="Luminance transfer weight [0.0..1.0] (lower preserves original exposure/contrast)",
    )
    p_ms.add_argument("--lift", type=str, default="0,0,0", help="Shadow lift R,G,B in linear space (default 0,0,0)")
    p_ms.add_argument("--gamma", type=str, default="1,1,1", help="Midtone gamma R,G,B in linear space (default 1,1,1)")
    p_ms.add_argument("--gain", type=str, default="1,1,1", help="Highlight gain R,G,B in linear space (default 1,1,1)")
    p_ms.add_argument("--aces", action="store_true", help="Apply ACES Narkowicz filmic tone mapping curve")
    p_ms.add_argument("--aces-exposure", type=float, default=1.0, help="Pre-ACES linear exposure scale (default 1.0)")
    p_ms.add_argument("--title", type=str, default="Matched Style LUT", help="TITLE header for .cube")
    p_ms.add_argument("--preview-out", type=str, default=None, help="Optional graded preview path (requires --source)")
    p_ms.set_defaults(func=cmd_match_style)

    # apply
    p_ap = sub.add_parser("apply", help="Apply a .png strip or .cube 3D LUT to an image or folder")
    p_ap.add_argument("--lut", type=str, required=True, help="Path to .png strip or .cube 3D LUT")
    p_ap.add_argument("--input", type=str, required=True, help="Input image file or directory")
    p_ap.add_argument("--output", type=str, required=True, help="Output image file or directory")
    p_ap.add_argument("--strength", type=float, default=1.0, help="LUT blend strength [0.0..1.0]")
    p_ap.set_defaults(func=cmd_apply)

    # self-test
    p_st = sub.add_parser("self-test", help="Run built-in verification suite")
    p_st.set_defaults(func=cmd_self_test)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
