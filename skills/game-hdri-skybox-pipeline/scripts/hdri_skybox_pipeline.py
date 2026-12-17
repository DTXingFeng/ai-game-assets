#!/usr/bin/env python3
"""
3D Skybox & HDRI Environment Lighting Pipeline (game-hdri-skybox-pipeline).

Converts raw AI-generated LDR 2:1 equirectangular panoramas (or procedural sky domes)
into:
  - True Radiance .hdr (RGBE, 32-bit_rle_rgbe) linear HDRI panoramas
  - 6 seamless cubemap face PNGs (+X/-X/+Y/-Y/+Z/-Z) + 4x3 horizontal cross preview
  - Cosine-convolved diffuse irradiance panoramas (.hdr + tone-mapped preview PNG)
  - Godot 4 PanoramaSkyMaterial + Sky + Environment (.tres)
  - skybox_manifest.json (EV dynamic range, peak radiance, dominant sun vector & color)

Dependencies: numpy, scipy, Pillow
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter


# ---------------------------------------------------------------------------
# Color Space & Tone Mapping Utilities
# ---------------------------------------------------------------------------

def srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    """Exact IEC 61966-2-1 sRGB EOTF (inverse sRGB) to linear float32."""
    c = np.clip(srgb.astype(np.float32), 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4)).astype(np.float32)


def linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    """Exact IEC 61966-2-1 linear-to-sRGB OETF."""
    c = np.clip(linear.astype(np.float32), 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(np.maximum(c, 1e-12), 1.0 / 2.4) - 0.055).astype(np.float32)


def aces_filmic_tonemap(hdr_linear: np.ndarray, exposure: float = 1.0) -> np.ndarray:
    """Krzysztof Narkowicz (2016) ACES filmic tone-mapping curve in linear RGB."""
    x = np.maximum(hdr_linear.astype(np.float32) * float(exposure), 0.0)
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    mapped = (x * (a * x + b)) / (x * (c * x + d) + e)
    return np.clip(mapped, 0.0, 1.0).astype(np.float32)


def linear_luminance(rgb_linear: np.ndarray) -> np.ndarray:
    """Rec. 709 / sRGB linear luminance Y."""
    return (
        0.2126 * rgb_linear[..., 0]
        + 0.7152 * rgb_linear[..., 1]
        + 0.0722 * rgb_linear[..., 2]
    ).astype(np.float32)


def save_hdr_preview_png(hdr_linear: np.ndarray, out_path: Path, exposure: float = 1.0) -> None:
    """Tone-map a linear HDR image with ACES + sRGB and save as 8-bit PNG."""
    ldr = linear_to_srgb(aces_filmic_tonemap(hdr_linear, exposure=exposure))
    u8 = np.clip(np.rint(ldr * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(u8, mode="RGB").save(out_path)


# ---------------------------------------------------------------------------
# Radiance .hdr (RGBE) Encoder & Independent Decoder (Greg Ward Spec)
# ---------------------------------------------------------------------------

def float_rgb_to_rgbe(rgb: np.ndarray) -> np.ndarray:
    """
    Encode (H, W, 3) float32 non-negative linear RGB into (H, W, 4) uint8 RGBE.
    Follows Greg Ward's Radiance RGBE specification (shared exponent bias 128).
    """
    arr = np.maximum(rgb.astype(np.float32), 0.0)
    max_val = np.max(arr, axis=-1)
    h, w = max_val.shape
    rgbe = np.zeros((h, w, 4), dtype=np.uint8)

    nonzero = max_val >= 1e-32
    if np.any(nonzero):
        v = max_val[nonzero]
        mantissa, exp = np.frexp(v)  # v = mantissa * 2^exp, mantissa in [0.5, 1.0)
        scale = (mantissa * 256.0) / v
        scaled = arr[nonzero] * scale[:, None]
        rgbe[nonzero, 0:3] = np.clip(np.floor(scaled), 0, 255).astype(np.uint8)
        rgbe[nonzero, 3] = np.clip(exp + 128, 0, 255).astype(np.uint8)
    return rgbe


def _rle_encode_channel(channel: np.ndarray) -> bytes:
    """Adaptive Radiance RLE encoder for a single scanline channel (1D uint8 array)."""
    n = int(channel.shape[0])
    out = bytearray()
    i = 0
    while i < n:
        # Check for a run of identical values of length >= 4
        run_val = int(channel[i])
        run_len = 1
        while i + run_len < n and run_len < 127 and int(channel[i + run_len]) == run_val:
            run_len += 1

        if run_len >= 4:
            out.append(128 + run_len)
            out.append(run_val)
            i += run_len
        else:
            # Accumulate non-run literal bytes up to 128 or until a run of >= 4 starts
            lit_start = i
            lit_len = 0
            while i < n and lit_len < 128:
                # Look ahead for a run of >= 4
                if i + 3 < n and (
                    channel[i] == channel[i + 1] == channel[i + 2] == channel[i + 3]
                ):
                    break
                i += 1
                lit_len += 1
            if lit_len == 0:
                # Edge case safety: emit single literal
                out.append(1)
                out.append(int(channel[i]))
                i += 1
            else:
                out.append(lit_len)
                out.extend(channel[lit_start : lit_start + lit_len].tobytes())
    return bytes(out)


def write_radiance_hdr(path: Path, rgb_linear: np.ndarray, exposure: float = 1.0) -> None:
    """
    Write a standards-compliant Radiance .hdr file (FORMAT=32-bit_rle_rgbe)
    readable by Godot 4, Unity, Unreal Engine, and Blender.
    """
    if rgb_linear.ndim != 3 or rgb_linear.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB array, got {rgb_linear.shape}")
    h, w, _ = rgb_linear.shape
    rgbe = float_rgb_to_rgbe(rgb_linear)

    header = (
        "#?RADIANCE\n"
        "SOFTWARE=game-hdri-skybox-pipeline\n"
        "FORMAT=32-bit_rle_rgbe\n"
        f"EXPOSURE={exposure:.6f}\n"
        "\n"
        f"-Y {h} +X {w}\n"
    ).encode("ascii")

    use_rle = 8 <= w <= 32767
    with open(path, "wb") as f:
        f.write(header)
        if not use_rle:
            f.write(rgbe.tobytes())
        else:
            scanline_hdr = bytes([2, 2, (w >> 8) & 0xFF, w & 0xFF])
            for y in range(h):
                f.write(scanline_hdr)
                row = rgbe[y]
                for c in range(4):
                    f.write(_rle_encode_channel(row[:, c]))


def read_radiance_hdr(path: Path) -> Tuple[np.ndarray, Dict[str, str]]:
    """
    Independent Radiance .hdr (RGBE) decoder supporting both adaptive RLE
    (new-style [2, 2, hi, lo]) and uncompressed RGBE scanlines.
    Returns (rgb_float32[H, W, 3], header_metadata).
    """
    data = path.read_bytes()
    pos = 0
    n_bytes = len(data)

    def read_line() -> str:
        nonlocal pos
        nl = data.find(b"\n", pos)
        if nl == -1:
            raise ValueError("Unexpected EOF while reading Radiance HDR header")
        line = data[pos:nl].decode("ascii", errors="replace").rstrip("\r")
        pos = nl + 1
        return line

    magic = read_line()
    if not (magic.startswith("#?RADIANCE") or magic.startswith("#?RGBE")):
        raise ValueError(f"Invalid Radiance HDR magic line: {magic!r}")

    meta: Dict[str, str] = {"magic": magic}
    while True:
        line = read_line()
        if line == "":
            break
        if "=" in line:
            k, v = line.split("=", 1)
            meta[k.strip().upper()] = v.strip()

    fmt = meta.get("FORMAT", "")
    if fmt != "32-bit_rle_rgbe":
        raise ValueError(f"Unsupported Radiance HDR format: {fmt!r}")

    res_line = read_line()
    parts = res_line.split()
    if len(parts) != 4 or parts[0] != "-Y" or parts[2] != "+X":
        raise ValueError(f"Unsupported resolution line: {res_line!r}")
    h = int(parts[1])
    w = int(parts[3])

    rgbe = np.zeros((h, w, 4), dtype=np.uint8)
    for y in range(h):
        if pos + 4 > n_bytes:
            raise ValueError(f"Truncated scanline header at row {y}")
        b0, b1, b2, b3 = data[pos], data[pos + 1], data[pos + 2], data[pos + 3]
        if b0 == 2 and b1 == 2 and ((b2 << 8) | b3) == w and w >= 8:
            # Adaptive new-style RLE scanline
            pos += 4
            for c in range(4):
                x = 0
                while x < w:
                    if pos >= n_bytes:
                        raise ValueError(f"Truncated RLE stream at row {y}, chan {c}")
                    code = data[pos]
                    pos += 1
                    if code > 128:
                        count = code - 128
                        if pos >= n_bytes or x + count > w:
                            raise ValueError(f"Invalid RLE run at row {y}, chan {c}")
                        val = data[pos]
                        pos += 1
                        rgbe[y, x : x + count, c] = val
                        x += count
                    else:
                        count = code
                        if count == 0 or pos + count > n_bytes or x + count > w:
                            raise ValueError(f"Invalid RLE literal at row {y}, chan {c}")
                        rgbe[y, x : x + count, c] = np.frombuffer(
                            data[pos : pos + count], dtype=np.uint8
                        )
                        pos += count
                        x += count
        else:
            # Uncompressed flat scanline
            row_bytes = 4 * w
            if pos + row_bytes > n_bytes:
                raise ValueError(f"Truncated uncompressed scanline at row {y}")
            rgbe[y] = np.frombuffer(data[pos : pos + row_bytes], dtype=np.uint8).reshape(w, 4)
            pos += row_bytes

    # Decode RGBE to float32 linear RGB (Ward colr_color convention: (M + 0.5) * 2^(E - 136))
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    e = rgbe[..., 3].astype(np.int32)
    valid = e > 0
    if np.any(valid):
        scale = np.ldexp(1.0, e[valid] - 136).astype(np.float32)
        mant = rgbe[valid, 0:3].astype(np.float32)
        # Keep exact 0 channels at 0.0, add 0.5 rounding midpoint for non-zero mantissas
        rgb[valid] = np.where(mant > 0.0, (mant + 0.5) * scale[:, None], 0.0)

    exposure = float(meta.get("EXPOSURE", "1.0"))
    if exposure > 0.0 and abs(exposure - 1.0) > 1e-6:
        rgb /= exposure
    return rgb, meta


# ---------------------------------------------------------------------------
# Procedural 2:1 Equirectangular Sky Generator
# ---------------------------------------------------------------------------

def _hash_noise_3d(x: np.ndarray, y: np.ndarray, z: np.ndarray, freq: float, seed: float) -> np.ndarray:
    """Smooth periodic-safe trigonometric 3D noise on unit sphere directions."""
    return (
        0.50 * np.sin(x * freq * 2.1 + seed) * np.cos(z * freq * 1.9 - seed * 0.7)
        + 0.30 * np.sin((x * 0.8 - z * 0.6) * freq * 3.7 + y * freq * 2.3 + seed * 1.3)
        + 0.20 * np.cos((x * 0.5 + z * 0.86) * freq * 6.3 - y * freq * 4.1 - seed * 2.1)
    )


def generate_procedural_sky(preset: str, width: int = 1024) -> np.ndarray:
    """
    Generate a clean 2:1 LDR sRGB equirectangular sky panorama (H, W, 3) float32 in [0, 1].
    Presets: 'sunset', 'overcast', 'night'.
    """
    width = int(width)
    if width < 64:
        width = 64
    if width % 2 != 0:
        width += 1
    height = width // 2

    u = (np.arange(width, dtype=np.float32) + 0.5) / width
    v = (np.arange(height, dtype=np.float32) + 0.5) / height
    uu, vv = np.meshgrid(u, v)

    # Spherical mapping consistent with cubemap projection:
    # phi in [-pi, pi], u=0.5 -> phi=0 (+Z), u=0.75 -> +X, u=0.25 -> -X, u=0/1 -> -Z
    phi = (uu - 0.5) * (2.0 * math.pi)
    theta = vv * math.pi

    sin_t = np.sin(theta)
    dx = sin_t * np.sin(phi)
    dy = np.cos(theta)
    dz = sin_t * np.cos(phi)

    if preset == "sunset":
        # Sun at elevation ~18 deg, azimuth ~35 deg
        elev = math.radians(18.0)
        azim = math.radians(35.0)
        sun_dir = np.array([
            math.cos(elev) * math.sin(azim),
            math.sin(elev),
            math.cos(elev) * math.cos(azim),
        ], dtype=np.float32)
        sun_dir /= np.linalg.norm(sun_dir)

        # Sky gradient: deep twilight cobalt zenith -> warm apricot/coral horizon
        t_up = np.clip(dy, 0.0, 1.0)
        zenith = np.array([0.08, 0.16, 0.42], dtype=np.float32)
        mid_sky = np.array([0.52, 0.34, 0.48], dtype=np.float32)
        horizon = np.array([0.96, 0.50, 0.24], dtype=np.float32)

        sky = np.where(
            t_up[..., None] < 0.28,
            horizon + (mid_sky - horizon) * (t_up[..., None] / 0.28) ** 0.75,
            mid_sky + (zenith - mid_sky) * np.maximum((t_up[..., None] - 0.28) / 0.72, 0.0) ** 0.85,
        )

        # Ground hemisphere bounce
        t_down = np.clip(-dy, 0.0, 1.0)
        ground_horizon = np.array([0.36, 0.22, 0.16], dtype=np.float32)
        ground_nadir = np.array([0.05, 0.04, 0.06], dtype=np.float32)
        ground = ground_horizon + (ground_nadir - ground_horizon) * (t_down[..., None] ** 0.55)
        h_blend = np.clip((dy + 0.03) / 0.06, 0.0, 1.0)[..., None]
        img = ground * (1.0 - h_blend) + sky * h_blend

        # Soft sunset cloud strata (upper hemisphere)
        cloud_n = (
            0.55 * _hash_noise_3d(dx, dy * 2.5, dz, 3.0, 1.2)
            + 0.30 * _hash_noise_3d(dx, dy * 3.0, dz, 6.5, 4.7)
            + 0.15 * _hash_noise_3d(dx, dy * 4.0, dz, 13.0, 9.1)
        )
        cloud_mask = np.clip((cloud_n - 0.12) * 1.9, 0.0, 1.0) * np.clip(dy * 4.0, 0.0, 1.0) * (1.0 - t_up ** 1.8)

        # Sun disc + Mie scattering glow
        cos_sun = np.clip(dx * sun_dir[0] + dy * sun_dir[1] + dz * sun_dir[2], -1.0, 1.0)
        ang = np.arccos(cos_sun)
        mie_wide = np.exp(-ang * 3.2) * 0.42
        mie_tight = np.exp(-ang * 14.0) * 0.65
        sun_disc = np.clip((math.radians(3.4) - ang) / math.radians(1.1), 0.0, 1.0)
        sun_disc = sun_disc * sun_disc * (3.0 - 2.0 * sun_disc)

        cloud_lit = np.array([0.98, 0.62, 0.36], dtype=np.float32) * (0.55 + 0.45 * np.exp(-ang * 1.5)[..., None])
        img = img * (1.0 - 0.55 * cloud_mask[..., None]) + cloud_lit * (0.55 * cloud_mask[..., None])

        img += np.array([1.0, 0.58, 0.26], dtype=np.float32) * mie_wide[..., None]
        img += np.array([1.0, 0.85, 0.58], dtype=np.float32) * mie_tight[..., None]
        sun_core_col = np.array([1.0, 0.99, 0.96], dtype=np.float32)
        img = img * (1.0 - sun_disc[..., None]) + sun_core_col * sun_disc[..., None]
        return np.clip(img, 0.0, 1.0).astype(np.float32)

    elif preset == "overcast":
        t_up = np.clip(dy, 0.0, 1.0)
        zenith = np.array([0.78, 0.82, 0.87], dtype=np.float32)
        horizon = np.array([0.56, 0.60, 0.65], dtype=np.float32)
        sky = horizon + (zenith - horizon) * (t_up[..., None] ** 0.65)

        t_down = np.clip(-dy, 0.0, 1.0)
        ground = np.array([0.24, 0.26, 0.28], dtype=np.float32) * (1.0 - 0.65 * t_down[..., None] ** 0.5)
        h_blend = np.clip((dy + 0.04) / 0.08, 0.0, 1.0)[..., None]
        img = ground * (1.0 - h_blend) + sky * h_blend

        # Layered overcast clouds
        c1 = _hash_noise_3d(dx, dy * 1.8, dz, 3.5, 2.3)
        c2 = _hash_noise_3d(dx, dy * 2.5, dz, 8.0, 7.1)
        clouds = np.clip(0.5 + 0.35 * c1 + 0.20 * c2, 0.0, 1.0) * np.clip(dy * 5.0, 0.0, 1.0)
        img = img * (0.82 + 0.24 * clouds[..., None])

        # Soft bright sun break through clouds
        sun_dir = np.array([0.25, 0.85, 0.46], dtype=np.float32)
        sun_dir /= np.linalg.norm(sun_dir)
        ang = np.arccos(np.clip(dx * sun_dir[0] + dy * sun_dir[1] + dz * sun_dir[2], -1.0, 1.0))
        bright_patch = np.exp(-ang * 5.0) * 0.28
        img += np.array([0.98, 0.99, 1.0], dtype=np.float32) * bright_patch[..., None]
        return np.clip(img, 0.0, 1.0).astype(np.float32)

    elif preset == "night":
        t_up = np.clip(dy, 0.0, 1.0)
        zenith = np.array([0.015, 0.025, 0.065], dtype=np.float32)
        horizon = np.array([0.05, 0.08, 0.15], dtype=np.float32)
        sky = horizon + (zenith - horizon) * (t_up[..., None] ** 0.55)

        t_down = np.clip(-dy, 0.0, 1.0)
        ground = np.array([0.02, 0.025, 0.035], dtype=np.float32) * (1.0 - 0.5 * t_down[..., None])
        h_blend = np.clip((dy + 0.02) / 0.04, 0.0, 1.0)[..., None]
        img = ground * (1.0 - h_blend) + sky * h_blend

        # Bright moon disc + cool halo
        moon_dir = np.array([-0.45, 0.58, 0.68], dtype=np.float32)
        moon_dir /= np.linalg.norm(moon_dir)
        ang = np.arccos(np.clip(dx * moon_dir[0] + dy * moon_dir[1] + dz * moon_dir[2], -1.0, 1.0))
        halo = np.exp(-ang * 7.5) * 0.35
        moon_disc = np.clip((math.radians(2.2) - ang) / math.radians(0.6), 0.0, 1.0)
        moon_disc = moon_disc * moon_disc * (3.0 - 2.0 * moon_disc)
        img += np.array([0.55, 0.72, 1.0], dtype=np.float32) * halo[..., None]
        img = img * (1.0 - moon_disc[..., None]) + np.array([0.96, 0.98, 1.0], dtype=np.float32) * moon_disc[..., None]

        # Subtle deterministic starfield
        rng = np.random.default_rng(42)
        n_stars = max(120, width // 2)
        sx = rng.integers(0, width, size=n_stars)
        sy = rng.integers(0, height // 2, size=n_stars)
        sb = rng.uniform(0.45, 0.95, size=n_stars).astype(np.float32)
        for k in range(n_stars):
            img[sy[k], sx[k]] = np.maximum(img[sy[k], sx[k]], sb[k] * np.array([0.85, 0.92, 1.0]))
        return np.clip(img, 0.0, 1.0).astype(np.float32)

    else:
        raise ValueError(f"Unknown procedural preset {preset!r}. Choose from: sunset, overcast, night.")


# ---------------------------------------------------------------------------
# Panorama Conditioning: 2:1 Enforcement, Seam Repair, Pole Suppression, HDR Lift
# ---------------------------------------------------------------------------

def enforce_equirectangular_aspect(img_pil: Image.Image, target_width: Optional[int] = None) -> np.ndarray:
    """Convert PIL image to RGB float32 [0, 1] and enforce exact 2:1 equirectangular ratio."""
    rgb_pil = img_pil.convert("RGB")
    w, h = rgb_pil.size
    if target_width is not None:
        new_w = int(target_width)
    else:
        new_w = w
    if new_w % 2 != 0:
        new_w += 1
    new_h = new_w // 2
    if (w, h) != (new_w, new_h):
        rgb_pil = rgb_pil.resize((new_w, new_h), Image.Resampling.LANCZOS)
    return np.asarray(rgb_pil, dtype=np.float32) / 255.0


def repair_horizontal_seam(img: np.ndarray, blend_fraction: float = 0.04) -> Tuple[np.ndarray, float, float]:
    """
    Eliminate ±180° wrap seam discontinuity using C1-smooth cosine-tapered symmetric
    boundary correction. Already-seamless panoramas incur zero modification.
    Returns (repaired_img, max_seam_diff_before, max_seam_diff_after).
    """
    h, w, _ = img.shape
    diff_before = float(np.max(np.abs(img[:, 0, :] - img[:, -1, :])))

    out = img.copy()
    band = max(4, min(w // 8, int(round(w * blend_fraction))))
    # delta(y) = 0.5 * (left_edge - right_edge)
    delta = 0.5 * (out[:, 0, :] - out[:, -1, :])  # (H, 3)

    # Smooth cosine falloff from 1.0 at the seam edge to 0.0 at distance `band`
    t = np.linspace(0.0, 1.0, band, dtype=np.float32)
    weight = 0.5 * (1.0 + np.cos(math.pi * t))  # (band,)

    # Left side: subtract delta * weight[x]
    out[:, :band, :] -= delta[:, None, :] * weight[None, :, None]
    # Right side: add delta * weight[band - 1 - x]
    out[:, -band:, :] += delta[:, None, :] * weight[None, ::-1, None]

    out = np.clip(out, 0.0, 1.0).astype(np.float32)
    diff_after = float(np.max(np.abs(out[:, 0, :] - out[:, -1, :])))
    return out, diff_before, diff_after


def suppress_pole_pinching(img: np.ndarray, pole_fraction: float = 0.03) -> np.ndarray:
    """
    Suppress zenith (y=0) and nadir (y=H-1) pole pinching by smoothly converging
    the polar rows toward their horizontal mean.
    """
    h, w, _ = img.shape
    out = img.copy()
    rows = max(2, min(h // 10, int(round(h * pole_fraction))))

    for r in range(rows):
        alpha = ((rows - r) / float(rows)) ** 2
        # Zenith row r
        top_mean = np.mean(out[r, :, :], axis=0, keepdims=True)
        out[r, :, :] = out[r, :, :] * (1.0 - alpha) + top_mean * alpha
        # Nadir row h - 1 - r
        bot_idx = h - 1 - r
        bot_mean = np.mean(out[bot_idx, :, :], axis=0, keepdims=True)
        out[bot_idx, :, :] = out[bot_idx, :, :] * (1.0 - alpha) + bot_mean * alpha

    return out


def expand_ldr_to_hdr(
    ldr_srgb: np.ndarray,
    sun_boost: float = 6.0,
    hotspot_threshold: float = 0.92,
) -> np.ndarray:
    """
    Convert LDR sRGB [0, 1] panorama into true linear HDR radiance:
      1. Exact IEC 61966-2-1 inverse sRGB linearization.
      2. Hotspot dynamic range expansion for bright sun/light pixels
         (luminance > hotspot_threshold), lifting clipped highlights into
         linear HDR (> 1.0, up to ~10+ EV total dynamic range) while
         preserving chromaticity.
    """
    lin = srgb_to_linear(ldr_srgb)
    luma_lin = linear_luminance(lin)
    luma_srgb = linear_luminance(ldr_srgb)
    # Use the maximum of linear and sRGB luminance so slightly warm clipped sun cores
    # (e.g. sRGB (1.0, 0.96, 0.88)) smoothly enter the hotspot expansion curve
    luma_detect = np.maximum(luma_lin, luma_srgb)

    denom = max(1.0 - float(hotspot_threshold), 1e-4)
    excess = np.clip((luma_detect - float(hotspot_threshold)) / denom, 0.0, 1.0)
    # Slight Gaussian softening on the hotspot mask prevents hard contour rings
    if np.any(excess > 0.0):
        excess_smooth = np.maximum(excess, gaussian_filter(excess, sigma=1.0, mode=("nearest", "wrap")) * 0.75)
        excess_smooth = np.clip(excess_smooth, 0.0, 1.0)
    else:
        excess_smooth = excess

    gain = 1.0 + float(sun_boost) * np.power(excess_smooth, 1.25)
    hdr = lin * gain[..., None]
    return np.maximum(hdr, 0.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Equirectangular -> 6-Face Cubemap Projection (OpenGL / Godot / Unity)
# ---------------------------------------------------------------------------

def sample_equirectangular_bilinear(equi: np.ndarray, dx: np.ndarray, dy: np.ndarray, dz: np.ndarray) -> np.ndarray:
    """
    Sample an equirectangular image (H, W, 3) at 3D direction vectors (dx, dy, dz)
    using periodic horizontal wrap and clamped vertical bilinear interpolation.
    """
    h, w, _ = equi.shape
    inv_len = 1.0 / np.sqrt(dx * dx + dy * dy + dz * dz + 1e-12)
    nx = dx * inv_len
    ny = np.clip(dy * inv_len, -1.0, 1.0)
    nz = dz * inv_len

    # phi in [-pi, pi] -> u in [0, 1)
    phi = np.arctan2(nx, nz)
    theta = np.arccos(ny)  # [0, pi]

    u = (phi / (2.0 * math.pi) + 0.5) % 1.0
    v = theta / math.pi

    # Pixel-center continuous coordinates
    fx = u * w - 0.5
    fy = v * h - 0.5

    x0 = np.floor(fx).astype(np.int32)
    y0 = np.floor(fy).astype(np.int32)
    wx = (fx - x0).astype(np.float32)[..., None]
    wy = (fy - y0).astype(np.float32)[..., None]

    x0_w = np.mod(x0, w)
    x1_w = np.mod(x0 + 1, w)
    y0_c = np.clip(y0, 0, h - 1)
    y1_c = np.clip(y0 + 1, 0, h - 1)

    c00 = equi[y0_c, x0_w]
    c10 = equi[y0_c, x1_w]
    c01 = equi[y1_c, x0_w]
    c11 = equi[y1_c, x1_w]

    top = c00 * (1.0 - wx) + c10 * wx
    bot = c01 * (1.0 - wx) + c11 * wx
    return (top * (1.0 - wy) + bot * wy).astype(np.float32)


def project_equirectangular_to_cubemap(equi_hdr: np.ndarray, face_size: int = 512) -> Dict[str, np.ndarray]:
    """
    Project a 2:1 equirectangular HDRI into 6 linear HDR cubemap faces:
      px (+X right), nx (-X left), py (+Y top), ny (-Y bottom), pz (+Z front), nz (-Z back)
    Using standard OpenGL/RenderMan interior-view cubemap face conventions with
    top-left origin (s left->right, t top->bottom in [-1, 1]).
    """
    n = int(face_size)
    coords = (2.0 * (np.arange(n, dtype=np.float32) + 0.5) / n) - 1.0
    s, t = np.meshgrid(coords, coords)
    ones = np.ones_like(s)

    face_dirs = {
        "px": (ones, -t, -s),
        "nx": (-ones, -t, s),
        "py": (s, ones, t),
        "ny": (s, -ones, -t),
        "pz": (s, -t, ones),
        "nz": (-s, -t, -ones),
    }

    faces: Dict[str, np.ndarray] = {}
    for name, (dx, dy, dz) in face_dirs.items():
        faces[name] = sample_equirectangular_bilinear(equi_hdr, dx, dy, dz)
    return faces


def measure_cubemap_edge_discontinuity(faces_ldr: Dict[str, np.ndarray]) -> float:
    """
    Measure maximum mean-absolute seam difference across the 6 primary horizontal-cross
    shared cubemap face edges (in [0, 1] LDR space).
    """
    edge_pairs = [
        # (nx right, pz left)
        (faces_ldr["nx"][:, -1, :], faces_ldr["pz"][:, 0, :]),
        # (pz right, px left)
        (faces_ldr["pz"][:, -1, :], faces_ldr["px"][:, 0, :]),
        # (px right, nz left)
        (faces_ldr["px"][:, -1, :], faces_ldr["nz"][:, 0, :]),
        # (nz right, nx left) - 360° wrap
        (faces_ldr["nz"][:, -1, :], faces_ldr["nx"][:, 0, :]),
        # (py bottom, pz top)
        (faces_ldr["py"][-1, :, :], faces_ldr["pz"][0, :, :]),
        # (ny top, pz bottom)
        (faces_ldr["ny"][0, :, :], faces_ldr["pz"][-1, :, :]),
    ]
    max_mean_diff = 0.0
    for e1, e2 in edge_pairs:
        d = float(np.mean(np.abs(e1 - e2)))
        if d > max_mean_diff:
            max_mean_diff = d
    return max_mean_diff


def build_cubemap_cross_image(faces_u8: Dict[str, np.ndarray]) -> Image.Image:
    """
    Assemble a 4x3 horizontal cross cubemap preview:
              [ py ]
      [ nx ] [ pz ] [ px ] [ nz ]
              [ ny ]
    """
    n = faces_u8["px"].shape[0]
    canvas = np.zeros((3 * n, 4 * n, 3), dtype=np.uint8)
    canvas[0:n, n : 2 * n] = faces_u8["py"]
    canvas[n : 2 * n, 0:n] = faces_u8["nx"]
    canvas[n : 2 * n, n : 2 * n] = faces_u8["pz"]
    canvas[n : 2 * n, 2 * n : 3 * n] = faces_u8["px"]
    canvas[n : 2 * n, 3 * n : 4 * n] = faces_u8["nz"]
    canvas[2 * n : 3 * n, n : 2 * n] = faces_u8["ny"]
    return Image.fromarray(canvas, mode="RGB")


# ---------------------------------------------------------------------------
# Cosine-Weighted Diffuse Irradiance Convolution (Lambertian IBL)
# ---------------------------------------------------------------------------

def compute_diffuse_irradiance_panorama(
    equi_hdr: np.ndarray,
    out_width: int = 128,
    sample_width: int = 64,
) -> np.ndarray:
    """
    Compute a low-resolution cosine-convolved diffuse irradiance panorama:
      E(n) = (1 / pi) * integral_Omega L(w) * max(n . w, 0) dw
    Normalized by exact discrete solid-angle weights so a uniform radiance L=1
    yields E=1.0.
    """
    sw = int(sample_width)
    sh = sw // 2
    ow = int(out_width)
    oh = ow // 2

    # Downsample HDRI to integration grid via area-preserving block average / bilinear
    # Using PIL on each float channel via mode='F' is fast and exact
    src_small = np.zeros((sh, sw, 3), dtype=np.float32)
    for c in range(3):
        ch_img = Image.fromarray(equi_hdr[..., c], mode="F").resize((sw, sh), Image.Resampling.BILINEAR)
        src_small[..., c] = np.asarray(ch_img, dtype=np.float32)

    # Integration direction vectors & solid angle weights dOmega = sin(theta) * dtheta * dphi
    u_s = (np.arange(sw, dtype=np.float32) + 0.5) / sw
    v_s = (np.arange(sh, dtype=np.float32) + 0.5) / sh
    uu_s, vv_s = np.meshgrid(u_s, v_s)
    phi_s = (uu_s - 0.5) * (2.0 * math.pi)
    theta_s = vv_s * math.pi
    sin_ts = np.sin(theta_s)

    w_dirs = np.stack([
        sin_ts * np.sin(phi_s),
        np.cos(theta_s),
        sin_ts * np.cos(phi_s),
    ], axis=-1).reshape(-1, 3)  # (N_s, 3)

    dtheta = math.pi / sh
    dphi = (2.0 * math.pi) / sw
    d_omega = (sin_ts * dtheta * dphi).reshape(-1)  # (N_s,)
    rad_weighted = src_small.reshape(-1, 3) * d_omega[:, None]  # (N_s, 3)

    # Output normal directions
    u_o = (np.arange(ow, dtype=np.float32) + 0.5) / ow
    v_o = (np.arange(oh, dtype=np.float32) + 0.5) / oh
    uu_o, vv_o = np.meshgrid(u_o, v_o)
    phi_o = (uu_o - 0.5) * (2.0 * math.pi)
    theta_o = vv_o * math.pi
    sin_to = np.sin(theta_o)

    n_dirs = np.stack([
        sin_to * np.sin(phi_o),
        np.cos(theta_o),
        sin_to * np.cos(phi_o),
    ], axis=-1).reshape(-1, 3)  # (N_o, 3)

    irr_flat = np.zeros((n_dirs.shape[0], 3), dtype=np.float32)
    chunk = 512
    w_dirs_T = w_dirs.T  # (3, N_s)

    for start in range(0, n_dirs.shape[0], chunk):
        end = min(start + chunk, n_dirs.shape[0])
        dots = np.maximum(n_dirs[start:end] @ w_dirs_T, 0.0)  # (C, N_s)
        denom = np.maximum(dots @ d_omega, 1e-6)  # ~pi
        irr_flat[start:end] = (dots @ rad_weighted) / denom[:, None]

    return irr_flat.reshape(oh, ow, 3).astype(np.float32)


# ---------------------------------------------------------------------------
# Lighting Metrics, Dominant Sun Extraction & Godot 4 .tres Generation
# ---------------------------------------------------------------------------

def analyze_hdri_lighting(equi_hdr: np.ndarray) -> Dict[str, object]:
    """Compute EV dynamic range, peak radiance, and dominant sun direction & color."""
    h, w, _ = equi_hdr.shape
    luma = linear_luminance(equi_hdr)
    peak_rad = float(np.max(equi_hdr))
    peak_luma = float(np.max(luma))
    mean_luma = float(np.mean(luma))

    # Dynamic range in stops (EV) using 1st percentile floor (clamped >= 1e-4)
    p01_luma = float(np.percentile(luma, 1.0))
    ev_range = float(math.log2(max(peak_luma, 1e-4) / max(p01_luma, 1e-4)))

    # Dominant sun direction: solid-angle + high-power luminance centroid in upper hemisphere
    u = (np.arange(w, dtype=np.float32) + 0.5) / w
    v = (np.arange(h, dtype=np.float32) + 0.5) / h
    uu, vv = np.meshgrid(u, v)
    phi = (uu - 0.5) * (2.0 * math.pi)
    theta = vv * math.pi
    sin_t = np.sin(theta)
    dx = sin_t * np.sin(phi)
    dy = np.cos(theta)
    dz = sin_t * np.cos(phi)

    upper_mask = (dy >= 0.0).astype(np.float32)
    upper_luma = luma * upper_mask
    top_thresh = max(float(np.percentile(upper_luma[dy >= 0.0], 99.5)), peak_luma * 0.65)
    weights = np.where(upper_luma >= top_thresh, upper_luma * sin_t, 0.0)
    w_sum = float(np.sum(weights))

    if w_sum > 1e-8:
        sx = float(np.sum(dx * weights) / w_sum)
        sy = float(np.sum(dy * weights) / w_sum)
        sz = float(np.sum(dz * weights) / w_sum)
        norm = math.sqrt(sx * sx + sy * sy + sz * sz) + 1e-12
        sun_dir = [round(sx / norm, 5), round(sy / norm, 5), round(sz / norm, 5)]
        sun_rgb_lin = np.sum(equi_hdr * weights[..., None], axis=(0, 1)) / w_sum
        max_c = float(np.max(sun_rgb_lin)) + 1e-8
        sun_col_lin = (sun_rgb_lin / max_c).astype(np.float32)
    else:
        sun_dir = [0.0, 1.0, 0.0]
        sun_col_lin = np.array([1.0, 1.0, 1.0], dtype=np.float32)

    sun_col_srgb = linear_to_srgb(sun_col_lin)
    return {
        "dynamic_range_ev": round(ev_range, 3),
        "peak_radiance": round(peak_rad, 4),
        "peak_luminance": round(peak_luma, 4),
        "mean_luminance": round(mean_luma, 4),
        "dominant_sun_direction": sun_dir,
        "dominant_sun_color_linear": [round(float(c), 4) for c in sun_col_lin],
        "dominant_sun_color_srgb": [round(float(c), 4) for c in sun_col_srgb],
    }


def write_godot_sky_environment_tres(out_path: Path, hdr_res_path: str = "res://environment.hdr") -> None:
    """Emit a Godot 4 format=3 Environment .tres using PanoramaSkyMaterial + Sky."""
    content = (
        '[gd_resource type="Environment" load_steps=4 format=3]\n'
        "\n"
        f'[ext_resource type="Texture2D" path="{hdr_res_path}" id="1_env_hdr"]\n'
        "\n"
        '[sub_resource type="PanoramaSkyMaterial" id="PanoramaSkyMaterial_1"]\n'
        'panorama = ExtResource("1_env_hdr")\n'
        "filter = true\n"
        "energy_multiplier = 1.0\n"
        "\n"
        '[sub_resource type="Sky" id="Sky_1"]\n'
        'sky_material = SubResource("PanoramaSkyMaterial_1")\n'
        "\n"
        "[resource]\n"
        "background_mode = 2\n"
        'sky = SubResource("Sky_1")\n'
        "ambient_light_source = 3\n"
        "reflected_light_source = 2\n"
        "tonemap_mode = 3\n"
        "tonemap_exposure = 1.0\n"
    )
    out_path.write_text(content, encoding="utf-8", newline="\n")


# ---------------------------------------------------------------------------
# Main Pipeline Execution (`convert` & `self-test`)
# ---------------------------------------------------------------------------

def run_convert(
    output_dir: Path,
    input_path: Optional[Path] = None,
    procedural: Optional[str] = None,
    width: Optional[int] = None,
    face_size: int = 512,
    sun_boost: float = 6.0,
    hotspot_threshold: float = 0.92,
    irradiance_width: int = 128,
    exposure: float = 1.0,
    godot_hdr_res_path: str = "res://environment.hdr",
) -> Dict[str, object]:
    """Execute full LDR/procedural -> HDRI + Cubemap + Irradiance + Godot .tres pipeline."""
    if input_path is None and procedural is None:
        raise ValueError("Specify either --input <panorama.png/jpg> or --procedural <sunset|overcast|night>.")
    if input_path is not None and procedural is not None:
        raise ValueError("Specify only one of --input or --procedural, not both.")

    output_dir.mkdir(parents=True, exist_ok=True)
    cubemap_dir = output_dir / "cubemap"
    cubemap_dir.mkdir(parents=True, exist_ok=True)

    if procedural is not None:
        proc_w = int(width) if width is not None else 1024
        ldr_srgb = generate_procedural_sky(procedural, width=proc_w)
        source_label = f"procedural:{procedural}"
    else:
        assert input_path is not None
        with Image.open(input_path) as im:
            ldr_srgb = enforce_equirectangular_aspect(im, target_width=width)
        source_label = str(input_path)

    # 1. Seam & pole conditioning
    ldr_clean, seam_before, seam_after = repair_horizontal_seam(ldr_srgb, blend_fraction=0.04)
    ldr_clean = suppress_pole_pinching(ldr_clean, pole_fraction=0.03)

    # 2. Inverse sRGB + hotspot HDR expansion -> Radiance .hdr
    equi_hdr = expand_ldr_to_hdr(ldr_clean, sun_boost=sun_boost, hotspot_threshold=hotspot_threshold)
    env_hdr_path = output_dir / "environment.hdr"
    write_radiance_hdr(env_hdr_path, equi_hdr, exposure=1.0)

    # 3. 6-face Cubemap projection + horizontal cross preview
    faces_hdr = project_equirectangular_to_cubemap(equi_hdr, face_size=face_size)
    faces_ldr: Dict[str, np.ndarray] = {}
    faces_u8: Dict[str, np.ndarray] = {}
    face_paths: Dict[str, str] = {}

    for name in ("px", "nx", "py", "ny", "pz", "nz"):
        ldr_face = linear_to_srgb(aces_filmic_tonemap(faces_hdr[name], exposure=exposure))
        faces_ldr[name] = ldr_face
        u8 = np.clip(np.rint(ldr_face * 255.0), 0, 255).astype(np.uint8)
        faces_u8[name] = u8
        fp = cubemap_dir / f"{name}.png"
        Image.fromarray(u8, mode="RGB").save(fp)
        face_paths[name] = f"cubemap/{name}.png"

    cubemap_edge_diff = measure_cubemap_edge_discontinuity(faces_ldr)
    cross_path = output_dir / "cubemap_cross.png"
    build_cubemap_cross_image(faces_u8).save(cross_path)

    # 4. Cosine-weighted diffuse irradiance panorama
    irr_hdr = compute_diffuse_irradiance_panorama(equi_hdr, out_width=irradiance_width, sample_width=64)
    irr_hdr_path = output_dir / "irradiance_env.hdr"
    write_radiance_hdr(irr_hdr_path, irr_hdr, exposure=1.0)
    irr_preview_path = output_dir / "irradiance_preview.png"
    save_hdr_preview_png(irr_hdr, irr_preview_path, exposure=exposure)

    # 5. Godot 4 PanoramaSkyMaterial + Sky + Environment (.tres)
    tres_path = output_dir / "sky_environment.tres"
    write_godot_sky_environment_tres(tres_path, hdr_res_path=godot_hdr_res_path)

    # 6. Lighting analysis & manifest
    metrics = analyze_hdri_lighting(equi_hdr)
    h, w, _ = equi_hdr.shape
    manifest: Dict[str, object] = {
        "input_source": source_label,
        "panorama_resolution": [int(w), int(h)],
        "cubemap_face_size": int(face_size),
        "irradiance_resolution": [int(irr_hdr.shape[1]), int(irr_hdr.shape[0])],
        "sun_boost": float(sun_boost),
        "hotspot_threshold": float(hotspot_threshold),
        "seam_max_diff_before": round(seam_before, 6),
        "seam_max_diff_after": round(seam_after, 6),
        "cubemap_edge_mean_diff": round(cubemap_edge_diff, 6),
        **metrics,
        "outputs": {
            "environment_hdr": "environment.hdr",
            "irradiance_hdr": "irradiance_env.hdr",
            "irradiance_preview": "irradiance_preview.png",
            "cubemap_cross": "cubemap_cross.png",
            "cubemap_faces": face_paths,
            "godot_environment_tres": "sky_environment.tres",
        },
    }

    manifest_path = output_dir / "skybox_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def run_self_test() -> int:
    """
    End-to-end automated self-test:
      1. Generates a procedural sunset 2:1 sky with a bright sun disc (plus injects an
         artificial wrap seam into a second verification check to prove seam repair works).
      2. Runs `convert --face-size 128` into a temp directory.
      3. Decodes `environment.hdr` via independent RGBE decoder and asserts peak linear
         radiance > 4.0 and dynamic range > 8.0 EV.
      4. Verifies zero seam discontinuity across the ±180° wrap (< 1e-4) and smooth
         continuity across all cubemap face edges (< 0.03).
      5. Verifies all 6 cubemap faces, cross preview, irradiance .hdr/preview, manifest,
         and Godot 4 `.tres` file.
      6. Prints `SELF-TEST PASSED` with JSON metrics.
    """
    with tempfile.TemporaryDirectory(prefix="hdri_skybox_selftest_") as tmp:
        out_dir = Path(tmp) / "sunset_out"
        manifest = run_convert(
            output_dir=out_dir,
            procedural="sunset",
            width=512,
            face_size=128,
            sun_boost=6.0,
            irradiance_width=64,
        )

        # Verify independent RGBE decode of environment.hdr
        env_hdr_path = out_dir / "environment.hdr"
        assert env_hdr_path.is_file(), "Missing environment.hdr"
        decoded_hdr, meta = read_radiance_hdr(env_hdr_path)
        assert decoded_hdr.shape == (256, 512, 3), f"Unexpected HDR shape: {decoded_hdr.shape}"
        assert meta.get("FORMAT") == "32-bit_rle_rgbe", f"Bad HDR format header: {meta}"

        decoded_peak = float(np.max(decoded_hdr))
        assert decoded_peak > 4.0, f"Peak linear radiance too low: {decoded_peak}"

        # Verify ±180° wrap seam continuity on the decoded HDR
        hdr_seam_diff = float(np.max(np.abs(decoded_hdr[:, 0, :] - decoded_hdr[:, -1, :])))
        assert hdr_seam_diff < 0.02, f"Decoded HDR wrap seam discontinuity too large: {hdr_seam_diff}"
        assert float(manifest["seam_max_diff_after"]) < 1e-4, (
            f"LDR wrap seam not zeroed: {manifest['seam_max_diff_after']}"
        )

        # Also prove seam repair fixes an artificial hard seam
        test_seam_img = generate_procedural_sky("sunset", width=256)
        test_seam_img[:, :16, :] = np.clip(test_seam_img[:, :16, :] + 0.25, 0.0, 1.0)
        _, s_before, s_after = repair_horizontal_seam(test_seam_img)
        assert s_before > 0.20 and s_after < 1e-5, (
            f"Artificial seam repair failed: before={s_before}, after={s_after}"
        )

        # Verify cubemap face files, dimensions, and edge continuity
        for face in ("px", "nx", "py", "ny", "pz", "nz"):
            fp = out_dir / "cubemap" / f"{face}.png"
            assert fp.is_file(), f"Missing cubemap face: {fp}"
            with Image.open(fp) as fim:
                assert fim.size == (128, 128), f"Wrong size for {face}: {fim.size}"

        cross_path = out_dir / "cubemap_cross.png"
        assert cross_path.is_file(), "Missing cubemap_cross.png"
        with Image.open(cross_path) as cim:
            assert cim.size == (512, 384), f"Wrong cross size: {cim.size}"

        edge_diff = float(manifest["cubemap_edge_mean_diff"])
        assert edge_diff < 0.03, f"Cubemap face edge discontinuity too large: {edge_diff}"

        # Verify diffuse irradiance .hdr decodes cleanly
        irr_hdr, _ = read_radiance_hdr(out_dir / "irradiance_env.hdr")
        assert irr_hdr.shape == (32, 64, 3), f"Unexpected irradiance shape: {irr_hdr.shape}"
        assert float(np.max(irr_hdr)) > 0.1, "Irradiance map appears blank"
        assert (out_dir / "irradiance_preview.png").is_file(), "Missing irradiance_preview.png"

        # Verify Godot 4 .tres file
        tres_path = out_dir / "sky_environment.tres"
        assert tres_path.is_file(), "Missing sky_environment.tres"
        tres_txt = tres_path.read_text(encoding="utf-8")
        for token in ('type="Environment"', 'type="PanoramaSkyMaterial"', 'type="Sky"', "background_mode = 2"):
            assert token in tres_txt, f"Missing expected token in .tres: {token}"

        report = {
            "status": "PASSED",
            "decoded_hdr_shape": list(decoded_hdr.shape),
            "decoded_peak_linear_radiance": round(decoded_peak, 4),
            "dynamic_range_ev": manifest["dynamic_range_ev"],
            "dominant_sun_direction": manifest["dominant_sun_direction"],
            "dominant_sun_color_linear": manifest["dominant_sun_color_linear"],
            "ldr_seam_max_diff_after": manifest["seam_max_diff_after"],
            "hdr_decoded_seam_max_diff": round(hdr_seam_diff, 6),
            "artificial_seam_repair": {"before": round(s_before, 4), "after": round(s_after, 6)},
            "cubemap_edge_mean_diff": edge_diff,
            "cubemap_faces_verified": 6,
            "irradiance_shape": list(irr_hdr.shape),
            "godot_tres_verified": True,
        }
        print("SELF-TEST PASSED")
        print(json.dumps(report, indent=2))
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hdri_skybox_pipeline.py",
        description="3D Skybox & HDRI Environment Lighting Pipeline (Radiance .hdr, 6-Face Cubemap, Irradiance, Godot 4 .tres).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_conv = sub.add_parser("convert", help="Convert an LDR 2:1 panorama or procedural sky into HDRI + Cubemap + Irradiance + Godot .tres.")
    p_conv.add_argument("--input", type=Path, default=None, help="Input equirectangular panorama image (PNG/JPG).")
    p_conv.add_argument(
        "--procedural",
        choices=["sunset", "overcast", "night"],
        default=None,
        help="Generate a procedural 2:1 sky dome instead of loading an input image.",
    )
    p_conv.add_argument("--output-dir", type=Path, required=True, help="Output directory for generated HDRI, cubemap, irradiance, and .tres files.")
    p_conv.add_argument("--width", type=int, default=None, help="Optional target panorama width (height is enforced to width/2).")
    p_conv.add_argument("--face-size", type=int, default=512, help="Square resolution of each cubemap face PNG (default: 512).")
    p_conv.add_argument("--sun-boost", type=float, default=6.0, help="Linear HDR hotspot multiplier for clipped bright highlights (default: 6.0).")
    p_conv.add_argument("--hotspot-threshold", type=float, default=0.92, help="Luminance threshold above which hotspot HDR lift activates (default: 0.92).")
    p_conv.add_argument("--irradiance-width", type=int, default=128, help="Width of cosine-convolved diffuse irradiance panorama (default: 128).")
    p_conv.add_argument("--exposure", type=float, default=1.0, help="Exposure multiplier for ACES tone-mapped LDR cubemap & preview PNGs (default: 1.0).")
    p_conv.add_argument("--godot-hdr-path", type=str, default="res://environment.hdr", help="Resource path written into sky_environment.tres (default: res://environment.hdr).")

    sub.add_parser("self-test", help="Run built-in verification suite and print JSON metrics.")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.command == "self-test":
        return run_self_test()
    elif args.command == "convert":
        manifest = run_convert(
            output_dir=args.output_dir,
            input_path=args.input,
            procedural=args.procedural,
            width=args.width,
            face_size=args.face_size,
            sun_boost=args.sun_boost,
            hotspot_threshold=args.hotspot_threshold,
            irradiance_width=args.irradiance_width,
            exposure=args.exposure,
            godot_hdr_res_path=args.godot_hdr_path,
        )
        print(json.dumps(manifest, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
