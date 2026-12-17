#!/usr/bin/env python3
"""
Single-Image 3D PBR Material Extractor & Channel Packer.

Converts a single AI-generated diffuse/surface image into a complete, tileable
3D PBR material set:
  - albedo.png      (frequency-separated de-lit sRGB base color)
  - normal.png      (multi-scale Scharr tangent-space normal, OpenGL +Y or DirectX -Y)
  - height.png      (multi-scale normalized displacement/height map)
  - roughness.png   (microfacet roughness derived from local variance + cavity)
  - metallic.png    (preset-tuned or auto-detected metallic mask)
  - ao.png          (multi-scale cavity-based ambient occlusion)
  - orm.png         (glTF 2.0 / Godot / Unreal packed linear map: R=AO, G=Roughness, B=Metallic)
  - unity_mask.png  (optional Unity HDRP/URP MaskMap: R=Metallic, G=AO, B=Detail, A=Smoothness)
  - material.tres   (optional Godot 4 StandardMaterial3D resource stub)
"""

import argparse
import json
import math
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from scipy import ndimage


@dataclass(frozen=True)
class MaterialPreset:
    name: str
    normal_strength: float
    roughness_range: Tuple[float, float]
    metallic_mode: str  # "dielectric", "metallic", "auto"
    metallic_base: float
    metallic_max: float
    ao_strength: float
    delight_strength: float
    height_scales: Tuple[float, float, float]


PRESETS: Dict[str, MaterialPreset] = {
    "auto": MaterialPreset(
        name="auto",
        normal_strength=1.1,
        roughness_range=(0.25, 0.90),
        metallic_mode="auto",
        metallic_base=0.0,
        metallic_max=1.0,
        ao_strength=0.75,
        delight_strength=0.75,
        height_scales=(1.0, 3.5, 10.0),
    ),
    "stone": MaterialPreset(
        name="stone",
        normal_strength=1.4,
        roughness_range=(0.55, 0.95),
        metallic_mode="dielectric",
        metallic_base=0.0,
        metallic_max=0.04,
        ao_strength=0.85,
        delight_strength=0.75,
        height_scales=(1.0, 4.0, 12.0),
    ),
    "metal": MaterialPreset(
        name="metal",
        normal_strength=0.9,
        roughness_range=(0.15, 0.55),
        metallic_mode="metallic",
        metallic_base=0.85,
        metallic_max=1.0,
        ao_strength=0.65,
        delight_strength=0.65,
        height_scales=(1.0, 3.0, 8.0),
    ),
    "wood": MaterialPreset(
        name="wood",
        normal_strength=0.85,
        roughness_range=(0.45, 0.85),
        metallic_mode="dielectric",
        metallic_base=0.0,
        metallic_max=0.0,
        ao_strength=0.70,
        delight_strength=0.70,
        height_scales=(1.0, 3.0, 10.0),
    ),
    "fabric": MaterialPreset(
        name="fabric",
        normal_strength=0.45,
        roughness_range=(0.70, 0.98),
        metallic_mode="dielectric",
        metallic_base=0.0,
        metallic_max=0.0,
        ao_strength=0.60,
        delight_strength=0.70,
        height_scales=(0.8, 2.0, 6.0),
    ),
}

SUPPORTED_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".tga", ".bmp"}

SCHARR_X = np.array(
    [[-3.0, 0.0, 3.0], [-10.0, 0.0, 10.0], [-3.0, 0.0, 3.0]], dtype=np.float32
) / 32.0
SCHARR_Y = np.array(
    [[-3.0, -10.0, -3.0], [0.0, 0.0, 0.0], [3.0, 10.0, 3.0]], dtype=np.float32
) / 32.0


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(
        np.float32
    )


def linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(
        c <= 0.0031308, c * 12.92, 1.055 * (c ** (1.0 / 2.4)) - 0.055
    ).astype(np.float32)


def rgb_luminance(rgb: np.ndarray) -> np.ndarray:
    return (
        0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    ).astype(np.float32)


def rgb_saturation(rgb: np.ndarray) -> np.ndarray:
    c_max = np.max(rgb, axis=-1)
    c_min = np.min(rgb, axis=-1)
    return np.where(c_max > 1e-5, (c_max - c_min) / (c_max + 1e-5), 0.0).astype(
        np.float32
    )


def robust_normalize(arr: np.ndarray, low_p: float = 1.0, high_p: float = 99.0) -> np.ndarray:
    lo = float(np.percentile(arr, low_p))
    hi = float(np.percentile(arr, high_p))
    if hi - lo < 1e-6:
        return np.full_like(arr, 0.5, dtype=np.float32)
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def to_uint8(arr: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)


def delight_albedo(
    rgb_srgb: np.ndarray,
    strength: float,
    pad_mode: str,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """
    Remove low-frequency baked directional illumination via log-luminance
    frequency separation while preserving hue/chromaticity.
    Returns (albedo_srgb, albedo_linear, metrics).
    """
    h, w, _ = rgb_srgb.shape
    rgb_lin = srgb_to_linear(rgb_srgb)
    lum = rgb_luminance(rgb_lin)

    eps = 1e-3
    sigma = max(12.0, min(h, w) * 0.12)
    log_lum = np.log(lum + eps)
    illum_log = ndimage.gaussian_filter(log_lum, sigma=sigma, mode=pad_mode)
    mean_log = float(np.mean(illum_log))

    # Measure input low-frequency illumination variance
    lum_lf_in = ndimage.gaussian_filter(lum, sigma=sigma, mode=pad_mode)
    lf_var_in = float(np.var(lum_lf_in))

    # Multiplicative illumination correction in log space
    strength = float(np.clip(strength, 0.0, 1.0))
    log_delit = log_lum - strength * (illum_log - mean_log)
    lum_delit = np.maximum(np.exp(log_delit) - eps, 0.0)

    gain = np.clip(lum_delit / (lum + 1e-4), 0.35, 2.6).astype(np.float32)
    albedo_lin = np.clip(rgb_lin * gain[..., None], 0.0, 1.0)

    # Gentle physical shadow floor (avoid unphysical pure-black albedo)
    albedo_lin = np.clip(albedo_lin * 0.96 + 0.02, 0.0, 1.0).astype(np.float32)
    albedo_srgb = linear_to_srgb(albedo_lin)

    lum_out = rgb_luminance(albedo_lin)
    lum_lf_out = ndimage.gaussian_filter(lum_out, sigma=sigma, mode=pad_mode)
    lf_var_out = float(np.var(lum_lf_out))
    reduction_pct = (
        100.0 * (1.0 - lf_var_out / lf_var_in) if lf_var_in > 1e-9 else 0.0
    )

    metrics = {
        "lf_lum_var_in": round(lf_var_in, 6),
        "lf_lum_var_out": round(lf_var_out, 6),
        "delight_variance_reduction_pct": round(reduction_pct, 2),
    }
    return albedo_srgb, albedo_lin, metrics


def estimate_height(
    albedo_lin: np.ndarray,
    scales: Tuple[float, float, float],
    pad_mode: str,
    invert: bool = False,
) -> np.ndarray:
    """Multi-scale height estimation from de-lit linear luminance."""
    lum = rgb_luminance(albedo_lin)
    s_fine, s_med, s_coarse = scales

    h_fine = ndimage.gaussian_filter(lum, sigma=s_fine, mode=pad_mode)
    h_med = ndimage.gaussian_filter(lum, sigma=s_med, mode=pad_mode)
    h_coarse = ndimage.gaussian_filter(lum, sigma=s_coarse, mode=pad_mode)

    # Combine detail + medium + macro structure
    detail = lum - h_med
    height = 0.25 * (h_fine + 0.5 * detail) + 0.45 * h_med + 0.30 * h_coarse
    height = robust_normalize(height, 1.0, 99.0)
    if invert:
        height = 1.0 - height
    return height.astype(np.float32)


def generate_normal(
    height: np.ndarray,
    strength: float,
    normal_format: str,
    pad_mode: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Multi-scale Scharr tangent-space normal map.
    normal_format: 'opengl' (+Y up: Godot/Unity/glTF) or 'directx' (-Y up: Unreal).
    Returns (normal_encoded_0_1 [H,W,3], normal_vectors_-1_1 [H,W,3]).
    """
    h_med = ndimage.gaussian_filter(height, sigma=2.0, mode=pad_mode)
    h_coarse = ndimage.gaussian_filter(height, sigma=6.0, mode=pad_mode)

    dx = (
        0.50 * ndimage.convolve(height, SCHARR_X, mode=pad_mode)
        + 0.35 * ndimage.convolve(h_med, SCHARR_X, mode=pad_mode)
        + 0.15 * ndimage.convolve(h_coarse, SCHARR_X, mode=pad_mode)
    )
    dy = (
        0.50 * ndimage.convolve(height, SCHARR_Y, mode=pad_mode)
        + 0.35 * ndimage.convolve(h_med, SCHARR_Y, mode=pad_mode)
        + 0.15 * ndimage.convolve(h_coarse, SCHARR_Y, mode=pad_mode)
    )

    # Scale gradients by strength (scaled by a practical factor for [0,1] height)
    scale = float(strength) * 6.0
    nx = -dx * scale
    if normal_format == "directx":
        ny = -dy * scale
    else:
        ny = dy * scale
    nz = np.ones_like(height, dtype=np.float32)

    norm = np.sqrt(nx * nx + ny * ny + nz * nz)
    norm = np.maximum(norm, 1e-6)
    nx /= norm
    ny /= norm
    nz /= norm

    vec = np.stack([nx, ny, nz], axis=-1).astype(np.float32)
    encoded = np.clip(vec * 0.5 + 0.5, 0.0, 1.0).astype(np.float32)
    return encoded, vec


def estimate_ao(
    height: np.ndarray,
    normal_vec: np.ndarray,
    ao_strength: float,
    pad_mode: str,
) -> np.ndarray:
    """Multi-scale cavity-based Ambient Occlusion."""
    h, w = height.shape
    scale_factor = max(1.0, min(h, w) / 512.0)
    radii = (2.5 * scale_factor, 7.0 * scale_factor, 18.0 * scale_factor)
    weights = (0.50, 0.35, 0.15)

    cavity = np.zeros_like(height, dtype=np.float32)
    for r, wt in zip(radii, weights):
        local_mean = ndimage.gaussian_filter(height, sigma=r, mode=pad_mode)
        cavity += wt * np.maximum(0.0, local_mean - height)

    # Normalize cavity relative to typical depth
    cavity_norm = np.clip(cavity * 3.5, 0.0, 1.0)
    slope_occ = np.clip(1.0 - normal_vec[..., 2], 0.0, 1.0)
    ao = 1.0 - float(ao_strength) * (0.80 * cavity_norm + 0.20 * slope_occ)
    return np.clip(ao, 0.12, 1.0).astype(np.float32)


def estimate_metallic(
    albedo_srgb: np.ndarray,
    height: np.ndarray,
    ao: np.ndarray,
    preset: MaterialPreset,
    pad_mode: str,
) -> np.ndarray:
    """Estimate metallic mask according to preset or auto dielectric/metal heuristics."""
    lum = rgb_luminance(albedo_srgb)
    sat = rgb_saturation(albedo_srgb)

    if preset.metallic_mode == "dielectric":
        if preset.metallic_max <= 0.0:
            return np.zeros_like(lum, dtype=np.float32)
        return np.clip(lum * preset.metallic_max, 0.0, preset.metallic_max).astype(
            np.float32
        )

    # Local smoothness proxy (metals are often smoother & brighter with lower saturation,
    # unless tinted gold/copper)
    local_mean = ndimage.gaussian_filter(lum, sigma=2.5, mode=pad_mode)
    local_var = ndimage.gaussian_filter((lum - local_mean) ** 2, sigma=2.5, mode=pad_mode)
    smoothness = 1.0 - robust_normalize(np.sqrt(np.maximum(local_var, 0.0)), 5.0, 95.0)

    if preset.metallic_mode == "metallic":
        # High metallic overall, slightly reduced in dark/saturated rust crevices
        oxidized = np.clip(sat * (1.0 - lum), 0.0, 1.0)
        met = preset.metallic_base + (preset.metallic_max - preset.metallic_base) * (
            0.6 * ao + 0.4 * smoothness
        ) - 0.55 * oxidized
        return np.clip(met, 0.0, 1.0).astype(np.float32)

    # Auto / mixed material detection:
    # Metallic patches typically have higher reflectance, lower saturation, and smoother finish
    achromatic_score = np.clip((0.35 - sat) / 0.35, 0.0, 1.0)
    bright_score = np.clip((lum - 0.48) / 0.30, 0.0, 1.0)
    raw_score = achromatic_score * bright_score * (0.55 + 0.45 * smoothness)
    # Soft S-curve threshold so dielectric stays near 0 and metal patches approach 0.85-1.0
    metallic = 1.0 / (1.0 + np.exp(-12.0 * (raw_score - 0.32)))
    metallic = np.where(metallic < 0.05, 0.0, metallic)
    return np.clip(metallic, 0.0, 1.0).astype(np.float32)


def estimate_roughness(
    albedo_lin: np.ndarray,
    height: np.ndarray,
    ao: np.ndarray,
    metallic: np.ndarray,
    preset: MaterialPreset,
    pad_mode: str,
) -> np.ndarray:
    """
    Microfacet roughness from local high-frequency surface variance and crevices.
    Crevices/cavities trap dust/moisture (rougher); polished ridges and metallic
    patches are smoother.
    """
    lum = rgb_luminance(albedo_lin)
    blur_s = ndimage.gaussian_filter(lum, sigma=2.0, mode=pad_mode)
    local_std = np.sqrt(
        np.maximum(
            ndimage.gaussian_filter((lum - blur_s) ** 2, sigma=3.0, mode=pad_mode),
            0.0,
        )
    )
    hf_energy = robust_normalize(local_std, 2.0, 98.0)

    # Cavities (low AO) & low height are rougher; high-frequency micro-detail is rougher
    raw_rough = 0.50 * hf_energy + 0.35 * (1.0 - ao) + 0.15 * (1.0 - height)
    raw_rough = robust_normalize(raw_rough, 2.0, 98.0)

    r_min, r_max = preset.roughness_range
    rough = r_min + raw_rough * (r_max - r_min)

    # Smooth metallic regions slightly in mixed/auto mode
    if preset.metallic_mode == "auto":
        rough = rough * (1.0 - 0.45 * metallic) + 0.18 * metallic

    return np.clip(rough, 0.04, 1.0).astype(np.float32)


def pack_orm(ao: np.ndarray, roughness: np.ndarray, metallic: np.ndarray) -> np.ndarray:
    """Pack glTF 2.0 / Godot / Unreal ORM texture: R=AO, G=Roughness, B=Metallic."""
    return np.stack([to_uint8(ao), to_uint8(roughness), to_uint8(metallic)], axis=-1)


def pack_unity_mask(
    metallic: np.ndarray, ao: np.ndarray, roughness: np.ndarray
) -> np.ndarray:
    """Pack Unity HDRP/URP MaskMap: R=Metallic, G=AO, B=Detail(0.5), A=Smoothness."""
    detail = np.full(ao.shape, 128, dtype=np.uint8)
    smoothness = (255 - to_uint8(roughness)).astype(np.uint8)
    return np.stack([to_uint8(metallic), to_uint8(ao), detail, smoothness], axis=-1)


def write_godot_tres(output_dir: Path, material_name: str, use_orm: bool = True) -> Path:
    """Write a Godot 4 StandardMaterial3D (or ORMMaterial3D) .tres stub."""
    tres_path = output_dir / "material.tres"
    if use_orm:
        content = f"""[gd_resource type="ORMMaterial3D" load_steps=4 format=3]

[ext_resource type="Texture2D" path="albedo.png" id="1_albedo"]
[ext_resource type="Texture2D" path="orm.png" id="2_orm"]
[ext_resource type="Texture2D" path="normal.png" id="3_normal"]

[resource]
resource_name = "{material_name}"
albedo_texture = ExtResource("1_albedo")
orm_texture = ExtResource("2_orm")
normal_enabled = true
normal_scale = 1.0
normal_texture = ExtResource("3_normal")
"""
    else:
        content = f"""[gd_resource type="StandardMaterial3D" load_steps=7 format=3]

[ext_resource type="Texture2D" path="albedo.png" id="1_albedo"]
[ext_resource type="Texture2D" path="metallic.png" id="2_metallic"]
[ext_resource type="Texture2D" path="roughness.png" id="3_roughness"]
[ext_resource type="Texture2D" path="normal.png" id="4_normal"]
[ext_resource type="Texture2D" path="ao.png" id="5_ao"]
[ext_resource type="Texture2D" path="height.png" id="6_height"]

[resource]
resource_name = "{material_name}"
albedo_texture = ExtResource("1_albedo")
metallic = 1.0
metallic_texture = ExtResource("2_metallic")
roughness_texture = ExtResource("3_roughness")
normal_enabled = true
normal_texture = ExtResource("4_normal")
ao_enabled = true
ao_texture = ExtResource("5_ao")
heightmap_enabled = true
heightmap_scale = 5.0
heightmap_texture = ExtResource("6_height")
"""
    tres_path.write_text(content, encoding="utf-8")
    return tres_path


def extract_pbr(
    input_path: Path,
    output_dir: Path,
    preset_name: str = "auto",
    normal_format: str = "opengl",
    normal_strength: Optional[float] = None,
    delight_strength: Optional[float] = None,
    ao_strength: Optional[float] = None,
    invert_height: bool = False,
    seamless: bool = True,
    unity_mask: bool = False,
    godot_tres: bool = False,
) -> Dict:
    preset = PRESETS[preset_name]
    pad_mode = "wrap" if seamless else "reflect"

    n_strength = (
        preset.normal_strength if normal_strength is None else float(normal_strength)
    )
    d_strength = (
        preset.delight_strength if delight_strength is None else float(delight_strength)
    )
    a_strength = preset.ao_strength if ao_strength is None else float(ao_strength)

    img = Image.open(input_path).convert("RGB")
    rgb_srgb = np.asarray(img, dtype=np.float32) / 255.0

    albedo_srgb, albedo_lin, delight_metrics = delight_albedo(
        rgb_srgb, strength=d_strength, pad_mode=pad_mode
    )
    height = estimate_height(
        albedo_lin, scales=preset.height_scales, pad_mode=pad_mode, invert=invert_height
    )
    normal_enc, normal_vec = generate_normal(
        height, strength=n_strength, normal_format=normal_format, pad_mode=pad_mode
    )
    ao = estimate_ao(height, normal_vec, ao_strength=a_strength, pad_mode=pad_mode)
    metallic = estimate_metallic(
        albedo_srgb, height, ao, preset=preset, pad_mode=pad_mode
    )
    roughness = estimate_roughness(
        albedo_lin, height, ao, metallic, preset=preset, pad_mode=pad_mode
    )

    orm_u8 = pack_orm(ao, roughness, metallic)

    output_dir.mkdir(parents=True, exist_ok=True)
    saved_files: List[str] = []

    def _save_rgb(name: str, arr_u8: np.ndarray) -> None:
        p = output_dir / name
        Image.fromarray(arr_u8, mode="RGB").save(p)
        saved_files.append(str(p))

    def _save_gray(name: str, arr_f: np.ndarray) -> None:
        p = output_dir / name
        Image.fromarray(to_uint8(arr_f), mode="L").save(p)
        saved_files.append(str(p))

    _save_rgb("albedo.png", to_uint8(albedo_srgb))
    _save_rgb("normal.png", to_uint8(normal_enc))
    _save_gray("height.png", height)
    _save_gray("roughness.png", roughness)
    _save_gray("metallic.png", metallic)
    _save_gray("ao.png", ao)
    _save_rgb("orm.png", orm_u8)

    if unity_mask:
        mask_u8 = pack_unity_mask(metallic, ao, roughness)
        p = output_dir / "unity_mask.png"
        Image.fromarray(mask_u8, mode="RGBA").save(p)
        saved_files.append(str(p))

    if godot_tres:
        tres_p = write_godot_tres(output_dir, input_path.stem, use_orm=True)
        saved_files.append(str(tres_p))

    # Normal quality stats
    norms = np.linalg.norm(normal_vec, axis=-1)
    result = {
        "input": str(input_path),
        "output_dir": str(output_dir),
        "resolution": [int(rgb_srgb.shape[1]), int(rgb_srgb.shape[0])],
        "preset": preset_name,
        "normal_format": normal_format,
        "seamless": seamless,
        "metrics": {
            **delight_metrics,
            "normal_mean_length": round(float(np.mean(norms)), 6),
            "normal_max_length_err": round(float(np.max(np.abs(norms - 1.0))), 6),
            "normal_min_z": round(float(np.min(normal_vec[..., 2])), 6),
            "ao_mean": round(float(np.mean(ao)), 4),
            "roughness_mean": round(float(np.mean(roughness)), 4),
            "metallic_mean": round(float(np.mean(metallic)), 4),
        },
        "files": saved_files,
    }
    return result


def synthesize_test_texture(size: int = 256) -> Tuple[np.ndarray, np.ndarray]:
    """
    Synthesize a tileable lit surface texture with:
      1. Strong uneven low-frequency directional illumination
      2. Multi-scale surface bumps & crevices
      3. Bright low-saturation metallic patches embedded in warm stone
    Returns (srgb_uint8 [H,W,3], metallic_gt_mask [H,W] bool).
    """
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    u = 2.0 * math.pi * x / size
    v = 2.0 * math.pi * y / size

    # Tileable multi-scale bumps
    bumps = (
        0.50
        + 0.22 * np.sin(4.0 * u) * np.cos(4.0 * v)
        + 0.12 * np.sin(8.0 * u + 1.1) * np.sin(8.0 * v - 0.5)
        + 0.08 * np.cos(16.0 * u - 0.7) * np.cos(16.0 * v + 0.4)
    )
    rng = np.random.default_rng(42)
    grain = ndimage.gaussian_filter(
        rng.normal(0.0, 0.04, (size, size)).astype(np.float32), sigma=1.0, mode="wrap"
    )
    bumps = np.clip(bumps + grain, 0.05, 0.95)

    # Base warm dielectric stone albedo (linear)
    base_r = 0.28 + 0.14 * bumps
    base_g = 0.20 + 0.10 * bumps
    base_b = 0.14 + 0.07 * bumps
    albedo_lin = np.stack([base_r, base_g, base_b], axis=-1)

    # Metallic steel rivets/plates (bright, low saturation, smooth)
    dist1 = np.hypot((x - size * 0.30), (y - size * 0.35))
    dist2 = np.hypot((x - size * 0.72), (y - size * 0.68))
    metal_mask = (dist1 < size * 0.11) | (dist2 < size * 0.10)
    albedo_lin[metal_mask] = np.array([0.74, 0.75, 0.77], dtype=np.float32)

    # Apply strong uneven directional illumination (periodic so tileable)
    illumination = 0.72 + 0.42 * np.sin(u + 0.4) * np.cos(v - 0.3) + 0.18 * np.cos(u)
    illumination = np.clip(illumination, 0.25, 1.45).astype(np.float32)

    lit_lin = np.clip(albedo_lin * illumination[..., None], 0.0, 1.0)
    lit_srgb = to_uint8(linear_to_srgb(lit_lin))
    return lit_srgb, metal_mask


def run_self_test() -> int:
    with tempfile.TemporaryDirectory(prefix="pbr_selftest_") as tmp:
        tmp_path = Path(tmp)
        src_path = tmp_path / "synthetic_lit_material.png"
        out_gl = tmp_path / "out_opengl"
        out_dx = tmp_path / "out_directx"

        synth_u8, metal_gt = synthesize_test_texture(256)
        Image.fromarray(synth_u8, mode="RGB").save(src_path)

        res_gl = extract_pbr(
            src_path,
            out_gl,
            preset_name="auto",
            normal_format="opengl",
            delight_strength=0.85,
            seamless=True,
            unity_mask=True,
            godot_tres=True,
        )
        res_dx = extract_pbr(
            src_path,
            out_dx,
            preset_name="auto",
            normal_format="directx",
            delight_strength=0.85,
            seamless=True,
        )

        # Load generated maps for strict verification
        ao_u8 = np.asarray(Image.open(out_gl / "ao.png"))
        rough_u8 = np.asarray(Image.open(out_gl / "roughness.png"))
        metal_u8 = np.asarray(Image.open(out_gl / "metallic.png"))
        orm_u8 = np.asarray(Image.open(out_gl / "orm.png"))
        mask_u8 = np.asarray(Image.open(out_gl / "unity_mask.png"))
        norm_gl_u8 = np.asarray(Image.open(out_gl / "normal.png"), dtype=np.float32)
        norm_dx_u8 = np.asarray(Image.open(out_dx / "normal.png"), dtype=np.float32)

        # Decode quantized normal map and verify unit length & Z > 0
        n_dec = (norm_gl_u8 / 255.0) * 2.0 - 1.0
        n_len = np.linalg.norm(n_dec, axis=-1)
        mean_len_err = float(np.mean(np.abs(n_len - 1.0)))
        min_z = float(np.min(n_dec[..., 2]))

        # Verify OpenGL vs DirectX green channel inversion
        y_flip_err = float(np.mean(np.abs((norm_gl_u8[..., 1] + norm_dx_u8[..., 1]) - 255.0)))

        # Verify ORM packing exactness
        orm_exact = bool(
            np.array_equal(orm_u8[..., 0], ao_u8)
            and np.array_equal(orm_u8[..., 1], rough_u8)
            and np.array_equal(orm_u8[..., 2], metal_u8)
        )

        # Verify Unity MaskMap packing exactness
        unity_exact = bool(
            np.array_equal(mask_u8[..., 0], metal_u8)
            and np.array_equal(mask_u8[..., 1], ao_u8)
            and np.array_equal(mask_u8[..., 3], (255 - rough_u8).astype(np.uint8))
        )

        # Verify metallic patch separation
        metal_on_patches = float(np.mean(metal_u8[metal_gt]) / 255.0)
        metal_on_stone = float(np.mean(metal_u8[~metal_gt]) / 255.0)

        # Verify required files exist
        expected_files = [
            "albedo.png",
            "normal.png",
            "height.png",
            "roughness.png",
            "metallic.png",
            "ao.png",
            "orm.png",
            "unity_mask.png",
            "material.tres",
        ]
        all_files_exist = all((out_gl / f).is_file() for f in expected_files)

        delight_red = res_gl["metrics"]["delight_variance_reduction_pct"]

        checks = {
            "all_files_exist": all_files_exist,
            "delight_variance_reduced": delight_red > 50.0,
            "normal_unit_length_ok": mean_len_err < 0.02,
            "normal_z_positive": min_z > 0.0,
            "opengl_directx_y_flip_ok": y_flip_err <= 1.5,
            "orm_channel_integrity": orm_exact,
            "unity_mask_integrity": unity_exact,
            "metallic_patch_separation": metal_on_patches > (metal_on_stone + 0.35),
        }

        report = {
            "status": "PASSED" if all(checks.values()) else "FAILED",
            "checks": checks,
            "metrics": {
                "lf_lum_var_in": res_gl["metrics"]["lf_lum_var_in"],
                "lf_lum_var_out": res_gl["metrics"]["lf_lum_var_out"],
                "delight_variance_reduction_pct": delight_red,
                "normal_quantized_mean_len_err": round(mean_len_err, 6),
                "normal_quantized_min_z": round(min_z, 6),
                "opengl_vs_directx_y_sum_err": round(y_flip_err, 4),
                "metallic_mean_on_patches": round(metal_on_patches, 4),
                "metallic_mean_on_dielectric": round(metal_on_stone, 4),
                "ao_mean": res_gl["metrics"]["ao_mean"],
                "roughness_mean": res_gl["metrics"]["roughness_mean"],
            },
        }
        print(json.dumps(report, indent=2))
        if all(checks.values()):
            print("SELF-TEST PASSED")
            return 0
        print("SELF-TEST FAILED", file=sys.stderr)
        return 1


def add_common_extract_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--preset",
        choices=sorted(PRESETS.keys()),
        default="auto",
        help="Material preset tuning roughness, normal strength, AO, and metallic heuristics.",
    )
    parser.add_argument(
        "--normal-format",
        choices=["opengl", "directx"],
        default="opengl",
        help="Tangent-space normal Y convention: opengl (+Y, Godot/Unity/glTF) or directx (-Y, Unreal).",
    )
    parser.add_argument(
        "--normal-strength",
        type=float,
        default=None,
        help="Override normal map relief strength.",
    )
    parser.add_argument(
        "--delight-strength",
        type=float,
        default=None,
        help="Override frequency-separation de-lighting strength [0.0-1.0].",
    )
    parser.add_argument(
        "--ao-strength",
        type=float,
        default=None,
        help="Override cavity ambient occlusion strength [0.0-1.5].",
    )
    parser.add_argument(
        "--invert-height",
        action="store_true",
        help="Invert height map (useful for white grout / recessed bright lines).",
    )
    parser.add_argument(
        "--no-seamless",
        action="store_true",
        help="Disable periodic wrap filtering (use reflect padding for non-tileable textures).",
    )
    parser.add_argument(
        "--unity-mask",
        action="store_true",
        help="Export Unity HDRP/URP MaskMap RGBA (R=Metallic, G=AO, B=Detail, A=Smoothness).",
    )
    parser.add_argument(
        "--godot-tres",
        action="store_true",
        help="Export Godot 4 ORMMaterial3D .tres resource stub.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print JSON metrics output.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pbr_extractor.py",
        description="Single-Image 3D PBR Material Extractor & Engine Channel Packer.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ext = sub.add_parser("extract", help="Extract PBR maps from a single image.")
    p_ext.add_argument("input", type=Path, help="Input surface texture image.")
    p_ext.add_argument("-o", "--output", type=Path, required=True, help="Output directory.")
    add_common_extract_args(p_ext)

    p_batch = sub.add_parser("batch", help="Batch-extract PBR maps for a folder of images.")
    p_batch.add_argument("input_dir", type=Path, help="Input directory of surface images.")
    p_batch.add_argument("-o", "--output", type=Path, required=True, help="Output root directory.")
    add_common_extract_args(p_batch)

    sub.add_parser("self-test", help="Run synthetic end-to-end verification suite.")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "self-test":
        return run_self_test()

    if args.command == "extract":
        if not args.input.is_file():
            print(f"Error: input file not found: {args.input}", file=sys.stderr)
            return 2
        res = extract_pbr(
            input_path=args.input,
            output_dir=args.output,
            preset_name=args.preset,
            normal_format=args.normal_format,
            normal_strength=args.normal_strength,
            delight_strength=args.delight_strength,
            ao_strength=args.ao_strength,
            invert_height=args.invert_height,
            seamless=not args.no_seamless,
            unity_mask=args.unity_mask,
            godot_tres=args.godot_tres,
        )
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(
                f"Extracted {len(res['files'])} files to {res['output_dir']} "
                f"(preset={res['preset']}, normal={res['normal_format']}, "
                f"delight_var_reduction={res['metrics']['delight_variance_reduction_pct']}%)"
            )
        return 0

    if args.command == "batch":
        if not args.input_dir.is_dir():
            print(f"Error: input directory not found: {args.input_dir}", file=sys.stderr)
            return 2
        images = sorted(
            p for p in args.input_dir.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS
        )
        results = []
        for img_path in images:
            res = extract_pbr(
                input_path=img_path,
                output_dir=args.output / img_path.stem,
                preset_name=args.preset,
                normal_format=args.normal_format,
                normal_strength=args.normal_strength,
                delight_strength=args.delight_strength,
                ao_strength=args.ao_strength,
                invert_height=args.invert_height,
                seamless=not args.no_seamless,
                unity_mask=args.unity_mask,
                godot_tres=args.godot_tres,
            )
            results.append(res)
        summary = {"count": len(results), "materials": results}
        if args.json:
            print(json.dumps(summary, indent=2))
        else:
            print(f"Batch extracted {len(results)} materials into {args.output}")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
