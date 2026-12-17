#!/usr/bin/env python3
"""
Production-grade 3D terrain heightmap, hydraulic/thermal erosion, and 4-channel
RGBA splatmap generator for Unity Terrain, Unreal Engine Landscape, and Godot 4 Terrain3D.

Dependencies: Python 3.10+, numpy, scipy, Pillow.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, laplace, zoom


ENGINE_DEFAULT_SIZES: Dict[str, int] = {
    "unity": 513,
    "godot": 513,
    "unreal": 505,
}

ENGINE_RECOMMENDED_SIZES: Dict[str, Tuple[int, ...]] = {
    "unity": (33, 65, 129, 257, 513, 1025, 2049, 4097),
    "godot": (129, 257, 513, 1025, 2049, 4097),
    "unreal": (127, 253, 505, 1009, 2017, 4033, 8129),
}


# ---------------------------------------------------------------------------
# Procedural Noise & Terrain Seeds
# ---------------------------------------------------------------------------

def _fade(t: np.ndarray) -> np.ndarray:
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def _value_noise_2d(
    size: int,
    grid_res: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Deterministic smooth 2D gradient/value noise in [0, 1] via quintic interpolation."""
    grid = rng.random((grid_res + 1, grid_res + 1), dtype=np.float64)
    coords = np.linspace(0.0, float(grid_res), size, endpoint=False)
    x0 = np.floor(coords).astype(np.int32)
    fx = _fade(coords - x0)

    y0 = x0[:, None]
    fy = fx[:, None]
    x0_2d = x0[None, :]
    fx_2d = fx[None, :]

    c00 = grid[y0, x0_2d]
    c10 = grid[y0, x0_2d + 1]
    c01 = grid[y0 + 1, x0_2d]
    c11 = grid[y0 + 1, x0_2d + 1]

    nx0 = c00 * (1.0 - fx_2d) + c10 * fx_2d
    nx1 = c01 * (1.0 - fx_2d) + c11 * fx_2d
    return nx0 * (1.0 - fy) + nx1 * fy


def _fbm(
    size: int,
    base_res: int,
    octaves: int,
    persistence: float,
    lacunarity: float,
    rng: np.random.Generator,
    ridged: bool = False,
) -> np.ndarray:
    total = np.zeros((size, size), dtype=np.float64)
    amp = 1.0
    freq = float(base_res)
    amp_sum = 0.0
    for _ in range(octaves):
        grid_res = max(2, int(round(freq)))
        n = _value_noise_2d(size, grid_res, rng)
        if ridged:
            n = 1.0 - np.abs(2.0 * n - 1.0)
            n = n * n
        total += n * amp
        amp_sum += amp
        amp *= persistence
        freq *= lacunarity
    return total / max(amp_sum, 1e-12)


def generate_procedural_heightmap(
    preset: str,
    size: int,
    seed: int = 42,
) -> np.ndarray:
    """Generate a deterministic float64 heightmap in [0, 1] for mountain, canyon, or island."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    nx = (xx / max(size - 1, 1)) * 2.0 - 1.0
    ny = (yy / max(size - 1, 1)) * 2.0 - 1.0
    r = np.sqrt(nx * nx + ny * ny)

    if preset == "mountain":
        ridge = _fbm(size, base_res=3, octaves=5, persistence=0.5, lacunarity=2.0, rng=rng, ridged=True)
        broad = _fbm(size, base_res=2, octaves=4, persistence=0.55, lacunarity=2.0, rng=rng, ridged=False)
        dome = np.clip(1.0 - 0.65 * (r ** 1.7), 0.05, 1.0)
        h = (0.62 * ridge + 0.38 * broad) * dome
        # Slight initial smoothing so hydraulic erosion carves distinct high-frequency channels
        h = gaussian_filter(h, sigma=max(0.8, size / 256.0))
    elif preset == "canyon":
        plateau = _fbm(size, base_res=3, octaves=4, persistence=0.45, lacunarity=2.0, rng=rng, ridged=False)
        meander = 0.28 * np.sin(ny * 2.8 + 0.6) + 0.14 * np.cos(ny * 5.1)
        dist_river = np.abs(nx - meander)
        gorge = np.clip((dist_river - 0.08) / 0.28, 0.0, 1.0)
        gorge = gorge * gorge * (3.0 - 2.0 * gorge)
        # Soft terracing along canyon walls
        terraced = gorge + 0.06 * np.sin(gorge * math.pi * 6.0) / (math.pi * 6.0)
        h = 0.12 + 0.68 * terraced + 0.20 * plateau * (0.35 + 0.65 * gorge)
        h = gaussian_filter(h, sigma=max(0.7, size / 256.0))
    elif preset == "island":
        ridge = _fbm(size, base_res=3, octaves=5, persistence=0.5, lacunarity=2.0, rng=rng, ridged=True)
        broad = _fbm(size, base_res=2, octaves=4, persistence=0.5, lacunarity=2.0, rng=rng, ridged=False)
        coast_warp = 0.18 * (_value_noise_2d(size, 4, rng) - 0.5)
        falloff = np.clip(1.0 - np.clip((r + coast_warp - 0.12) / 0.82, 0.0, 1.0) ** 2.1, 0.0, 1.0)
        h = (0.55 * ridge + 0.45 * broad) * falloff
        h = gaussian_filter(h, sigma=max(0.8, size / 256.0))
    else:
        raise ValueError(f"Unsupported procedural preset: {preset}")

    return _normalize_01(h)


def _normalize_01(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float64)
    lo = float(np.min(arr))
    hi = float(np.max(arr))
    if hi - lo < 1e-12:
        return np.zeros_like(arr, dtype=np.float64)
    return (arr - lo) / (hi - lo)


# ---------------------------------------------------------------------------
# Input Loading & Resampling
# ---------------------------------------------------------------------------

def load_and_resample_heightmap(image_path: Path, target_size: int) -> np.ndarray:
    """Load an 8-bit/16-bit grayscale or RGB image and resample cleanly to (target_size, target_size) float64 [0, 1]."""
    if not image_path.exists():
        raise FileNotFoundError(f"Input heightmap not found: {image_path}")

    with Image.open(image_path) as img:
        mode = img.mode
        if mode in ("I;16", "I;16B", "I;16L", "I;16N"):
            arr = np.array(img, dtype=np.float64) / 65535.0
        elif mode == "I":
            raw = np.array(img, dtype=np.float64)
            arr = raw / 65535.0 if np.max(raw) > 255.0 else raw / 255.0
        elif mode == "F":
            arr = np.array(img, dtype=np.float64)
        else:
            gray = img.convert("L")
            arr = np.array(gray, dtype=np.float64) / 255.0

    h, w = arr.shape[:2]
    if h != target_size or w != target_size:
        zoom_y = target_size / float(h)
        zoom_x = target_size / float(w)
        arr = zoom(arr, (zoom_y, zoom_x), order=3, mode="nearest")
        arr = arr[:target_size, :target_size]

    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
    return _normalize_01(arr)


# ---------------------------------------------------------------------------
# Hydraulic & Thermal Erosion
# ---------------------------------------------------------------------------

def _build_erosion_brush(radius: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute normalized circular brush offsets and weights for smooth gully carving."""
    dy_list = []
    dx_list = []
    w_list = []
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            dist = math.hypot(dx, dy)
            if dist <= radius + 1e-6:
                weight = max(0.0, 1.0 - dist / (radius + 0.5))
                if weight > 0.0:
                    dy_list.append(dy)
                    dx_list.append(dx)
                    w_list.append(weight)
    weights = np.array(w_list, dtype=np.float64)
    weights /= np.sum(weights)
    return (
        np.array(dy_list, dtype=np.int32),
        np.array(dx_list, dtype=np.int32),
        weights,
    )


def apply_hydraulic_erosion(
    heightmap: np.ndarray,
    num_droplets: int = 12000,
    max_steps: int = 48,
    inertia: float = 0.08,
    capacity_factor: float = 4.0,
    min_slope_capacity: float = 0.01,
    erode_speed: float = 0.30,
    deposit_speed: float = 0.30,
    evaporate_speed: float = 0.02,
    gravity: float = 4.0,
    brush_radius: int = 2,
    batch_size: int = 256,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Vectorized particle-based hydraulic erosion (Beyer / Lague model).

    Returns:
        eroded_heightmap: float64 array (H, W)
        erosion_map: cumulative eroded depth per pixel (H, W)
        deposition_map: cumulative deposited sediment per pixel (H, W)
    """
    h = np.array(heightmap, dtype=np.float64, copy=True)
    H, W = h.shape
    erosion_map = np.zeros_like(h)
    deposition_map = np.zeros_like(h)

    if num_droplets <= 0:
        return h, erosion_map, deposition_map

    rng = np.random.default_rng(seed)
    b_dy, b_dx, b_w = _build_erosion_brush(max(1, brush_radius))

    margin = max(2, brush_radius + 1)
    remaining = num_droplets

    while remaining > 0:
        n = min(batch_size, remaining)
        remaining -= n

        px = rng.uniform(margin, W - 1 - margin, size=n)
        py = rng.uniform(margin, H - 1 - margin, size=n)
        dx = np.zeros(n, dtype=np.float64)
        dy = np.zeros(n, dtype=np.float64)
        vel = np.ones(n, dtype=np.float64)
        water = np.ones(n, dtype=np.float64)
        sediment = np.zeros(n, dtype=np.float64)
        alive = np.ones(n, dtype=bool)

        for _ in range(max_steps):
            if not np.any(alive):
                break

            idx = np.flatnonzero(alive)
            cpx = px[idx]
            cpy = py[idx]

            ix = np.floor(cpx).astype(np.int32)
            iy = np.floor(cpy).astype(np.int32)
            fx = cpx - ix
            fy = cpy - iy

            # Bilinear height and gradient at current position
            h00 = h[iy, ix]
            h10 = h[iy, ix + 1]
            h01 = h[iy + 1, ix]
            h11 = h[iy + 1, ix + 1]

            gx = (h10 - h00) * (1.0 - fy) + (h11 - h01) * fy
            gy = (h01 - h00) * (1.0 - fx) + (h11 - h10) * fx
            old_h = (
                h00 * (1.0 - fx) * (1.0 - fy)
                + h10 * fx * (1.0 - fy)
                + h01 * (1.0 - fx) * fy
                + h11 * fx * fy
            )

            # Update direction with inertia
            ndx = dx[idx] * inertia - gx * (1.0 - inertia)
            ndy = dy[idx] * inertia - gy * (1.0 - inertia)
            dlen = np.hypot(ndx, ndy)
            flat = dlen < 1e-8
            if np.any(flat):
                angles = rng.uniform(0.0, 2.0 * math.pi, size=int(np.sum(flat)))
                ndx[flat] = np.cos(angles)
                ndy[flat] = np.sin(angles)
                dlen[flat] = 1.0
            ndx /= dlen
            ndy /= dlen

            npx = cpx + ndx
            npy = cpy + ndy

            # Kill droplets that hit map borders
            in_bounds = (
                (npx >= margin)
                & (npx < W - 1 - margin)
                & (npy >= margin)
                & (npy < H - 1 - margin)
            )
            if not np.all(in_bounds):
                alive[idx[~in_bounds]] = False
                keep = in_bounds
                if not np.any(keep):
                    break
                idx = idx[keep]
                ix, iy, fx, fy = ix[keep], iy[keep], fx[keep], fy[keep]
                old_h = old_h[keep]
                ndx, ndy = ndx[keep], ndy[keep]
                npx, npy = npx[keep], npy[keep]

            # Sample new height
            nix = np.floor(npx).astype(np.int32)
            niy = np.floor(npy).astype(np.int32)
            nfx = npx - nix
            nfy = npy - niy
            new_h = (
                h[niy, nix] * (1.0 - nfx) * (1.0 - nfy)
                + h[niy, nix + 1] * nfx * (1.0 - nfy)
                + h[niy + 1, nix] * (1.0 - nfx) * nfy
                + h[niy + 1, nix + 1] * nfx * nfy
            )

            dh = new_h - old_h
            c_vel = vel[idx]
            c_water = water[idx]
            c_sed = sediment[idx]

            cap = np.maximum(-dh * c_vel * c_water * capacity_factor, min_slope_capacity)

            # Deposit when moving uphill or exceeding sediment capacity
            is_deposit = (c_sed > cap) | (dh > 0.0)
            if np.any(is_deposit):
                dep_mask = is_deposit
                dep_amt = np.where(
                    dh[dep_mask] > 0.0,
                    np.minimum(dh[dep_mask], c_sed[dep_mask]),
                    (c_sed[dep_mask] - cap[dep_mask]) * deposit_speed,
                )
                dep_amt = np.maximum(dep_amt, 0.0)
                d_ix = ix[dep_mask]
                d_iy = iy[dep_mask]
                d_fx = fx[dep_mask]
                d_fy = fy[dep_mask]

                w00 = (1.0 - d_fx) * (1.0 - d_fy) * dep_amt
                w10 = d_fx * (1.0 - d_fy) * dep_amt
                w01 = (1.0 - d_fx) * d_fy * dep_amt
                w11 = d_fx * d_fy * dep_amt

                np.add.at(h, (d_iy, d_ix), w00)
                np.add.at(h, (d_iy, d_ix + 1), w10)
                np.add.at(h, (d_iy + 1, d_ix), w01)
                np.add.at(h, (d_iy + 1, d_ix + 1), w11)

                np.add.at(deposition_map, (d_iy, d_ix), w00)
                np.add.at(deposition_map, (d_iy, d_ix + 1), w10)
                np.add.at(deposition_map, (d_iy + 1, d_ix), w01)
                np.add.at(deposition_map, (d_iy + 1, d_ix + 1), w11)

                c_sed[dep_mask] -= dep_amt

            # Erode when downhill and under capacity
            is_erode = ~is_deposit
            if np.any(is_erode):
                erode_amt = np.minimum(
                    (cap[is_erode] - c_sed[is_erode]) * erode_speed,
                    -dh[is_erode],
                )
                erode_amt = np.maximum(erode_amt, 0.0)
                e_ix = ix[is_erode]
                e_iy = iy[is_erode]

                # Distribute erosion over circular brush
                by = e_iy[:, None] + b_dy[None, :]
                bx = e_ix[:, None] + b_dx[None, :]
                bw = erode_amt[:, None] * b_w[None, :]

                np.add.at(h, (by, bx), -bw)
                np.add.at(erosion_map, (by, bx), bw)
                c_sed[is_erode] += erode_amt

            # Update droplet state
            vel[idx] = np.sqrt(np.maximum(c_vel * c_vel - dh * gravity, 0.01))
            water[idx] = c_water * (1.0 - evaporate_speed)
            sediment[idx] = c_sed
            dx[idx] = ndx
            dy[idx] = ndy
            px[idx] = npx
            py[idx] = npy

    h = np.nan_to_num(h, nan=0.0, posinf=1.0, neginf=0.0)
    return h, erosion_map, deposition_map


def apply_thermal_erosion(
    heightmap: np.ndarray,
    iterations: int = 12,
    talus_angle_deg: float = 46.0,
    world_size_m: float = 1000.0,
    max_height_m: float = 250.0,
    transfer_rate: float = 0.35,
) -> np.ndarray:
    """
    Mass-conserving 8-neighbor thermal talus-angle slumping.
    Smooths unnaturally steep vertical spikes exceeding talus_angle_deg while preserving ridges & gullies.
    """
    h = np.array(heightmap, dtype=np.float64, copy=True)
    if iterations <= 0:
        return h

    H, W = h.shape
    cell_m = world_size_m / max(W - 1, 1)
    tan_talus = math.tan(math.radians(talus_angle_deg))
    talus_orth = (tan_talus * cell_m) / max(max_height_m, 1e-6)
    talus_diag = talus_orth * math.sqrt(2.0)

    offsets = [
        (-1, 0, talus_orth),
        (1, 0, talus_orth),
        (0, -1, talus_orth),
        (0, 1, talus_orth),
        (-1, -1, talus_diag),
        (-1, 1, talus_diag),
        (1, -1, talus_diag),
        (1, 1, talus_diag),
    ]

    for _ in range(iterations):
        padded = np.pad(h, 1, mode="edge")
        excess_list = []
        max_excess = np.zeros_like(h)
        sum_excess = np.zeros_like(h)

        for dy, dx, talus in offsets:
            nbr = padded[1 + dy : 1 + dy + H, 1 + dx : 1 + dx + W]
            diff = h - nbr
            exc = np.maximum(diff - talus, 0.0)
            excess_list.append((dy, dx, exc))
            max_excess = np.maximum(max_excess, exc)
            sum_excess += exc

        total_out = transfer_rate * 0.5 * max_excess
        safe_sum = np.where(sum_excess > 1e-12, sum_excess, 1.0)
        delta = np.zeros_like(h)

        for dy, dx, exc in excess_list:
            flow = np.where(sum_excess > 1e-12, total_out * (exc / safe_sum), 0.0)
            delta -= flow
            # Push flow into neighbor (y + dy, x + dx)
            dst_y0 = max(0, dy)
            dst_y1 = H + min(0, dy)
            dst_x0 = max(0, dx)
            dst_x1 = W + min(0, dx)
            src_y0 = max(0, -dy)
            src_y1 = H + min(0, -dy)
            src_x0 = max(0, -dx)
            src_x1 = W + min(0, -dx)
            delta[dst_y0:dst_y1, dst_x0:dst_x1] += flow[src_y0:src_y1, src_x0:src_x1]

        h += delta

    return np.nan_to_num(h, nan=0.0, posinf=1.0, neginf=0.0)


# ---------------------------------------------------------------------------
# Derived Maps: Normal, AO, Normalized 4-Channel Splatmap, Preview
# ---------------------------------------------------------------------------

def compute_normals_and_slope(
    heightmap: np.ndarray,
    world_size_m: float = 1000.0,
    max_height_m: float = 250.0,
    normal_convention: str = "opengl",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute tangent-space normal map (uint8 RGB), unit normal vectors (H, W, 3),
    and slope angle in degrees (H, W).
    """
    H, W = heightmap.shape
    cell_m = world_size_m / max(W - 1, 1)
    height_m = heightmap * max_height_m

    dz_dy, dz_dx = np.gradient(height_m, cell_m)
    slope_rad = np.arctan(np.hypot(dz_dx, dz_dy))
    slope_deg = np.degrees(slope_rad)

    nx = -dz_dx
    ny = -dz_dy if normal_convention == "opengl" else dz_dy
    nz = np.ones_like(nx)
    norm_len = np.sqrt(nx * nx + ny * ny + nz * nz)
    nx /= norm_len
    ny /= norm_len
    nz /= norm_len

    normals_f = np.stack([nx, ny, nz], axis=-1)
    normals_u8 = np.clip(np.round((normals_f * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    return normals_u8, normals_f, slope_deg


def compute_ambient_occlusion(
    heightmap: np.ndarray,
    slope_deg: np.ndarray,
) -> np.ndarray:
    """Compute multi-scale cavity / horizon ambient occlusion map (uint8 L)."""
    s1 = gaussian_filter(heightmap, sigma=1.5)
    s2 = gaussian_filter(heightmap, sigma=5.0)
    s3 = gaussian_filter(heightmap, sigma=14.0)

    # Positive when pixel is below surrounding terrain (concave valley / gully)
    cavity = (
        0.45 * np.maximum(s1 - heightmap, 0.0) * 14.0
        + 0.35 * np.maximum(s2 - heightmap, 0.0) * 7.5
        + 0.20 * np.maximum(s3 - heightmap, 0.0) * 4.0
    )
    slope_occ = 0.14 * np.clip(slope_deg / 60.0, 0.0, 1.0)
    ao = np.clip(1.0 - cavity - slope_occ, 0.18, 1.0)
    return np.clip(np.round(ao * 255.0), 0, 255).astype(np.uint8)


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-12), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def compute_splatmap(
    heightmap: np.ndarray,
    slope_deg: np.ndarray,
    deposition_map: np.ndarray,
    erosion_map: np.ndarray,
) -> np.ndarray:
    """
    Generate a strictly normalized 4-channel RGBA uint8 splatmap where R + G + B + A == 255
    at every pixel via largest-remainder (Hamilton) integer apportionment:
      R = Grass / flat meadow (low slope, mid elevation)
      G = Cliff / exposed rock (high slope angle)
      B = Snow / alpine peak (high elevation + moderate slope)
      A = Sediment / riverbed / sand (low elevation or high erosion deposition)
    """
    # Normalize deposition & erosion signals robustly via 98th percentile
    dep_scale = float(np.percentile(deposition_map, 98.0)) if np.max(deposition_map) > 0 else 1.0
    ero_scale = float(np.percentile(erosion_map, 98.0)) if np.max(erosion_map) > 0 else 1.0
    dep_norm = np.clip(deposition_map / max(dep_scale, 1e-8), 0.0, 1.5)
    ero_norm = np.clip(erosion_map / max(ero_scale, 1e-8), 0.0, 1.5)

    # G: Cliff / exposed rock (high slope, also slightly boosted on deeply scoured gullies)
    w_rock = _smoothstep(22.0, 42.0, slope_deg) + 0.25 * ero_norm * _smoothstep(14.0, 32.0, slope_deg)

    # B: Snow / alpine peak (high elevation + not sheer vertical cliff)
    snow_elev = _smoothstep(0.62, 0.80, heightmap)
    snow_slope_ok = 1.0 - _smoothstep(38.0, 56.0, slope_deg)
    w_snow = snow_elev * snow_slope_ok * 1.45

    # A: Sediment / riverbed / sand (low elevation basin/shore OR strong alluvial deposition)
    low_elev = 1.0 - _smoothstep(0.14, 0.30, heightmap)
    alluvial = _smoothstep(0.20, 0.90, dep_norm) * (1.0 - _smoothstep(28.0, 46.0, slope_deg))
    w_sediment = np.maximum(low_elev * (1.0 - 0.5 * w_rock), alluvial * 1.15)

    # R: Grass / flat meadow (mid elevation, gentle slope)
    grass_slope_ok = 1.0 - _smoothstep(18.0, 36.0, slope_deg)
    grass_elev_ok = _smoothstep(0.12, 0.26, heightmap) * (1.0 - _smoothstep(0.64, 0.82, heightmap))
    w_grass = grass_slope_ok * grass_elev_ok * 1.25 + 0.04 * grass_slope_ok

    weights = np.stack([w_grass, w_rock, w_snow, w_sediment], axis=-1)
    weights = np.maximum(weights, 0.0)
    w_sum = np.sum(weights, axis=-1, keepdims=True)
    # Fallback to grass if all weights are zero
    zero_mask = (w_sum[..., 0] < 1e-12)
    if np.any(zero_mask):
        weights[zero_mask, 0] = 1.0
        w_sum = np.sum(weights, axis=-1, keepdims=True)

    probs = weights / w_sum
    scaled = probs * 255.0
    floored = np.floor(scaled).astype(np.int32)
    frac = scaled - floored
    rem = 255 - np.sum(floored, axis=-1)  # values in {0, 1, 2, 3}

    # Distribute remainder +1 to channels with largest fractional parts
    order = np.argsort(-frac, axis=-1)
    H, W = heightmap.shape
    yy, xx = np.mgrid[0:H, 0:W]
    for k in range(3):
        add_mask = rem > k
        if np.any(add_mask):
            ch = order[add_mask, k]
            floored[yy[add_mask], xx[add_mask], ch] += 1

    return floored.astype(np.uint8)


def render_biome_preview(
    heightmap: np.ndarray,
    normals_f: np.ndarray,
    ao_u8: np.ndarray,
    splat_u8: np.ndarray,
) -> np.ndarray:
    """Render a 3D-lit biome color preview (uint8 RGB) from height, normals, AO, and splatmap."""
    w = splat_u8.astype(np.float64) / 255.0
    # Biome base albedos (sRGB 0..1)
    c_grass = np.array([0.33, 0.50, 0.24], dtype=np.float64)
    c_rock = np.array([0.45, 0.43, 0.40], dtype=np.float64)
    c_snow = np.array([0.93, 0.95, 0.98], dtype=np.float64)
    c_sediment = np.array([0.72, 0.62, 0.45], dtype=np.float64)

    albedo = (
        w[..., 0:1] * c_grass
        + w[..., 1:2] * c_rock
        + w[..., 2:3] * c_snow
        + w[..., 3:4] * c_sediment
    )

    # Directional sunlight from NW azimuth, 38 deg elevation
    sun = np.array([-0.62, -0.52, 0.59], dtype=np.float64)
    sun /= np.linalg.norm(sun)
    ndotl = np.clip(np.sum(normals_f * sun[None, None, :], axis=-1), 0.0, 1.0)

    ao = ao_u8.astype(np.float64) / 255.0
    sky_fill = np.array([0.22, 0.28, 0.38], dtype=np.float64)
    sun_color = np.array([1.12, 1.04, 0.92], dtype=np.float64)

    lit = albedo * (sky_fill[None, None, :] * ao[..., None] + sun_color[None, None, :] * ndotl[..., None] * (0.45 + 0.55 * ao[..., None]))

    # Subtle aerial perspective in low basins
    haze_color = np.array([0.66, 0.75, 0.84], dtype=np.float64)
    haze = 0.14 * (1.0 - heightmap)[..., None]
    color = lit * (1.0 - haze) + haze_color[None, None, :] * haze

    # Mild filmic shoulder
    color = np.clip(color / (0.85 + 0.35 * color), 0.0, 1.0)
    return np.clip(np.round(color * 255.0), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Detail / QA Metrics & Main Pipeline
# ---------------------------------------------------------------------------

def _channel_detail_energy(heightmap: np.ndarray) -> float:
    """Measure fine-scale valley/channel curvature detail via RMS Laplacian of heightmap."""
    lap = laplace(heightmap, mode="nearest")
    return float(np.sqrt(np.mean(lap * lap)))


def process_terrain(
    out_dir: Path,
    input_path: Optional[Path] = None,
    procedural: Optional[str] = None,
    engine: str = "unity",
    size: Optional[int] = None,
    droplets: int = 12000,
    thermal_iters: int = 12,
    talus_angle: float = 46.0,
    world_size_m: float = 1000.0,
    max_height_m: float = 250.0,
    normal_convention: str = "opengl",
    seed: int = 42,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    engine = engine.lower()
    if engine not in ENGINE_DEFAULT_SIZES:
        raise ValueError(f"Unsupported engine '{engine}'. Choose from: unity, unreal, godot.")

    target_size = size if size is not None else ENGINE_DEFAULT_SIZES[engine]
    if target_size < 33:
        raise ValueError(f"Resolution --size must be >= 33, got {target_size}.")

    out_dir.mkdir(parents=True, exist_ok=True)

    if input_path is not None:
        base_h = load_and_resample_heightmap(input_path, target_size)
        source_desc = str(input_path)
    else:
        preset = procedural or "mountain"
        base_h = generate_procedural_heightmap(preset, target_size, seed=seed)
        source_desc = f"procedural:{preset} (seed={seed})"

    pre_detail = _channel_detail_energy(base_h)

    # 1. Hydraulic erosion
    eroded_h, erosion_map, deposition_map = apply_hydraulic_erosion(
        base_h,
        num_droplets=droplets,
        seed=seed,
    )
    post_hydraulic_detail = _channel_detail_energy(eroded_h)

    # 2. Thermal talus-angle slumping
    final_h = apply_thermal_erosion(
        eroded_h,
        iterations=thermal_iters,
        talus_angle_deg=talus_angle,
        world_size_m=world_size_m,
        max_height_m=max_height_m,
    )

    # Normalize to exact [0, 1] for full 16-bit dynamic range
    final_h = _normalize_01(final_h)
    post_final_detail = _channel_detail_energy(final_h)

    has_nan_or_inf = bool(not np.all(np.isfinite(final_h)))
    if has_nan_or_inf:
        raise RuntimeError("NaN or Inf encountered in eroded heightmap.")

    # 3. Export 16-bit PNG & 16-bit little-endian .r16
    height_u16 = np.clip(np.round(final_h * 65535.0), 0, 65535).astype(np.uint16)
    png16_path = out_dir / "heightmap_16bit.png"
    r16_path = out_dir / "heightmap.r16"

    Image.fromarray(height_u16, mode="I;16").save(png16_path)
    height_u16.astype("<u2").tofile(r16_path)

    # 4. Derived maps
    normal_u8, normals_f, slope_deg = compute_normals_and_slope(
        final_h,
        world_size_m=world_size_m,
        max_height_m=max_height_m,
        normal_convention=normal_convention,
    )
    ao_u8 = compute_ambient_occlusion(final_h, slope_deg)
    splat_u8 = compute_splatmap(final_h, slope_deg, deposition_map, erosion_map)
    preview_u8 = render_biome_preview(final_h, normals_f, ao_u8, splat_u8)

    normal_path = out_dir / "terrain_normal.png"
    ao_path = out_dir / "terrain_ao.png"
    splat_path = out_dir / "terrain_splatmap.png"
    preview_path = out_dir / "terrain_preview.png"

    Image.fromarray(normal_u8, mode="RGB").save(normal_path)
    Image.fromarray(ao_u8, mode="L").save(ao_path)
    Image.fromarray(splat_u8, mode="RGBA").save(splat_path)
    Image.fromarray(preview_u8, mode="RGB").save(preview_path)

    # 5. Metrics & Manifest
    splat_sum = np.sum(splat_u8.astype(np.int32), axis=-1)
    max_sum_err = int(np.max(np.abs(splat_sum - 255)))
    splat_means = np.mean(splat_u8.astype(np.float64), axis=(0, 1)) / 255.0 * 100.0

    slope_bins = [0.0, 15.0, 30.0, 45.0, 60.0, 90.01]
    hist_counts, _ = np.histogram(slope_deg, bins=slope_bins)
    total_px = float(target_size * target_size)
    slope_hist = {
        "0_15_deg_pct": round(float(hist_counts[0]) / total_px * 100.0, 2),
        "15_30_deg_pct": round(float(hist_counts[1]) / total_px * 100.0, 2),
        "30_45_deg_pct": round(float(hist_counts[2]) / total_px * 100.0, 2),
        "45_60_deg_pct": round(float(hist_counts[3]) / total_px * 100.0, 2),
        "60_90_deg_pct": round(float(hist_counts[4]) / total_px * 100.0, 2),
    }

    unreal_z_scale = round(max_height_m * 100.0 * 0.001953125, 4)
    detail_gain_pct = round(
        ((post_final_detail - pre_detail) / max(pre_detail, 1e-12)) * 100.0, 2
    )
    hydraulic_detail_gain_pct = round(
        ((post_hydraulic_detail - pre_detail) / max(pre_detail, 1e-12)) * 100.0, 2
    )

    elapsed_s = round(time.perf_counter() - t0, 3)

    manifest: Dict[str, Any] = {
        "source": source_desc,
        "engine": engine,
        "resolution": [target_size, target_size],
        "is_engine_recommended_size": target_size in ENGINE_RECOMMENDED_SIZES[engine],
        "world_size_m": world_size_m,
        "max_height_m": max_height_m,
        "elevation": {
            "min_norm": round(float(np.min(final_h)), 6),
            "max_norm": round(float(np.max(final_h)), 6),
            "min_m": round(float(np.min(final_h)) * max_height_m, 3),
            "max_m": round(float(np.max(final_h)) * max_height_m, 3),
            "uint16_min": int(np.min(height_u16)),
            "uint16_max": int(np.max(height_u16)),
            "uint16_dynamic_range": int(np.max(height_u16)) - int(np.min(height_u16)),
        },
        "slope_deg": {
            "mean": round(float(np.mean(slope_deg)), 2),
            "p95": round(float(np.percentile(slope_deg, 95.0)), 2),
            "max": round(float(np.max(slope_deg)), 2),
            "histogram": slope_hist,
        },
        "erosion": {
            "droplets": droplets,
            "thermal_iterations": thermal_iters,
            "talus_angle_deg": talus_angle,
            "pre_detail_rms": round(pre_detail, 6),
            "post_hydraulic_detail_rms": round(post_hydraulic_detail, 6),
            "post_final_detail_rms": round(post_final_detail, 6),
            "hydraulic_detail_gain_pct": hydraulic_detail_gain_pct,
            "final_detail_gain_pct": detail_gain_pct,
            "total_eroded_volume": round(float(np.sum(erosion_map)), 4),
            "total_deposited_volume": round(float(np.sum(deposition_map)), 4),
            "has_nan_or_inf": has_nan_or_inf,
        },
        "splatmap_coverage_pct": {
            "R_grass_meadow": round(float(splat_means[0]), 2),
            "G_cliff_rock": round(float(splat_means[1]), 2),
            "B_alpine_snow": round(float(splat_means[2]), 2),
            "A_sediment_sand": round(float(splat_means[3]), 2),
            "max_sum_err": max_sum_err,
        },
        "engine_import_settings": {
            "unity": {
                "file": "heightmap.r16",
                "depth": "Bit 16",
                "resolution": f"{target_size}x{target_size}",
                "byte_order": "Windows (Little-Endian)",
                "terrain_size": [world_size_m, max_height_m, world_size_m],
                "splatmap_channels": "R=Grass, G=Rock, B=Snow, A=Sediment (RGBA sum=255)",
            },
            "unreal": {
                "file": "heightmap_16bit.png",
                "alt_raw_file": "heightmap.r16",
                "resolution": f"{target_size}x{target_size}",
                "z_scale": unreal_z_scale,
                "z_scale_formula": "max_height_m * 100 * 0.001953125",
                "normal_note": "If importing terrain_normal.png with OpenGL +Y, enable Flip Green Channel in Unreal texture settings (or re-run with --normal-convention directx).",
            },
            "godot_terrain3d": {
                "file": "heightmap.r16",
                "note": "Godot only natively imports 8-bit PNGs; use heightmap.r16 in Terrain3D Importer.",
                "r16_range": [0.0, max_height_m],
                "r16_size": [target_size, target_size],
                "vertex_spacing": round(world_size_m / max(target_size - 1, 1), 4),
                "splatmap": "terrain_splatmap.png (RGBA weights for custom shader or control-map conversion)",
            },
        },
        "outputs": {
            "heightmap_16bit_png": str(png16_path),
            "heightmap_r16": str(r16_path),
            "heightmap_r16_bytes": r16_path.stat().st_size,
            "terrain_normal_png": str(normal_path),
            "terrain_ao_png": str(ao_path),
            "terrain_splatmap_png": str(splat_path),
            "terrain_preview_png": str(preview_path),
            "terrain_manifest_json": str(out_dir / "terrain_manifest.json"),
        },
        "elapsed_seconds": elapsed_s,
    }

    manifest_path = out_dir / "terrain_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


# ---------------------------------------------------------------------------
# Self-Test
# ---------------------------------------------------------------------------

def run_self_test(out_dir: Optional[Path] = None) -> int:
    """Run end-to-end verification on procedural mountain (257x257, 4000 droplets)."""
    cleanup_dir = None
    if out_dir is None:
        cleanup_dir = tempfile.TemporaryDirectory(prefix="terrain_selftest_")
        target_dir = Path(cleanup_dir.name)
    else:
        target_dir = out_dir

    try:
        manifest = process_terrain(
            out_dir=target_dir,
            procedural="mountain",
            engine="unity",
            size=257,
            droplets=4000,
            thermal_iters=10,
            talus_angle=46.0,
            world_size_m=1000.0,
            max_height_m=250.0,
            seed=42,
        )

        # 1. Verify 16-bit PNG
        png_path = Path(manifest["outputs"]["heightmap_16bit_png"])
        with Image.open(png_path) as im16:
            arr16 = np.array(im16, dtype=np.uint16)
        assert arr16.shape == (257, 257), f"Unexpected 16-bit PNG shape: {arr16.shape}"
        assert arr16.dtype == np.uint16, f"Expected uint16, got {arr16.dtype}"
        dyn_range = int(arr16.max()) - int(arr16.min())
        assert dyn_range > 50000, f"16-bit dynamic range too low: {dyn_range}"

        # 2. Verify .r16 exact byte size and pixel-exact match
        r16_path = Path(manifest["outputs"]["heightmap_r16"])
        expected_bytes = 257 * 257 * 2
        actual_bytes = r16_path.stat().st_size
        assert actual_bytes == expected_bytes, f".r16 size mismatch: {actual_bytes} != {expected_bytes}"
        r16_arr = np.fromfile(r16_path, dtype="<u2").reshape(257, 257)
        assert np.array_equal(r16_arr, arr16), ".r16 data does not match heightmap_16bit.png"

        # 3. Verify splatmap RGBA sum == 255 everywhere
        splat_path = Path(manifest["outputs"]["terrain_splatmap_png"])
        with Image.open(splat_path) as im_splat:
            assert im_splat.mode == "RGBA", f"Expected RGBA splatmap, got {im_splat.mode}"
            splat = np.array(im_splat, dtype=np.int32)
        assert splat.shape == (257, 257, 4), f"Unexpected splatmap shape: {splat.shape}"
        sum_err = int(np.max(np.abs(np.sum(splat, axis=-1) - 255)))
        assert sum_err == 0, f"Splatmap channel sum error != 0: {sum_err}"

        # 4. Verify hydraulic erosion measurably increased valley/channel detail without NaN/Inf
        assert not manifest["erosion"]["has_nan_or_inf"], "NaN/Inf detected in erosion"
        assert manifest["erosion"]["final_detail_gain_pct"] > 0.0, (
            f"Expected positive valley/channel detail gain, got {manifest['erosion']['final_detail_gain_pct']}%"
        )

        # 5. Verify normal, AO, preview files exist and have exact dimensions
        for key, expected_mode in (
            ("terrain_normal_png", "RGB"),
            ("terrain_ao_png", "L"),
            ("terrain_preview_png", "RGB"),
        ):
            p = Path(manifest["outputs"][key])
            assert p.exists(), f"Missing output file: {p}"
            with Image.open(p) as im:
                assert im.size == (257, 257), f"{key} size mismatch: {im.size}"
                assert im.mode == expected_mode, f"{key} mode mismatch: {im.mode}"

        summary = {
            "status": "SELF-TEST PASSED",
            "resolution": [257, 257],
            "heightmap_16bit_dtype": str(arr16.dtype),
            "heightmap_16bit_dynamic_range": dyn_range,
            "r16_bytes": actual_bytes,
            "r16_expected_bytes": expected_bytes,
            "splatmap_max_sum_err": sum_err,
            "splatmap_coverage_pct": manifest["splatmap_coverage_pct"],
            "erosion_pre_detail_rms": manifest["erosion"]["pre_detail_rms"],
            "erosion_post_final_detail_rms": manifest["erosion"]["post_final_detail_rms"],
            "erosion_final_detail_gain_pct": manifest["erosion"]["final_detail_gain_pct"],
            "has_nan_or_inf": manifest["erosion"]["has_nan_or_inf"],
            "elapsed_seconds": manifest["elapsed_seconds"],
        }
        print("SELF-TEST PASSED")
        print(json.dumps(summary, indent=2))
        return 0
    finally:
        if cleanup_dir is not None:
            cleanup_dir.cleanup()


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="3D Terrain Heightmap, Hydraulic/Thermal Erosion & 4-Channel RGBA Splatmap Generator"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_proc = sub.add_parser("process", help="Process an input heightmap or procedural seed into engine-ready terrain maps.")
    p_proc.add_argument("input", nargs="?", default=None, help="Path to input grayscale/RGB heightmap image (omit when using --procedural).")
    p_proc.add_argument("--procedural", choices=["mountain", "canyon", "island"], default=None, help="Generate a deterministic procedural terrain seed.")
    p_proc.add_argument("--out-dir", type=Path, default=Path("./terrain_out"), help="Output directory (default: ./terrain_out).")
    p_proc.add_argument("--engine", choices=["unity", "unreal", "godot"], default="unity", help="Target game engine (sets default resolution: 513 for unity/godot, 505 for unreal).")
    p_proc.add_argument("--size", type=int, default=None, help="Explicit square heightmap resolution (e.g. 513, 1025 for Unity/Godot; 505, 1009 for Unreal).")
    p_proc.add_argument("--droplets", type=int, default=12000, help="Number of hydraulic erosion droplets (default: 12000).")
    p_proc.add_argument("--thermal-iters", type=int, default=12, help="Thermal talus-angle slumping iterations (default: 12).")
    p_proc.add_argument("--talus-angle", type=float, default=46.0, help="Thermal talus repose angle in degrees (default: 46.0).")
    p_proc.add_argument("--world-size", type=float, default=1000.0, help="Terrain lateral width/length in meters (default: 1000.0).")
    p_proc.add_argument("--max-height", type=float, default=250.0, help="Terrain maximum vertical height in meters (default: 250.0).")
    p_proc.add_argument("--normal-convention", choices=["opengl", "directx"], default="opengl", help="Normal map green-channel convention (default: opengl).")
    p_proc.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42).")

    p_test = sub.add_parser("self-test", help="Run automated verification suite on procedural mountain terrain.")
    p_test.add_argument("--out-dir", type=Path, default=None, help="Optional directory to keep self-test outputs (uses temp dir by default).")

    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "self-test":
        return run_self_test(args.out_dir)

    if args.command == "process":
        if args.input is None and args.procedural is None:
            parser.error("Provide either an input image path or --procedural {mountain,canyon,island}.")
        manifest = process_terrain(
            out_dir=args.out_dir,
            input_path=Path(args.input) if args.input else None,
            procedural=args.procedural,
            engine=args.engine,
            size=args.size,
            droplets=args.droplets,
            thermal_iters=args.thermal_iters,
            talus_angle=args.talus_angle,
            world_size_m=args.world_size,
            max_height_m=args.max_height,
            normal_convention=args.normal_convention,
            seed=args.seed,
        )
        print(json.dumps(manifest, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
