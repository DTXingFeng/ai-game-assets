#!/usr/bin/env python3
"""
game-3d-to-2d-impostor-baker: Pure-Python 3D-to-2D Multi-Angle Sprite Sheet & Distant Impostor Baker.

Zero GPU / zero Blender required. Loads .glb/.obj meshes via trimesh, normalizes pivot to
bottom-center inside a uniform orthographic bounding sphere, and renders synchronized
Albedo, View/Tangent-Space Normal, and Linear Depth sprite sheets using a vectorized NumPy
orthographic Z-buffer rasterizer with supersampling and RGB edge dilation.

Exports:
  - impostor_albedo.png   (RGBA, transparent background, RGB edge-dilated)
  - impostor_normal.png   (RGBA, unit-length view/tangent-space normal map, matching alpha)
  - impostor_depth.png    (L grayscale, 0=background, 1..255=far..near linear depth)
  - impostor_preview.gif  (animated turntable preview)
  - impostor_manifest.json (camera pitch, angle list, frame rects, shader UV step)
  - impostor_frames.tres  (Godot 4 SpriteFrames + CanvasTexture diffuse/normal resource)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
import trimesh


DIRECTION_NAMES_8 = ["S", "SE", "E", "NE", "N", "NW", "W", "SW"]
DIRECTION_NAMES_16 = [
    "S", "SSE", "SE", "ESE",
    "E", "ENE", "NE", "NNE",
    "N", "NNW", "NW", "WNW",
    "W", "WSW", "SW", "SSW",
]


@dataclass
class RenderSubmesh:
    vertices: np.ndarray        # (V, 3) float32
    faces: np.ndarray           # (F, 3) int32
    normals: np.ndarray         # (V, 3) float32 unit normals
    uvs: Optional[np.ndarray]   # (V, 2) float32 or None
    texture: Optional[np.ndarray]  # (TH, TW, 3) float32 in [0, 1] or None
    vertex_colors: Optional[np.ndarray]  # (V, 3) float32 in [0, 1] or None
    base_color: np.ndarray      # (3,) float32 in [0, 1]


def _to_rgb_float(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.size >= 3:
        arr = arr.reshape(-1)[:3]
    else:
        arr = np.array([0.78, 0.78, 0.78], dtype=np.float32)
    if arr.max() > 1.0:
        arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0)


def _extract_submesh(
    mesh: trimesh.Trimesh,
    transform: np.ndarray,
    flat_normals: bool = False,
) -> Optional[RenderSubmesh]:
    if mesh.vertices is None or len(mesh.vertices) == 0 or mesh.faces is None or len(mesh.faces) == 0:
        return None

    # Apply world transform to vertices
    verts = trimesh.transformations.transform_points(
        np.asarray(mesh.vertices, dtype=np.float64), transform
    ).astype(np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int32)

    # Transform normals via inverse-transpose of upper 3x3
    linear = transform[:3, :3]
    try:
        normal_mat = np.linalg.inv(linear).T
    except np.linalg.LinAlgError:
        normal_mat = linear

    v_normals = np.asarray(mesh.vertex_normals, dtype=np.float64) @ normal_mat.T
    norms = np.linalg.norm(v_normals, axis=1, keepdims=True)
    v_normals = (v_normals / np.maximum(norms, 1e-8)).astype(np.float32)

    # Extract color / material / texture
    uvs: Optional[np.ndarray] = None
    texture: Optional[np.ndarray] = None
    vertex_colors: Optional[np.ndarray] = None
    base_color = np.array([0.78, 0.78, 0.78], dtype=np.float32)

    vis = getattr(mesh, "visual", None)
    kind = getattr(vis, "kind", None)

    if kind == "texture":
        mat = getattr(vis, "material", None)
        if mat is not None:
            bcf = getattr(mat, "baseColorFactor", None)
            if bcf is not None:
                base_color = _to_rgb_float(bcf)
            elif hasattr(mat, "main_color") and mat.main_color is not None:
                base_color = _to_rgb_float(mat.main_color)
            elif hasattr(mat, "diffuse") and mat.diffuse is not None:
                base_color = _to_rgb_float(mat.diffuse)

            tex_img = getattr(mat, "baseColorTexture", None)
            if tex_img is None:
                tex_img = getattr(mat, "image", None)
            if tex_img is not None and isinstance(tex_img, Image.Image):
                texture = np.asarray(tex_img.convert("RGB"), dtype=np.float32) / 255.0
                if getattr(vis, "uv", None) is not None and len(vis.uv) == len(verts):
                    uvs = np.asarray(vis.uv, dtype=np.float32)

    elif kind == "vertex" and getattr(vis, "vertex_colors", None) is not None:
        vc = np.asarray(vis.vertex_colors, dtype=np.float32)
        if vc.ndim == 2 and vc.shape[0] == len(verts) and vc.shape[1] >= 3:
            if vc.max() > 1.0:
                vc = vc / 255.0
            vertex_colors = np.clip(vc[:, :3], 0.0, 1.0)

    elif kind == "face" and getattr(vis, "face_colors", None) is not None:
        fc = np.asarray(vis.face_colors, dtype=np.float32)
        if fc.ndim == 2 and fc.shape[0] == len(faces) and fc.shape[1] >= 3:
            if fc.max() > 1.0:
                fc = fc / 255.0
            fc = np.clip(fc[:, :3], 0.0, 1.0)
            # Expand to per-corner vertices so face colors remain crisp
            verts = verts[faces.reshape(-1)]
            v_normals = v_normals[faces.reshape(-1)]
            vertex_colors = np.repeat(fc, 3, axis=0)
            faces = np.arange(len(verts), dtype=np.int32).reshape(-1, 3)

    if flat_normals:
        v0 = verts[faces[:, 0]]
        v1 = verts[faces[:, 1]]
        v2 = verts[faces[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)
        fn_len = np.linalg.norm(fn, axis=1, keepdims=True)
        fn = (fn / np.maximum(fn_len, 1e-8)).astype(np.float32)
        verts = verts[faces.reshape(-1)]
        v_normals = np.repeat(fn, 3, axis=0)
        if vertex_colors is not None:
            vertex_colors = vertex_colors[faces.reshape(-1)]
        if uvs is not None:
            uvs = uvs[faces.reshape(-1)]
        faces = np.arange(len(verts), dtype=np.int32).reshape(-1, 3)

    return RenderSubmesh(
        vertices=verts,
        faces=faces,
        normals=v_normals,
        uvs=uvs,
        texture=texture,
        vertex_colors=vertex_colors,
        base_color=base_color,
    )


def load_and_normalize_mesh(
    mesh_path: str,
    flat_normals: bool = False,
) -> Tuple[List[RenderSubmesh], dict]:
    """Load .glb/.obj via trimesh and normalize pivot to bottom-center (0, 0, 0)."""
    loaded = trimesh.load(mesh_path, process=False)
    submeshes: List[RenderSubmesh] = []

    if isinstance(loaded, trimesh.Scene):
        for node_name in loaded.graph.nodes_geometry:
            transform, geom_name = loaded.graph[node_name]
            geom = loaded.geometry[geom_name]
            if isinstance(geom, trimesh.Trimesh):
                sm = _extract_submesh(geom, transform, flat_normals=flat_normals)
                if sm is not None:
                    submeshes.append(sm)
    elif isinstance(loaded, trimesh.Trimesh):
        sm = _extract_submesh(loaded, np.eye(4), flat_normals=flat_normals)
        if sm is not None:
            submeshes.append(sm)
    else:
        raise ValueError(f"Unsupported mesh type loaded from {mesh_path}: {type(loaded)}")

    if not submeshes:
        raise ValueError(f"No renderable triangle geometry found in {mesh_path}")

    all_verts = np.concatenate([sm.vertices for sm in submeshes], axis=0)
    bmin = all_verts.min(axis=0)
    bmax = all_verts.max(axis=0)

    # Bottom-center pivot at (0, 0, 0)
    pivot = np.array(
        [(bmin[0] + bmax[0]) * 0.5, bmin[1], (bmin[2] + bmax[2]) * 0.5],
        dtype=np.float32,
    )
    for sm in submeshes:
        sm.vertices = sm.vertices - pivot

    all_verts_centered = all_verts - pivot
    height = float(bmax[1] - bmin[1])
    center = np.array([0.0, height * 0.5, 0.0], dtype=np.float32)
    radii = np.linalg.norm(all_verts_centered - center, axis=1)
    bounding_radius = float(max(radii.max(), 1e-5))

    meta = {
        "submesh_count": len(submeshes),
        "vertex_count": int(sum(len(sm.vertices) for sm in submeshes)),
        "triangle_count": int(sum(len(sm.faces) for sm in submeshes)),
        "original_bounds_min": [float(x) for x in bmin],
        "original_bounds_max": [float(x) for x in bmax],
        "height": height,
        "center_y": float(center[1]),
        "bounding_radius": bounding_radius,
    }
    return submeshes, meta


def compute_camera_basis(yaw_deg: float, elevation_deg: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return right-handed orthonormal (right, up, view_dir) camera basis.

    yaw=0, elevation=0 places camera on +Z looking toward -Z (front view):
      right = (+1, 0, 0), up = (0, +1, 0), view_dir = (0, 0, +1).
    """
    yaw = math.radians(yaw_deg)
    el = math.radians(elevation_deg)
    cy, sy = math.cos(yaw), math.sin(yaw)
    ce, se = math.cos(el), math.sin(el)

    view_dir = np.array([sy * ce, se, cy * ce], dtype=np.float32)
    right = np.array([cy, 0.0, -sy], dtype=np.float32)
    up = np.cross(view_dir, right).astype(np.float32)
    up /= max(float(np.linalg.norm(up)), 1e-8)
    return right, up, view_dir


def _shade_albedo(
    base_rgb: np.ndarray,
    view_normals: np.ndarray,
    shading_mode: str,
) -> np.ndarray:
    """Apply optional studio or cel-shaded lighting in view space."""
    if shading_mode == "unlit":
        return base_rgb

    # Key light from upper-left-front in view space
    light_dir = np.array([-0.42, 0.68, 0.60], dtype=np.float32)
    light_dir /= np.linalg.norm(light_dir)
    ndotl = np.clip(np.sum(view_normals * light_dir, axis=-1), 0.0, 1.0)

    if shading_mode == "cel":
        # 3-band quantized toon lighting
        lit = np.where(ndotl > 0.65, 1.08, np.where(ndotl > 0.25, 0.84, 0.54)).astype(np.float32)
        return np.clip(base_rgb * lit[..., None], 0.0, 1.0)

    # Default 'soft' studio lighting: hemisphere fill + directional key
    hemi = 0.5 + 0.5 * view_normals[..., 1]
    intensity = 0.42 + 0.14 * hemi + 0.52 * ndotl
    return np.clip(base_rgb * intensity[..., None], 0.0, 1.0)


def rasterize_orthographic_frame(
    submeshes: List[RenderSubmesh],
    center_y: float,
    ortho_half: float,
    yaw_deg: float,
    elevation_deg: float,
    resolution: int,
    shading_mode: str = "soft",
    normal_convention: str = "opengl",
    double_sided: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized NumPy orthographic triangle Z-buffer rasterizer.

    Returns:
      mask:   (H, W) bool
      albedo: (H, W, 3) float32 in [0, 1]
      normal: (H, W, 3) float32 unit vectors in view/tangent space
      depth:  (H, W) float32 raw z_cam in [-ortho_half, +ortho_half]
    """
    H = W = resolution
    right, up, view_dir = compute_camera_basis(yaw_deg, elevation_deg)
    cam_mat = np.stack([right, up, view_dir], axis=1)  # (3, 3) columns = basis
    center = np.array([0.0, center_y, 0.0], dtype=np.float32)

    zbuf = np.full((H, W), -np.inf, dtype=np.float32)
    mask = np.zeros((H, W), dtype=bool)
    albedo_buf = np.zeros((H, W, 3), dtype=np.float32)
    normal_buf = np.zeros((H, W, 3), dtype=np.float32)

    xs_all = np.arange(W, dtype=np.float32) + 0.5
    ys_all = np.arange(H, dtype=np.float32) + 0.5

    inv_two_half = 0.5 / ortho_half

    for sm in submeshes:
        p_cam = (sm.vertices - center) @ cam_mat  # (V, 3) -> (x_cam, y_cam, z_cam)
        n_cam = sm.normals @ cam_mat              # (V, 3) -> view-space normal

        # Screen coordinates: +x right, +y up -> sy inverted
        sx = (p_cam[:, 0] * inv_two_half + 0.5) * W
        sy = (0.5 - p_cam[:, 1] * inv_two_half) * H
        sz = p_cam[:, 2]

        f0 = sm.faces[:, 0]
        f1 = sm.faces[:, 1]
        f2 = sm.faces[:, 2]

        x0, x1, x2 = sx[f0], sx[f1], sx[f2]
        y0, y1, y2 = sy[f0], sy[f1], sy[f2]
        z0, z1, z2 = sz[f0], sz[f1], sz[f2]

        # Camera-space signed area (positive = CCW front-facing)
        area_cam = (
            (p_cam[f1, 0] - p_cam[f0, 0]) * (p_cam[f2, 1] - p_cam[f0, 1])
            - (p_cam[f1, 1] - p_cam[f0, 1]) * (p_cam[f2, 0] - p_cam[f0, 0])
        )
        # Screen-space edge denominator (negative of scaled area_cam)
        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)

        if double_sided:
            valid = np.abs(denom) > 1e-7
        else:
            valid = (area_cam > 1e-8) & (np.abs(denom) > 1e-7)

        valid_idx = np.nonzero(valid)[0]
        if len(valid_idx) == 0:
            continue

        # Bounding boxes in pixel coordinates
        xmin_arr = np.maximum(0, np.floor(np.minimum(np.minimum(x0[valid_idx], x1[valid_idx]), x2[valid_idx])).astype(np.int32))
        xmax_arr = np.minimum(W - 1, np.ceil(np.maximum(np.maximum(x0[valid_idx], x1[valid_idx]), x2[valid_idx])).astype(np.int32))
        ymin_arr = np.maximum(0, np.floor(np.minimum(np.minimum(y0[valid_idx], y1[valid_idx]), y2[valid_idx])).astype(np.int32))
        ymax_arr = np.minimum(H - 1, np.ceil(np.maximum(np.maximum(y0[valid_idx], y1[valid_idx]), y2[valid_idx])).astype(np.int32))

        has_tex = sm.texture is not None and sm.uvs is not None
        has_vc = sm.vertex_colors is not None
        if has_tex:
            th, tw = sm.texture.shape[:2]

        for k, ti in enumerate(valid_idx):
            x_min = int(xmin_arr[k])
            x_max = int(xmax_arr[k])
            y_min = int(ymin_arr[k])
            y_max = int(ymax_arr[k])
            if x_min > x_max or y_min > y_max:
                continue

            px = xs_all[x_min : x_max + 1][None, :]  # (1, bw)
            py = ys_all[y_min : y_max + 1][:, None]  # (bh, 1)

            ax, ay = x0[ti], y0[ti]
            bx, by = x1[ti], y1[ti]
            cx, cy = x2[ti], y2[ti]
            inv_d = 1.0 / denom[ti]

            w0 = ((by - cy) * (px - cx) + (cx - bx) * (py - cy)) * inv_d
            w1 = ((cy - ay) * (px - cx) + (ax - cx) * (py - cy)) * inv_d
            w2 = 1.0 - w0 - w1

            inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
            if not np.any(inside):
                continue

            z_interp = w0 * z0[ti] + w1 * z1[ti] + w2 * z2[ti]
            z_slice = zbuf[y_min : y_max + 1, x_min : x_max + 1]
            hit = inside & (z_interp > z_slice)
            if not np.any(hit):
                continue

            z_slice[hit] = z_interp[hit]
            mask[y_min : y_max + 1, x_min : x_max + 1][hit] = True

            # Extract barycentric weights only for winning pixels
            hw0 = w0[hit]
            hw1 = w1[hit]
            hw2 = w2[hit]

            i0, i1, i2 = f0[ti], f1[ti], f2[ti]

            # Interpolate & normalize view-space normal
            n_hit = (
                hw0[:, None] * n_cam[i0]
                + hw1[:, None] * n_cam[i1]
                + hw2[:, None] * n_cam[i2]
            )
            if double_sided and area_cam[ti] < 0:
                n_hit = -n_hit
            n_len = np.linalg.norm(n_hit, axis=1, keepdims=True)
            n_hit = n_hit / np.maximum(n_len, 1e-8)
            normal_buf[y_min : y_max + 1, x_min : x_max + 1][hit] = n_hit

            # Sample albedo color
            if has_tex:
                uv_hit = (
                    hw0[:, None] * sm.uvs[i0]
                    + hw1[:, None] * sm.uvs[i1]
                    + hw2[:, None] * sm.uvs[i2]
                )
                u_idx = np.clip((np.mod(uv_hit[:, 0], 1.0) * (tw - 1)).astype(np.int32), 0, tw - 1)
                v_idx = np.clip(((1.0 - np.mod(uv_hit[:, 1], 1.0)) * (th - 1)).astype(np.int32), 0, th - 1)
                c_hit = sm.texture[v_idx, u_idx] * sm.base_color
            elif has_vc:
                c_hit = (
                    hw0[:, None] * sm.vertex_colors[i0]
                    + hw1[:, None] * sm.vertex_colors[i1]
                    + hw2[:, None] * sm.vertex_colors[i2]
                )
            else:
                c_hit = np.broadcast_to(sm.base_color, (len(hw0), 3)).copy()

            c_shaded = _shade_albedo(c_hit, n_hit, shading_mode)
            albedo_buf[y_min : y_max + 1, x_min : x_max + 1][hit] = c_shaded

    if normal_convention == "directx":
        normal_buf[mask, 1] = -normal_buf[mask, 1]

    return mask, albedo_buf, normal_buf, zbuf


def downsample_and_dilate_frame(
    mask_ss: np.ndarray,
    albedo_ss: np.ndarray,
    normal_ss: np.ndarray,
    depth_ss: np.ndarray,
    ss: int,
    z_min: float,
    z_max: float,
    dilate_px: int = 4,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Coverage-weighted supersample resolve + nearest-interior RGB edge dilation.

    Returns uint8 arrays:
      albedo_rgba: (H, W, 4)
      normal_rgba: (H, W, 4)
      depth_u8:    (H, W)
      coverage:    float fraction of non-empty pixels
    """
    H = mask_ss.shape[0] // ss
    W = mask_ss.shape[1] // ss

    weight = mask_ss.astype(np.float32)
    w_blocks = weight.reshape(H, ss, W, ss)
    w_sum = w_blocks.sum(axis=(1, 3))
    alpha_f = w_sum / float(ss * ss)
    fg = w_sum > 0.0

    # Coverage-weighted albedo (zero dark background bleeding)
    albedo_sum = (albedo_ss * weight[..., None]).reshape(H, ss, W, ss, 3).sum(axis=(1, 3))
    albedo_rgb = np.zeros((H, W, 3), dtype=np.float32)
    albedo_rgb[fg] = albedo_sum[fg] / w_sum[fg, None]

    # Coverage-weighted normal + unit renormalization
    norm_sum = (normal_ss * weight[..., None]).reshape(H, ss, W, ss, 3).sum(axis=(1, 3))
    norm_vec = np.zeros((H, W, 3), dtype=np.float32)
    norm_vec[..., 2] = 1.0  # neutral +Z normal for empty space
    if np.any(fg):
        nv = norm_sum[fg]
        nlen = np.linalg.norm(nv, axis=1, keepdims=True)
        norm_vec[fg] = nv / np.maximum(nlen, 1e-8)

    # Coverage-weighted linear depth normalized to [1, 255] on foreground, 0 on background
    z_clean = np.where(mask_ss, depth_ss, 0.0)
    z_sum = (z_clean * weight).reshape(H, ss, W, ss).sum(axis=(1, 3))
    depth_u8 = np.zeros((H, W), dtype=np.uint8)
    if np.any(fg):
        z_avg = z_sum[fg] / w_sum[fg]
        z_norm = np.clip((z_avg - z_min) / max(z_max - z_min, 1e-6), 0.0, 1.0)
        depth_u8[fg] = np.clip(np.round(1.0 + z_norm * 254.0), 1, 255).astype(np.uint8)

    # Encode normals to [0, 1] RGB
    normal_rgb = np.clip(norm_vec * 0.5 + 0.5, 0.0, 1.0)

    # RGB edge dilation into transparent border pixels to prevent dark/purple bilinear halos
    if dilate_px > 0 and np.any(fg) and not np.all(fg):
        dist, indices = distance_transform_edt(~fg, return_indices=True)
        dilate_mask = (~fg) & (dist <= float(dilate_px))
        if np.any(dilate_mask):
            ny = indices[0][dilate_mask]
            nx = indices[1][dilate_mask]
            albedo_rgb[dilate_mask] = albedo_rgb[ny, nx]
            normal_rgb[dilate_mask] = normal_rgb[ny, nx]

    alpha_u8 = np.clip(np.round(alpha_f * 255.0), 0, 255).astype(np.uint8)
    albedo_rgba = np.dstack([np.clip(np.round(albedo_rgb * 255.0), 0, 255).astype(np.uint8), alpha_u8])
    normal_rgba = np.dstack([np.clip(np.round(normal_rgb * 255.0), 0, 255).astype(np.uint8), alpha_u8])
    coverage = float(np.mean(alpha_u8 > 0))
    return albedo_rgba, normal_rgba, depth_u8, coverage


def _direction_label(index: int, total: int) -> str:
    if total == 8:
        return DIRECTION_NAMES_8[index]
    if total == 16:
        return DIRECTION_NAMES_16[index]
    return f"deg_{int(round(index * 360.0 / total)):03d}"


def write_godot_spriteframes_tres(
    output_path: Path,
    albedo_filename: str,
    normal_filename: str,
    frames_meta: List[dict],
    fps: float = 8.0,
) -> None:
    """Export Godot 4 format=3 SpriteFrames .tres using CanvasTexture (diffuse + normal)."""
    lines = [
        f'[gd_resource type="SpriteFrames" load_steps={len(frames_meta) + 4} format=3]',
        "",
        f'[ext_resource type="Texture2D" path="res://{albedo_filename}" id="1_albedo"]',
        f'[ext_resource type="Texture2D" path="res://{normal_filename}" id="2_normal"]',
        "",
        '[sub_resource type="CanvasTexture" id="CanvasTexture_impostor"]',
        'diffuse_texture = ExtResource("1_albedo")',
        'normal_texture = ExtResource("2_normal")',
        "",
    ]

    for fr in frames_meta:
        idx = fr["index"]
        x, y, w, h = fr["rect"]
        lines.extend([
            f'[sub_resource type="AtlasTexture" id="AtlasTexture_{idx:02d}"]',
            'atlas = SubResource("CanvasTexture_impostor")',
            f"region = Rect2({x}, {y}, {w}, {h})",
            "",
        ])

    frame_entries = []
    for fr in frames_meta:
        idx = fr["index"]
        frame_entries.append(
            f'{{\n"duration": 1.0,\n"texture": SubResource("AtlasTexture_{idx:02d}")\n}}'
        )

    lines.extend([
        "[resource]",
        "animations = [{",
        '"frames": [' + ", ".join(frame_entries) + "],",
        '"loop": true,',
        '"name": &"turntable",',
        f'"speed": {fps:.1f}',
        "}]",
        "",
    ])
    output_path.write_text("\n".join(lines), encoding="utf-8")


def write_preview_gif(
    frames_rgba: List[np.ndarray],
    output_path: Path,
    fps: float = 8.0,
) -> None:
    """Export animated turntable preview GIF composited over a subtle dark backdrop."""
    h, w = frames_rgba[0].shape[:2]
    # Subtle 8px checkerboard background so alpha silhouette is clear
    yy, xx = np.indices((h, w))
    checker = ((yy // 8 + xx // 8) % 2 == 0)
    bg = np.where(checker[..., None], np.array([42, 46, 54], dtype=np.float32), np.array([32, 35, 42], dtype=np.float32))

    pil_frames = []
    for rgba in frames_rgba:
        a = rgba[..., 3:4].astype(np.float32) / 255.0
        rgb = rgba[..., :3].astype(np.float32) * a + bg * (1.0 - a)
        pil_frames.append(Image.fromarray(np.clip(np.round(rgb), 0, 255).astype(np.uint8), mode="RGB"))

    duration_ms = max(20, int(round(1000.0 / max(fps, 0.5))))
    pil_frames[0].save(
        output_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=False,
    )


def bake_impostor(
    input_mesh: str,
    output_dir: str,
    angles: int = 8,
    frame_size: int = 128,
    elevation_deg: float = 25.0,
    supersample: int = 2,
    shading_mode: str = "soft",
    normal_convention: str = "opengl",
    padding: float = 0.06,
    dilate_px: int = 4,
    flat_normals: bool = False,
    double_sided: bool = False,
    columns: Optional[int] = None,
    fps: float = 8.0,
) -> dict:
    """Bake synchronized Albedo, Normal, and Depth turntable sprite sheets from a 3D mesh."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    submeshes, mesh_meta = load_and_normalize_mesh(input_mesh, flat_normals=flat_normals)
    R = mesh_meta["bounding_radius"]
    center_y = mesh_meta["center_y"]
    ortho_half = R / max(1.0 - float(padding), 0.1)

    ss = max(1, int(supersample))
    ss_res = frame_size * ss

    # Compute exact foot baseline pixel Y (invariant across all yaw angles!)
    foot_y_cam = -center_y * math.cos(math.radians(elevation_deg))
    foot_baseline_px = float((0.5 - foot_y_cam / (2.0 * ortho_half)) * frame_size)

    # Pass 1: rasterize all angles at supersampled resolution
    raw_frames = []
    global_z_min = float("inf")
    global_z_max = float("-inf")
    angle_list = [float(i * 360.0 / angles) for i in range(angles)]

    for yaw_deg in angle_list:
        mask_ss, albedo_ss, normal_ss, zbuf_ss = rasterize_orthographic_frame(
            submeshes=submeshes,
            center_y=center_y,
            ortho_half=ortho_half,
            yaw_deg=yaw_deg,
            elevation_deg=elevation_deg,
            resolution=ss_res,
            shading_mode=shading_mode,
            normal_convention=normal_convention,
            double_sided=double_sided,
        )
        if np.any(mask_ss):
            z_fg = zbuf_ss[mask_ss]
            global_z_min = min(global_z_min, float(z_fg.min()))
            global_z_max = max(global_z_max, float(z_fg.max()))
        raw_frames.append((mask_ss, albedo_ss, normal_ss, zbuf_ss))

    if not math.isfinite(global_z_min) or not math.isfinite(global_z_max):
        global_z_min, global_z_max = -R, R

    # Sheet grid layout
    cols = int(columns) if columns and columns > 0 else angles
    rows = int(math.ceil(angles / float(cols)))
    sheet_w = cols * frame_size
    sheet_h = rows * frame_size

    albedo_sheet = np.zeros((sheet_h, sheet_w, 4), dtype=np.uint8)
    normal_sheet = np.zeros((sheet_h, sheet_w, 4), dtype=np.uint8)
    depth_sheet = np.zeros((sheet_h, sheet_w), dtype=np.uint8)

    frames_rgba: List[np.ndarray] = []
    frames_meta: List[dict] = []

    for idx, (mask_ss, albedo_ss, normal_ss, zbuf_ss) in enumerate(raw_frames):
        alb_u8, nrm_u8, dep_u8, cov = downsample_and_dilate_frame(
            mask_ss=mask_ss,
            albedo_ss=albedo_ss,
            normal_ss=normal_ss,
            depth_ss=zbuf_ss,
            ss=ss,
            z_min=global_z_min,
            z_max=global_z_max,
            dilate_px=dilate_px,
        )
        r = idx // cols
        c = idx % cols
        x0 = c * frame_size
        y0 = r * frame_size

        albedo_sheet[y0 : y0 + frame_size, x0 : x0 + frame_size] = alb_u8
        normal_sheet[y0 : y0 + frame_size, x0 : x0 + frame_size] = nrm_u8
        depth_sheet[y0 : y0 + frame_size, x0 : x0 + frame_size] = dep_u8
        frames_rgba.append(alb_u8)

        frames_meta.append({
            "index": idx,
            "angle_deg": angle_list[idx],
            "direction": _direction_label(idx, angles),
            "col": c,
            "row": r,
            "rect": [x0, y0, frame_size, frame_size],
            "uv_rect": [
                round(x0 / float(sheet_w), 6),
                round(y0 / float(sheet_h), 6),
                round((x0 + frame_size) / float(sheet_w), 6),
                round((y0 + frame_size) / float(sheet_h), 6),
            ],
            "coverage": round(cov, 5),
        })

    albedo_path = out_dir / "impostor_albedo.png"
    normal_path = out_dir / "impostor_normal.png"
    depth_path = out_dir / "impostor_depth.png"
    gif_path = out_dir / "impostor_preview.gif"
    tres_path = out_dir / "impostor_frames.tres"
    manifest_path = out_dir / "impostor_manifest.json"

    Image.fromarray(albedo_sheet, mode="RGBA").save(albedo_path)
    Image.fromarray(normal_sheet, mode="RGBA").save(normal_path)
    Image.fromarray(depth_sheet, mode="L").save(depth_path)
    write_preview_gif(frames_rgba, gif_path, fps=fps)
    write_godot_spriteframes_tres(
        output_path=tres_path,
        albedo_filename=albedo_path.name,
        normal_filename=normal_path.name,
        frames_meta=frames_meta,
        fps=fps,
    )

    manifest = {
        "schema": "game-3d-to-2d-impostor-baker/v1",
        "source_mesh": str(Path(input_mesh).name),
        "mesh_stats": mesh_meta,
        "camera": {
            "projection": "orthographic",
            "elevation_deg": float(elevation_deg),
            "angles_count": int(angles),
            "angle_step_deg": round(360.0 / float(angles), 4),
            "ortho_half_extent": round(ortho_half, 6),
            "foot_baseline_px": round(foot_baseline_px, 3),
            "depth_range_cam": [round(global_z_min, 6), round(global_z_max, 6)],
        },
        "render": {
            "frame_size": int(frame_size),
            "supersample": int(ss),
            "shading_mode": shading_mode,
            "normal_convention": normal_convention,
            "dilate_px": int(dilate_px),
            "columns": cols,
            "rows": rows,
            "sheet_size": [sheet_w, sheet_h],
            "shader_uv_step": [round(1.0 / float(cols), 6), round(1.0 / float(rows), 6)],
        },
        "files": {
            "albedo": albedo_path.name,
            "normal": normal_path.name,
            "depth": depth_path.name,
            "preview_gif": gif_path.name,
            "godot_spriteframes": tres_path.name,
        },
        "frames": frames_meta,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _make_colored_box(extents: Tuple[float, float, float], translation: Tuple[float, float, float], rgba: Tuple[int, int, int, int]) -> trimesh.Trimesh:
    m = trimesh.creation.box(extents=extents)
    m.apply_translation(translation)
    m.visual.vertex_colors = np.tile(np.array(rgba, dtype=np.uint8), (len(m.vertices), 1))
    return m


def _synthesize_test_mesh(glb_path: Path) -> None:
    """Create a multi-part asymmetric colored 3D stylized watchtower/knight-bot .glb."""
    scene = trimesh.Scene()
    # Stone plinth base (warm gray)
    scene.add_geometry(_make_colored_box((1.2, 0.25, 1.2), (0.0, 0.125, 0.0), (140, 145, 155, 255)), node_name="plinth")
    # Main tower/torso body (ivory sandstone)
    scene.add_geometry(_make_colored_box((0.85, 1.2, 0.85), (0.0, 0.85, 0.0), (225, 210, 180, 255)), node_name="body")
    # Front crimson banner / visor (+Z)
    scene.add_geometry(_make_colored_box((0.42, 0.75, 0.14), (0.0, 0.90, 0.46), (215, 48, 52, 255)), node_name="front_banner")
    # Back emerald backpack / buttress (-Z)
    scene.add_geometry(_make_colored_box((0.50, 0.55, 0.24), (0.0, 0.80, -0.50), (42, 175, 95, 255)), node_name="back_pack")
    # Right-side golden shield (+X)
    scene.add_geometry(_make_colored_box((0.18, 0.60, 0.45), (0.50, 0.82, 0.05), (235, 185, 45, 255)), node_name="right_shield")
    # Left-side cobalt turret/arm (-X)
    turret = trimesh.creation.cylinder(radius=0.18, height=0.85, sections=16)
    turret.apply_translation((-0.52, 0.95, -0.05))
    turret.visual.vertex_colors = np.tile(np.array([50, 115, 225, 255], dtype=np.uint8), (len(turret.vertices), 1))
    scene.add_geometry(turret, node_name="left_turret")
    # Pitched royal-purple conical roof
    roof = trimesh.creation.cone(radius=0.68, height=0.75, sections=16)
    roof.apply_translation((0.0, 1.45, 0.0))
    roof.visual.vertex_colors = np.tile(np.array([135, 65, 195, 255], dtype=np.uint8), (len(roof.vertices), 1))
    scene.add_geometry(roof, node_name="roof")
    scene.export(str(glb_path))


def run_self_test() -> int:
    """Synthesize a multi-part 3D mesh, bake 8 angles, and validate every quantitative contract."""
    with tempfile.TemporaryDirectory(prefix="impostor_baker_selftest_") as tmp:
        tmp_dir = Path(tmp)
        mesh_path = tmp_dir / "test_tower.glb"
        out_dir = tmp_dir / "baked"
        _synthesize_test_mesh(mesh_path)

        manifest = bake_impostor(
            input_mesh=str(mesh_path),
            output_dir=str(out_dir),
            angles=8,
            frame_size=96,
            elevation_deg=25.0,
            supersample=2,
            shading_mode="soft",
            normal_convention="opengl",
        )

        albedo = np.asarray(Image.open(out_dir / "impostor_albedo.png").convert("RGBA"))
        normal = np.asarray(Image.open(out_dir / "impostor_normal.png").convert("RGBA"))
        depth = np.asarray(Image.open(out_dir / "impostor_depth.png").convert("L"))

        # 1. Verify sheet dimensions
        assert albedo.shape == (96, 96 * 8, 4), f"Unexpected albedo shape: {albedo.shape}"
        assert normal.shape == albedo.shape, f"Normal shape mismatch: {normal.shape}"
        assert depth.shape == (96, 96 * 8), f"Depth shape mismatch: {depth.shape}"

        # 2. Verify all 8 frames are non-empty and distinct across angles
        frame_coverages = []
        frames_rgb = []
        for i in range(8):
            x0, x1 = i * 96, (i + 1) * 96
            f_alb = albedo[:, x0:x1, :]
            cov = float(np.mean(f_alb[:, :, 3] > 0))
            frame_coverages.append(round(cov, 4))
            assert cov > 0.10, f"Frame {i} has too little foreground coverage: {cov}"
            frames_rgb.append(f_alb[:, :, :3].astype(np.float32))

        adj_diffs = []
        for i in range(8):
            j = (i + 1) % 8
            diff = float(np.mean(np.abs(frames_rgb[i] - frames_rgb[j])))
            adj_diffs.append(round(diff, 3))
            assert diff > 2.0, f"Adjacent frames {i} and {j} are not distinct (MAD={diff})"

        # 3. Verify normal map vectors are unit-length |N| in [0.95, 1.05] on foreground pixels
        fg_mask = normal[:, :, 3] > 0
        assert np.any(fg_mask), "No foreground pixels in normal map"
        n_xyz = (normal[fg_mask, :3].astype(np.float32) / 255.0) * 2.0 - 1.0
        n_mag = np.linalg.norm(n_xyz, axis=1)
        n_mag_min = float(n_mag.min())
        n_mag_max = float(n_mag.max())
        n_mag_mean = float(n_mag.mean())
        assert n_mag_min >= 0.95 and n_mag_max <= 1.05, (
            f"Normal vector magnitude out of [0.95, 1.05]: min={n_mag_min:.4f}, max={n_mag_max:.4f}"
        )

        # 4. Verify alpha consistency across albedo, normal, and depth
        alpha_exact_match = bool(np.array_equal(albedo[:, :, 3], normal[:, :, 3]))
        assert alpha_exact_match, "Albedo and Normal alpha channels do not match!"
        bg_depth_zero = bool(np.all(depth[albedo[:, :, 3] == 0] == 0))
        fg_depth_nonzero = bool(np.all(depth[albedo[:, :, 3] > 0] > 0))
        assert bg_depth_zero, "Depth map has non-zero pixels on transparent background!"
        assert fg_depth_nonzero, "Depth map has zero pixels on foreground silhouette!"

        # 5. Verify preview GIF, manifest JSON, and Godot 4 .tres
        gif_path = out_dir / "impostor_preview.gif"
        assert gif_path.exists() and gif_path.stat().st_size > 0, "Preview GIF missing"
        with Image.open(gif_path) as gif_img:
            gif_frames = getattr(gif_img, "n_frames", 1)
        assert gif_frames == 8, f"Expected 8 GIF frames, got {gif_frames}"

        tres_path = out_dir / "impostor_frames.tres"
        assert tres_path.exists(), "Godot .tres missing"
        tres_text = tres_path.read_text(encoding="utf-8")
        assert 'type="SpriteFrames"' in tres_text and "format=3" in tres_text, "Invalid Godot 4 SpriteFrames header"
        assert 'type="CanvasTexture"' in tres_text and "normal_texture" in tres_text, "Missing CanvasTexture normal map link"
        assert tres_text.count('type="AtlasTexture"') == 8, "Expected 8 AtlasTexture sub-resources"

        manifest_path = out_dir / "impostor_manifest.json"
        loaded_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert len(loaded_manifest["frames"]) == 8, "Manifest frames count != 8"

        metrics = {
            "status": "PASSED",
            "angles": 8,
            "frame_size": 96,
            "elevation_deg": 25.0,
            "sheet_size": [96 * 8, 96],
            "frame_coverages": frame_coverages,
            "adjacent_angle_mad_rgb": adj_diffs,
            "min_adjacent_mad_rgb": min(adj_diffs),
            "normal_magnitude": {
                "min": round(n_mag_min, 5),
                "mean": round(n_mag_mean, 5),
                "max": round(n_mag_max, 5),
            },
            "alpha_exact_match": alpha_exact_match,
            "depth_silhouette_match": bg_depth_zero and fg_depth_nonzero,
            "gif_frames": gif_frames,
            "godot_tres_atlas_count": 8,
            "foot_baseline_px": manifest["camera"]["foot_baseline_px"],
        }
        print("SELF-TEST PASSED")
        print(json.dumps(metrics, indent=2))
        return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="impostor_baker.py",
        description="Pure-Python 3D-to-2D Multi-Angle Sprite Sheet & Distant Impostor Baker.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_bake = sub.add_parser("bake", help="Bake multi-angle Albedo, Normal, and Depth sprite sheets from a 3D mesh.")
    p_bake.add_argument("input_mesh", help="Path to input .glb / .gltf / .obj mesh.")
    p_bake.add_argument("-o", "--output-dir", required=True, help="Output directory for baked sheets & metadata.")
    p_bake.add_argument("--angles", type=int, default=8, help="Number of turntable directions (e.g. 8 or 16). Default: 8.")
    p_bake.add_argument("--frame-size", type=int, default=128, help="Square frame resolution in pixels. Default: 128.")
    p_bake.add_argument("--elevation-deg", type=float, default=25.0, help="Camera pitch angle in degrees. Default: 25.")
    p_bake.add_argument("--supersample", type=int, default=2, help="SSAA factor (1=crisp pixel art, 2=smooth AA). Default: 2.")
    shade_grp = p_bake.add_mutually_exclusive_group()
    shade_grp.add_argument("--cel-shade", action="store_true", help="Apply 3-band quantized toon/cel shading to albedo.")
    shade_grp.add_argument("--unlit", action="store_true", help="Output pure unlit diffuse albedo (best for dynamic 2D/3D lighting).")
    p_bake.add_argument("--normal-convention", choices=["opengl", "directx"], default="opengl", help="Normal map Y-axis convention (opengl=+Y up for Godot/Unity, directx=-Y up for Unreal). Default: opengl.")
    p_bake.add_argument("--padding", type=float, default=0.06, help="Orthographic frame margin fraction. Default: 0.06.")
    p_bake.add_argument("--dilate-px", type=int, default=4, help="RGB edge dilation radius in pixels to prevent dark halos. Default: 4.")
    p_bake.add_argument("--flat-normals", action="store_true", help="Use flat per-face normals instead of smooth vertex normals.")
    p_bake.add_argument("--double-sided", action="store_true", help="Disable backface culling for non-manifold/thin meshes.")
    p_bake.add_argument("--columns", type=int, default=None, help="Grid columns in output sheet (default: single horizontal strip).")
    p_bake.add_argument("--fps", type=float, default=8.0, help="Playback FPS for preview GIF and Godot SpriteFrames. Default: 8.")

    sub.add_parser("self-test", help="Synthesize a test 3D mesh, bake 8 angles, and verify all metrics.")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "self-test":
        return run_self_test()

    if args.command == "bake":
        shading_mode = "cel" if args.cel_shade else ("unlit" if args.unlit else "soft")
        manifest = bake_impostor(
            input_mesh=args.input_mesh,
            output_dir=args.output_dir,
            angles=args.angles,
            frame_size=args.frame_size,
            elevation_deg=args.elevation_deg,
            supersample=args.supersample,
            shading_mode=shading_mode,
            normal_convention=args.normal_convention,
            padding=args.padding,
            dilate_px=args.dilate_px,
            flat_normals=args.flat_normals,
            double_sided=args.double_sided,
            columns=args.columns,
            fps=args.fps,
        )
        print(json.dumps(manifest, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
