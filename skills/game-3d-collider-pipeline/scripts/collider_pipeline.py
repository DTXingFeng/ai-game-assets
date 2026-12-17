#!/usr/bin/env python3
"""
game-3d-collider-pipeline: 3D Physics Collision Hull, Approximate Convex Decomposition
& Engine Collision Export (Godot 4, Unreal Engine 5, Unity PhysX).

Dependencies: numpy, scipy, trimesh (no external C++ boolean/triangulation libs required).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
import trimesh


# ---------------------------------------------------------------------------
# Mesh Loading & Basic Geometry Utilities
# ---------------------------------------------------------------------------

def load_mesh(path: str | Path) -> trimesh.Trimesh:
    """Load a 3D mesh (GLB/glTF/OBJ/STL/PLY) and flatten scenes into a single Trimesh."""
    loaded = trimesh.load(str(path), force="mesh")
    if isinstance(loaded, trimesh.Scene):
        geoms = list(loaded.dump())
        if not geoms:
            raise ValueError(f"Scene contains no mesh geometry: {path}")
        mesh = trimesh.util.concatenate(geoms)
    elif isinstance(loaded, trimesh.Trimesh):
        mesh = loaded.copy()
    else:
        raise ValueError(f"Unsupported geometry type {type(loaded)} loaded from {path}")

    if len(mesh.vertices) < 4 or len(mesh.faces) < 4:
        raise ValueError(f"Mesh has insufficient geometry ({len(mesh.vertices)} verts, {len(mesh.faces)} faces)")

    mesh.remove_unreferenced_vertices()
    return mesh


def safe_mesh_volume(mesh: trimesh.Trimesh) -> float:
    """Return positive solid volume of a mesh, falling back to convex hull if degenerate."""
    if mesh.is_watertight:
        vol = abs(float(mesh.volume))
        if vol > 1e-12:
            return vol
    # Signed volume fallback
    v0 = mesh.vertices[mesh.faces[:, 0]]
    v1 = mesh.vertices[mesh.faces[:, 1]]
    v2 = mesh.vertices[mesh.faces[:, 2]]
    signed_vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
    if abs(signed_vol) > 1e-12:
        return abs(signed_vol)
    return float(build_convex_hull_mesh(mesh.vertices).volume)


def orient_faces_outward(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Ensure all faces of a closed convex mesh have outward-pointing normals."""
    centroid = np.mean(vertices, axis=0)
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    normals = np.cross(v1 - v0, v2 - v0)
    face_centers = (v0 + v1 + v2) / 3.0
    dots = np.einsum("ij,ij->i", normals, face_centers - centroid)
    fixed = faces.copy()
    flip_mask = dots < 0.0
    if np.any(flip_mask):
        fixed[flip_mask] = fixed[flip_mask][:, [0, 2, 1]]
    return fixed


def farthest_point_sample_deterministic(points: np.ndarray, target_count: int) -> np.ndarray:
    """
    Deterministic farthest-point sampling seeded with extreme axis-aligned vertices
    to preserve silhouette extents when capping convex hull triangle budgets.
    """
    n = len(points)
    if n <= target_count:
        return points.copy()

    selected: List[int] = []
    # Seed with 6 axis-aligned extremes (min/max X, Y, Z)
    for axis in range(3):
        idx_min = int(np.argmin(points[:, axis]))
        idx_max = int(np.argmax(points[:, axis]))
        for idx in (idx_min, idx_max):
            if idx not in selected and len(selected) < target_count:
                selected.append(idx)

    if not selected:
        selected.append(0)

    min_sq_dist = np.full(n, np.inf, dtype=np.float64)
    for idx in selected:
        d2 = np.sum((points - points[idx]) ** 2, axis=1)
        min_sq_dist = np.minimum(min_sq_dist, d2)

    while len(selected) < target_count:
        next_idx = int(np.argmax(min_sq_dist))
        if min_sq_dist[next_idx] <= 1e-15:
            break
        selected.append(next_idx)
        d2 = np.sum((points - points[next_idx]) ** 2, axis=1)
        min_sq_dist = np.minimum(min_sq_dist, d2)

    return points[selected]


def build_convex_hull_mesh(
    points: np.ndarray,
    max_tris: Optional[int] = None,
) -> trimesh.Trimesh:
    """
    Build a watertight, outward-oriented convex hull Trimesh using scipy.spatial.ConvexHull.
    If max_tris is set (e.g., 128 or 255 for Unity PhysX), deterministically simplifies
    the hull vertices until face count <= max_tris while preserving convexity & watertightness.
    """
    pts = np.asarray(points, dtype=np.float64)
    pts = np.unique(np.round(pts, decimals=7), axis=0)
    if len(pts) < 4:
        raise ValueError("Need at least 4 non-coplanar points for a 3D convex hull")

    hull = ConvexHull(pts, qhull_options="QJ")
    verts_idx = hull.vertices
    remap = np.full(len(pts), -1, dtype=np.int64)
    remap[verts_idx] = np.arange(len(verts_idx), dtype=np.int64)
    hull_verts = pts[verts_idx]
    hull_faces = orient_faces_outward(hull_verts, remap[hull.simplices])

    if max_tris is not None and len(hull_faces) > max_tris:
        # Euler's formula for triangulated convex polyhedron: F <= 2V - 4 => V <= (F + 4) // 2
        target_v = max(4, (max_tris + 4) // 2)
        while len(hull_faces) > max_tris and target_v >= 4:
            sampled = farthest_point_sample_deterministic(hull_verts, target_v)
            sub_hull = ConvexHull(sampled, qhull_options="QJ")
            s_idx = sub_hull.vertices
            s_remap = np.full(len(sampled), -1, dtype=np.int64)
            s_remap[s_idx] = np.arange(len(s_idx), dtype=np.int64)
            cand_verts = sampled[s_idx]
            cand_faces = orient_faces_outward(cand_verts, s_remap[sub_hull.simplices])
            if len(cand_faces) <= max_tris:
                hull_verts = cand_verts
                hull_faces = cand_faces
                break
            target_v -= max(1, (len(cand_faces) - max_tris) // 2)

    mesh = trimesh.Trimesh(vertices=hull_verts, faces=hull_faces, process=False)
    return mesh


def verify_mesh_is_convex(mesh: trimesh.Trimesh, tol: float = 1e-4) -> bool:
    """Verify every vertex lies on or inside all face half-spaces of the mesh."""
    if len(mesh.faces) < 4 or not mesh.is_watertight:
        return False
    v0 = mesh.vertices[mesh.faces[:, 0]]
    v1 = mesh.vertices[mesh.faces[:, 1]]
    v2 = mesh.vertices[mesh.faces[:, 2]]
    normals = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    valid = norms[:, 0] > 1e-12
    normals = normals[valid] / norms[valid]
    v0 = v0[valid]
    # Max signed distance of any vertex outside any face plane
    # shape: (F, V)
    d = np.einsum("fi,vi->fv", normals, mesh.vertices) - np.einsum("fi,fi->f", normals, v0)[:, None]
    diag = float(np.linalg.norm(mesh.extents))
    return float(np.max(d)) <= tol * max(diag, 1.0)


# ---------------------------------------------------------------------------
# Subcommand 1: fit-primitives
# ---------------------------------------------------------------------------

def fit_capsule_along_axis(
    vertices: np.ndarray,
    axis: np.ndarray,
    center: np.ndarray,
) -> Dict[str, Any]:
    """
    Compute the tightest enclosing capsule along a unit axis passing through center.
    Guarantees 100% vertex enclosure.
    """
    u = axis / np.linalg.norm(axis)
    rel = vertices - center
    t = rel @ u
    perp = rel - np.outer(t, u)
    r_perp = np.linalg.norm(perp, axis=1)
    radius = float(np.max(r_perp))
    if radius < 1e-9:
        radius = 1e-6

    # Tightest hemisphere endpoints along axis for this radius
    rad_slack = np.sqrt(np.maximum(0.0, radius * radius - r_perp * r_perp))
    t_min = float(np.min(t + rad_slack))
    t_max = float(np.max(t - rad_slack))

    if t_max < t_min:
        t_mid = 0.5 * (t_min + t_max)
        t_min = t_mid
        t_max = t_mid

    # Exact verification of vertex-to-segment distance; expand radius if clamped
    p0 = center + t_min * u
    p1 = center + t_max * u
    seg = p1 - p0
    seg_len_sq = float(np.dot(seg, seg))
    if seg_len_sq > 1e-12:
        proj = np.clip(((vertices - p0) @ seg) / seg_len_sq, 0.0, 1.0)
        closest = p0 + np.outer(proj, seg)
    else:
        closest = np.broadcast_to(p0, vertices.shape)
    max_dist = float(np.max(np.linalg.norm(vertices - closest, axis=1)))
    if max_dist > radius:
        radius = max_dist

    cylinder_height = max(0.0, t_max - t_min)
    total_height = cylinder_height + 2.0 * radius
    volume = math.pi * (radius ** 2) * cylinder_height + (4.0 / 3.0) * math.pi * (radius ** 3)
    cap_center = 0.5 * (p0 + p1)

    return {
        "center": [round(float(x), 6) for x in cap_center],
        "axis": [round(float(x), 6) for x in u],
        "endpoint_a": [round(float(x), 6) for x in p0],
        "endpoint_b": [round(float(x), 6) for x in p1],
        "radius": round(float(radius), 6),
        "cylinder_height": round(float(cylinder_height), 6),
        "total_height": round(float(total_height), 6),
        "volume": round(float(volume), 6),
    }


def compute_primitive_fits(
    mesh: trimesh.Trimesh,
    primitive_threshold: float = 0.65,
) -> Dict[str, Any]:
    """
    Compute AABB, OBB, Bounding Sphere, and Capsule fits with volume-efficiency ratios,
    and recommend the cheapest engine collider.
    """
    mesh_vol = safe_mesh_volume(mesh)
    hull_mesh = build_convex_hull_mesh(mesh.vertices)
    hull_vol = float(hull_mesh.volume)

    # 1. AABB
    bmin, bmax = mesh.bounds
    aabb_extents = bmax - bmin
    aabb_center = 0.5 * (bmin + bmax)
    aabb_vol = float(np.prod(aabb_extents))
    aabb_info = {
        "type": "aabb",
        "center": [round(float(x), 6) for x in aabb_center],
        "extents": [round(float(x), 6) for x in aabb_extents],
        "half_extents": [round(float(x) * 0.5, 6) for x in aabb_extents],
        "volume": round(aabb_vol, 6),
        "volume_efficiency": round(min(1.0, mesh_vol / max(aabb_vol, 1e-12)), 6),
        "excess_volume_ratio": round(aabb_vol / max(mesh_vol, 1e-12), 6),
        "godot_shape": "BoxShape3D",
        "unity_collider": "BoxCollider",
        "unreal_prefix": "UBX_",
    }

    # 2. OBB
    obb = mesh.bounding_box_oriented
    obb_vol = float(obb.volume)
    obb_transform = np.array(obb.primitive.transform, dtype=np.float64)
    obb_extents = np.array(obb.primitive.extents, dtype=np.float64)
    if obb_vol > aabb_vol * 1.0001:
        obb_vol = aabb_vol
        obb_extents = aabb_extents.copy()
        obb_transform = np.eye(4, dtype=np.float64)
        obb_transform[:3, 3] = aabb_center

    rot_mat = obb_transform[:3, :3]
    # Ensure proper right-handed rotation matrix (det = +1)
    if np.linalg.det(rot_mat) < 0:
        rot_mat = rot_mat.copy()
        rot_mat[:, 0] *= -1.0
    quat_xyzw = Rotation.from_matrix(rot_mat).as_quat()
    obb_info = {
        "type": "obb",
        "center": [round(float(x), 6) for x in obb_transform[:3, 3]],
        "extents": [round(float(x), 6) for x in obb_extents],
        "half_extents": [round(float(x) * 0.5, 6) for x in obb_extents],
        "quaternion_xyzw": [round(float(x), 6) for x in quat_xyzw],
        "volume": round(obb_vol, 6),
        "volume_efficiency": round(min(1.0, mesh_vol / max(obb_vol, 1e-12)), 6),
        "excess_volume_ratio": round(obb_vol / max(mesh_vol, 1e-12), 6),
        "godot_shape": "BoxShape3D",
        "unity_collider": "BoxCollider",
        "unreal_prefix": "UBX_",
    }

    # 3. Bounding Sphere
    bs = mesh.bounding_sphere
    bs_radius = float(bs.primitive.radius)
    bs_center = np.array(bs.primitive.center, dtype=np.float64)
    bs_vol = (4.0 / 3.0) * math.pi * (bs_radius ** 3)
    sphere_info = {
        "type": "sphere",
        "center": [round(float(x), 6) for x in bs_center],
        "radius": round(bs_radius, 6),
        "volume": round(bs_vol, 6),
        "volume_efficiency": round(min(1.0, mesh_vol / max(bs_vol, 1e-12)), 6),
        "excess_volume_ratio": round(bs_vol / max(mesh_vol, 1e-12), 6),
        "godot_shape": "SphereShape3D",
        "unity_collider": "SphereCollider",
        "unreal_prefix": "USP_",
    }

    # 4. Capsule (test all 3 OBB principal axes + world axes, pick minimum volume)
    candidate_axes = [
        rot_mat[:, 0],
        rot_mat[:, 1],
        rot_mat[:, 2],
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
    ]
    best_cap: Optional[Dict[str, Any]] = None
    obb_center = obb_transform[:3, 3]
    for ax in candidate_axes:
        if np.linalg.norm(ax) < 1e-9:
            continue
        cap = fit_capsule_along_axis(mesh.vertices, ax, obb_center)
        if best_cap is None or cap["volume"] < best_cap["volume"]:
            best_cap = cap
    assert best_cap is not None
    cap_vol = best_cap["volume"]
    capsule_info = {
        "type": "capsule",
        **best_cap,
        "volume_efficiency": round(min(1.0, mesh_vol / max(cap_vol, 1e-12)), 6),
        "excess_volume_ratio": round(cap_vol / max(mesh_vol, 1e-12), 6),
        "godot_shape": "CapsuleShape3D",
        "unity_collider": "CapsuleCollider",
        "unreal_prefix": "UCP_",
    }

    primitives = {
        "sphere": sphere_info,
        "capsule": capsule_info,
        "aabb": aabb_info,
        "obb": obb_info,
    }

    # Rank primitives by volume efficiency descending, with physics cost tie-break
    physics_cost = {"sphere": 1, "capsule": 2, "aabb": 3, "obb": 4}
    ranked = sorted(
        primitives.values(),
        key=lambda p: (-p["volume_efficiency"], physics_cost[p["type"]]),
    )
    best_prim = ranked[0]

    # Prefer cheaper primitive if within 5% efficiency of best primitive
    chosen_prim = best_prim
    for cand in ranked:
        if (
            cand["volume_efficiency"] >= best_prim["volume_efficiency"] - 0.05
            and physics_cost[cand["type"]] < physics_cost[chosen_prim["type"]]
        ):
            chosen_prim = cand

    single_hull_eff = min(1.0, mesh_vol / max(hull_vol, 1e-12))
    if chosen_prim["volume_efficiency"] >= primitive_threshold:
        recommendation = {
            "strategy": "primitive",
            "recommended_primitive": chosen_prim["type"],
            "reason": (
                f"{chosen_prim['type'].upper()} achieves {chosen_prim['volume_efficiency']*100:.1f}% "
                f"volume efficiency (>= {primitive_threshold*100:.0f}% threshold) with lowest runtime physics cost."
            ),
        }
    elif single_hull_eff >= 0.85:
        recommendation = {
            "strategy": "single_convex_hull",
            "recommended_primitive": None,
            "reason": (
                f"Best primitive ({best_prim['type'].upper()}) is {best_prim['volume_efficiency']*100:.1f}% efficient, "
                f"but single convex hull is {single_hull_eff*100:.1f}% efficient; use a single convex hull."
            ),
        }
    else:
        recommendation = {
            "strategy": "convex_decomposition",
            "recommended_primitive": None,
            "reason": (
                f"Mesh is strongly concave (single convex hull efficiency {single_hull_eff*100:.1f}%, "
                f"best primitive {best_prim['type'].upper()} {best_prim['volume_efficiency']*100:.1f}%); "
                f"run `decompose` to build compound convex hulls."
            ),
        }

    return {
        "mesh_stats": {
            "vertices": int(len(mesh.vertices)),
            "faces": int(len(mesh.faces)),
            "is_watertight": bool(mesh.is_watertight),
            "mesh_volume": round(mesh_vol, 6),
            "single_convex_hull_volume": round(hull_vol, 6),
            "single_convex_hull_tris": int(len(hull_mesh.faces)),
            "single_convex_hull_efficiency": round(single_hull_eff, 6),
        },
        "primitives": primitives,
        "ranked_by_efficiency": [p["type"] for p in ranked],
        "recommendation": recommendation,
    }


def make_primitive_mesh(fit_result: Dict[str, Any], prim_type: str) -> trimesh.Trimesh:
    """Create a 3D mesh for the chosen primitive collider (for UBX_/USP_/UCP_ or -colonly export)."""
    p = fit_result["primitives"][prim_type]
    if prim_type == "aabb":
        m = trimesh.creation.box(extents=p["extents"])
        m.apply_translation(p["center"])
        return m
    if prim_type == "obb":
        m = trimesh.creation.box(extents=p["extents"])
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = Rotation.from_quat(p["quaternion_xyzw"]).as_matrix()
        T[:3, 3] = p["center"]
        m.apply_transform(T)
        return m
    if prim_type == "sphere":
        m = trimesh.creation.icosphere(subdivisions=2, radius=p["radius"])
        m.apply_translation(p["center"])
        return m
    if prim_type == "capsule":
        m = trimesh.creation.capsule(height=max(1e-5, p["cylinder_height"]), radius=p["radius"], count=[8, 12])
        # trimesh capsule is aligned along +Z; rotate +Z -> axis
        z_axis = np.array([0.0, 0.0, 1.0])
        target = np.array(p["axis"], dtype=np.float64)
        target /= np.linalg.norm(target)
        dot = float(np.clip(np.dot(z_axis, target), -1.0, 1.0))
        T = np.eye(4, dtype=np.float64)
        if dot < -0.999999:
            T[:3, :3] = Rotation.from_rotvec(np.array([math.pi, 0.0, 0.0])).as_matrix()
        elif dot < 0.999999:
            rot_axis = np.cross(z_axis, target)
            rot_axis /= np.linalg.norm(rot_axis)
            angle = math.acos(dot)
            T[:3, :3] = Rotation.from_rotvec(rot_axis * angle).as_matrix()
        T[:3, 3] = p["center"]
        m.apply_transform(T)
        return m
    raise ValueError(f"Unknown primitive type: {prim_type}")


# ---------------------------------------------------------------------------
# Subcommand 2: decompose (Deterministic Concavity-Driven Recursive Plane Splitting)
# ---------------------------------------------------------------------------

def clip_mesh_halfspace(
    vertices: np.ndarray,
    faces: np.ndarray,
    normal: np.ndarray,
    offset: float,
    eps: float = 1e-7,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Pure-NumPy exact triangle-plane clipper keeping the half-space (x · normal >= offset).
    Preserves exact cross-section vertices on the cutting plane without needing external
    polygon triangulation libraries.
    """
    d = vertices @ normal - offset
    d0 = d[faces[:, 0]]
    d1 = d[faces[:, 1]]
    d2 = d[faces[:, 2]]

    in0 = d0 >= -eps
    in1 = d1 >= -eps
    in2 = d2 >= -eps
    n_in = in0.astype(np.int32) + in1.astype(np.int32) + in2.astype(np.int32)

    out_tris: List[np.ndarray] = []

    # Case 3: all vertices inside
    mask3 = n_in == 3
    if np.any(mask3):
        out_tris.append(vertices[faces[mask3]])

    # Case 1: 1 vertex inside, 2 outside -> 1 clipped triangle
    mask1 = n_in == 1
    if np.any(mask1):
        f1 = faces[mask1]
        in_flags = np.stack([in0[mask1], in1[mask1], in2[mask1]], axis=1)
        # Roll each triangle so the inside vertex is at index 0
        rolled = np.empty_like(f1)
        for shift in range(3):
            m = in_flags[:, shift]
            if np.any(m):
                rolled[m] = np.roll(f1[m], -shift, axis=1)
        v0 = vertices[rolled[:, 0]]
        v1 = vertices[rolled[:, 1]]
        v2 = vertices[rolled[:, 2]]
        s0 = d[rolled[:, 0]]
        s1 = d[rolled[:, 1]]
        s2 = d[rolled[:, 2]]
        t01 = np.clip(s0 / np.where(np.abs(s0 - s1) > 1e-12, s0 - s1, 1.0), 0.0, 1.0)[:, None]
        t02 = np.clip(s0 / np.where(np.abs(s0 - s2) > 1e-12, s0 - s2, 1.0), 0.0, 1.0)[:, None]
        p01 = v0 + t01 * (v1 - v0)
        p02 = v0 + t02 * (v2 - v0)
        out_tris.append(np.stack([v0, p01, p02], axis=1))

    # Case 2: 2 vertices inside, 1 outside -> 2 clipped triangles
    mask2 = n_in == 2
    if np.any(mask2):
        f2 = faces[mask2]
        out_flags = np.stack([~in0[mask2], ~in1[mask2], ~in2[mask2]], axis=1)
        # Roll each triangle so the outside vertex is at index 2
        rolled = np.empty_like(f2)
        for out_idx in range(3):
            m = out_flags[:, out_idx]
            if np.any(m):
                rolled[m] = np.roll(f2[m], 2 - out_idx, axis=1)
        v0 = vertices[rolled[:, 0]]
        v1 = vertices[rolled[:, 1]]
        v2 = vertices[rolled[:, 2]]
        s0 = d[rolled[:, 0]]
        s1 = d[rolled[:, 1]]
        s2 = d[rolled[:, 2]]
        t02 = np.clip(s0 / np.where(np.abs(s0 - s2) > 1e-12, s0 - s2, 1.0), 0.0, 1.0)[:, None]
        t12 = np.clip(s1 / np.where(np.abs(s1 - s2) > 1e-12, s1 - s2, 1.0), 0.0, 1.0)[:, None]
        p02 = v0 + t02 * (v2 - v0)
        p12 = v1 + t12 * (v2 - v1)
        out_tris.append(np.stack([v0, v1, p12], axis=1))
        out_tris.append(np.stack([v0, p12, p02], axis=1))

    if not out_tris:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int64)

    tris = np.concatenate(out_tris, axis=0)  # (T, 3, 3)
    # Remove degenerate zero-area triangles
    areas = 0.5 * np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
    tris = tris[areas > 1e-12]
    if len(tris) == 0:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int64)

    flat = tris.reshape(-1, 3)
    quant = np.round(flat, decimals=6)
    _, unique_idx, inv = np.unique(quant, axis=0, return_index=True, return_inverse=True)
    new_verts = flat[unique_idx]
    new_faces = inv.reshape(-1, 3)
    # Remove triangles with duplicate vertex indices after quantization
    valid_f = (new_faces[:, 0] != new_faces[:, 1]) & (new_faces[:, 1] != new_faces[:, 2]) & (new_faces[:, 0] != new_faces[:, 2])
    return new_verts, new_faces[valid_f]


def sample_interior_voxels(mesh: trimesh.Trimesh, resolution: int = 24) -> Tuple[np.ndarray, float]:
    """
    Sample deterministic interior solid voxel centers for exact additive volume tracking
    across arbitrary recursive binary plane splits (watertight meshes).
    """
    if not mesh.is_watertight:
        return np.empty((0, 3), dtype=np.float64), 0.0
    max_extent = float(np.max(mesh.extents))
    pitch = max_extent / float(resolution)
    if pitch <= 1e-9:
        return np.empty((0, 3), dtype=np.float64), 0.0
    try:
        vg = mesh.voxelized(pitch=pitch).fill()
        pts = np.asarray(vg.points, dtype=np.float64)
        if len(pts) == 0:
            return np.empty((0, 3), dtype=np.float64), 0.0
        # Calibrate per-voxel volume so sum matches exact mesh volume
        voxel_vol = safe_mesh_volume(mesh) / float(len(pts))
        return pts, voxel_vol
    except Exception:
        return np.empty((0, 3), dtype=np.float64), 0.0


def compute_part_concavity(
    vertices: np.ndarray,
    faces: np.ndarray,
    interior_pts: np.ndarray,
    voxel_vol: float,
    root_diag: float,
    rv_k: float = 0.3,
) -> Dict[str, Any]:
    """
    Compute CoACD-inspired collision-aware concavity:
      C = max(H_surface_to_hull / diag, k * R_v / diag)
    where H_surface_to_hull is exact max depth of surface points inside the convex hull,
    and R_v = (3 * (V_hull - V_part) / (4*pi))^(1/3).
    """
    hull = ConvexHull(vertices, qhull_options="QJ")
    hull_vol = float(hull.volume)

    # Surface points = vertices + triangle centroids
    centroids = np.mean(vertices[faces], axis=1)
    surf_pts = np.vstack([vertices, centroids])

    # hull.equations: shape (F_hull, 4), [nx, ny, nz, d] with n·x + d <= 0 inside hull
    eq = hull.equations
    signed = -(surf_pts @ eq[:, :3].T + eq[:, 3][None, :])  # positive inside hull
    depth_to_hull = np.min(signed, axis=1)
    deepest_idx = int(np.argmax(depth_to_hull))
    max_depth = max(0.0, float(depth_to_hull[deepest_idx]))
    deepest_pt = surf_pts[deepest_idx]
    h_norm = max_depth / max(root_diag, 1e-12)

    if len(interior_pts) > 0 and voxel_vol > 0.0:
        part_vol = float(len(interior_pts)) * voxel_vol
        v_diff = max(0.0, hull_vol - part_vol)
        rv = ((3.0 * v_diff) / (4.0 * math.pi)) ** (1.0 / 3.0)
        rv_norm = rv / max(root_diag, 1e-12)
        vol_waste_ratio = v_diff / max(hull_vol, 1e-12)
    else:
        part_vol = hull_vol
        rv_norm = 0.0
        vol_waste_ratio = 0.0

    concavity = max(h_norm, rv_k * rv_norm, 0.25 * vol_waste_ratio)
    return {
        "concavity": concavity,
        "h_norm": h_norm,
        "rv_norm": rv_norm,
        "hull_volume": hull_vol,
        "part_volume": part_vol,
        "deepest_point": deepest_pt,
        "max_depth": max_depth,
    }


def split_disconnected_components(
    vertices: np.ndarray,
    faces: np.ndarray,
    interior_pts: np.ndarray,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Split a sub-mesh into disconnected vertex-connected components using SciPy csgraph."""
    n_verts = len(vertices)
    if n_verts < 4 or len(faces) < 4:
        return [(vertices, faces, interior_pts)]

    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    row = np.concatenate([edges[:, 0], edges[:, 1]])
    col = np.concatenate([edges[:, 1], edges[:, 0]])
    adj = csr_matrix((np.ones(len(row), dtype=np.int8), (row, col)), shape=(n_verts, n_verts))
    n_comp, labels = connected_components(adj, directed=False)
    if n_comp <= 1:
        return [(vertices, faces, interior_pts)]

    face_labels = labels[faces[:, 0]]
    comp_meshes: List[Tuple[np.ndarray, np.ndarray, Tuple[np.ndarray, np.ndarray]]] = []
    for cid in range(n_comp):
        f_mask = face_labels == cid
        if int(np.sum(f_mask)) < 4:
            continue
        sub_f = faces[f_mask]
        uniq_v, inv = np.unique(sub_f.ravel(), return_inverse=True)
        if len(uniq_v) < 4:
            continue
        cv = vertices[uniq_v]
        cf = inv.reshape(-1, 3)
        comp_meshes.append((cv, cf, (np.min(cv, axis=0), np.max(cv, axis=0))))

    if len(comp_meshes) <= 1:
        return [(vertices, faces, interior_pts)]

    result: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    if len(interior_pts) > 0:
        assigned: List[List[np.ndarray]] = [[] for _ in comp_meshes]
        for pt in interior_pts:
            best_i = 0
            best_d = float("inf")
            for i, (_, _, (bmin, bmax)) in enumerate(comp_meshes):
                clamped = np.clip(pt, bmin, bmax)
                dist = float(np.sum((pt - clamped) ** 2))
                if dist < best_d:
                    best_d = dist
                    best_i = i
            assigned[best_i].append(pt)
        for i, (cv, cf, _) in enumerate(comp_meshes):
            pts_i = np.array(assigned[i], dtype=np.float64) if assigned[i] else np.empty((0, 3), dtype=np.float64)
            result.append((cv, cf, pts_i))
    else:
        for cv, cf, _ in comp_meshes:
            result.append((cv, cf, np.empty((0, 3), dtype=np.float64)))
    return result


def candidate_plane_normals(vertices: np.ndarray) -> List[np.ndarray]:
    """Deterministic set of candidate cutting normals: world axes + PCA principal axes + 45° diagonals."""
    raw_axes: List[np.ndarray] = [
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
    ]
    # Add PCA axes
    centered = vertices - np.mean(vertices, axis=0)
    cov = centered.T @ centered
    eigvals, eigvecs = np.linalg.eigh(cov)
    for idx in np.argsort(eigvals)[::-1]:
        raw_axes.append(eigvecs[:, idx])

    # Add 6 primary 45-degree diagonals for angled/chamfered concavities
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    raw_axes.extend([
        np.array([inv_sqrt2, inv_sqrt2, 0.0]),
        np.array([inv_sqrt2, -inv_sqrt2, 0.0]),
        np.array([inv_sqrt2, 0.0, inv_sqrt2]),
        np.array([inv_sqrt2, 0.0, -inv_sqrt2]),
        np.array([0.0, inv_sqrt2, inv_sqrt2]),
        np.array([0.0, inv_sqrt2, -inv_sqrt2]),
    ])

    unique_axes: List[np.ndarray] = []
    for ax in raw_axes:
        norm = float(np.linalg.norm(ax))
        if norm < 1e-9:
            continue
        u = ax / norm
        # Canonicalize sign deterministically
        for c in u:
            if abs(c) > 1e-6:
                if c < 0:
                    u = -u
                break
        if not any(abs(float(np.dot(u, existing))) > 0.985 for existing in unique_axes):
            unique_axes.append(u)
    return unique_axes


def _fast_point_concavity(pts: np.ndarray, hull: ConvexHull, root_diag: float) -> float:
    """Fast normalized surface-to-hull max depth for candidate plane scoring."""
    eq = hull.equations
    signed = -(pts @ eq[:, :3].T + eq[:, 3][None, :])
    return max(0.0, float(np.max(np.min(signed, axis=1)))) / max(root_diag, 1e-12)


def find_best_splitting_plane(
    vertices: np.ndarray,
    faces: np.ndarray,
    deepest_point: np.ndarray,
    parent_hull_vol: float,
    parent_concavity: float,
    root_diag: float,
) -> Optional[Tuple[np.ndarray, float, float]]:
    """
    Search deterministic candidate planes (world, PCA, diagonals; offsets at deepest concave
    point + quantiles) and select the plane minimizing combined child convex-hull volume
    (including disconnected-component separation) and residual surface concavity.
    """
    axes = candidate_plane_normals(vertices)
    best_score = float("inf")
    best_plane: Optional[Tuple[np.ndarray, float, float]] = None

    # Precompute triangle edge midpoints & centroids for fast crossing approximation
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    sample_pts = np.unique(
        np.round(np.vstack([vertices, 0.5 * (v0 + v1), 0.5 * (v1 + v2), 0.5 * (v2 + v0)]), decimals=5),
        axis=0,
    )
    if len(sample_pts) > 1500:
        step = max(1, len(sample_pts) // 1500)
        sample_pts = sample_pts[::step]

    # Phase A: Exact component-aware clipping along the 3 principal/world axes
    # (immediately catches arches, bridges, U-frames, and multi-pillar splits!)
    for axis in axes[:3]:
        proj_v = vertices @ axis
        p_min, p_max = float(np.min(proj_v)), float(np.max(proj_v))
        span = p_max - p_min
        if span < 1e-6:
            continue
        raw_offs = [
            float(deepest_point @ axis),
            *[p_min + q * span for q in (0.20, 0.35, 0.50, 0.65, 0.80)],
        ]
        cand_offs: List[float] = []
        for off in raw_offs:
            if p_min + 0.04 * span <= off <= p_max - 0.04 * span:
                if not any(abs(off - o) < 0.02 * span for o in cand_offs):
                    cand_offs.append(off)

        for off in cand_offs:
            vp, fp = clip_mesh_halfspace(vertices, faces, axis, off)
            vn, fn = clip_mesh_halfspace(vertices, faces, -axis, -off)
            if len(vp) < 4 or len(fp) < 4 or len(vn) < 4 or len(fn) < 4:
                continue
            comp_vol = 0.0
            max_c = 0.0
            n_comps = 0
            valid_split = True
            for cv_all, cf_all in ((vp, fp), (vn, fn)):
                comps = split_disconnected_components(cv_all, cf_all, np.empty((0, 3)))
                for cv, cf, _ in comps:
                    try:
                        h = ConvexHull(cv, qhull_options="QJ")
                        comp_vol += float(h.volume)
                        max_c = max(max_c, _fast_point_concavity(cv, h, root_diag))
                        n_comps += 1
                    except Exception:
                        valid_split = False
                        break
            if not valid_split or n_comps < 2:
                continue
            vol_ratio = comp_vol / max(parent_hull_vol, 1e-12)
            conc_ratio = max_c / max(parent_concavity, 1e-6)
            score = vol_ratio + 0.02 * conc_ratio
            if score < best_score - 1e-6:
                best_score = score
                best_plane = (axis, off, comp_vol)

    # Precompute unique mesh edges for exact plane-crossing intersection points in Phase B
    raw_edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    raw_edges = np.sort(raw_edges, axis=1)
    uniq_edges = np.unique(raw_edges, axis=0)
    ea_idx = uniq_edges[:, 0]
    eb_idx = uniq_edges[:, 1]

    # Phase B: Exact edge-crossing scan across all candidate axes & quantile offsets
    for axis in axes:
        v_proj = vertices @ axis
        p_min = float(np.min(v_proj))
        p_max = float(np.max(v_proj))
        span = p_max - p_min
        if span < 1e-6:
            continue

        deep_proj = float(deepest_point @ axis)
        raw_offsets = [
            deep_proj,
            0.5 * (p_min + p_max),
            *[p_min + q * span for q in (0.20, 0.35, 0.50, 0.65, 0.80)],
        ]
        offsets: List[float] = []
        margin = 0.04 * span
        for off in raw_offsets:
            if p_min + margin <= off <= p_max - margin:
                if not any(abs(off - o) < 0.02 * span for o in offsets):
                    offsets.append(off)

        eps = 1e-5 * span
        da = v_proj[ea_idx]
        db = v_proj[eb_idx]
        for off in offsets:
            cross_mask = ((da < off - eps) & (db > off + eps)) | ((db < off - eps) & (da > off + eps))
            if np.any(cross_mask):
                ca = da[cross_mask]
                cb = db[cross_mask]
                t = ((off - ca) / (cb - ca))[:, None]
                va = vertices[ea_idx[cross_mask]]
                vb = vertices[eb_idx[cross_mask]]
                cross_pts = va + t * (vb - va)
                pos_pts = np.vstack([vertices[v_proj >= off - eps], cross_pts])
                neg_pts = np.vstack([vertices[v_proj <= off + eps], cross_pts])
            else:
                pos_pts = vertices[v_proj >= off - eps]
                neg_pts = vertices[v_proj <= off + eps]

            if len(pos_pts) < 4 or len(neg_pts) < 4:
                continue
            try:
                h_pos = ConvexHull(pos_pts, qhull_options="QJ")
                h_neg = ConvexHull(neg_pts, qhull_options="QJ")
                v_pos = float(h_pos.volume)
                v_neg = float(h_neg.volume)
                c_max = max(
                    _fast_point_concavity(pos_pts, h_pos, root_diag),
                    _fast_point_concavity(neg_pts, h_neg, root_diag),
                )
            except Exception:
                continue

            total_vol = v_pos + v_neg
            vol_ratio = total_vol / max(parent_hull_vol, 1e-12)
            conc_ratio = c_max / max(parent_concavity, 1e-6)
            score = vol_ratio + 0.02 * conc_ratio
            if score < best_score - 1e-6:
                best_score = score
                best_plane = (axis, off, total_vol)

    return best_plane


def decompose_mesh(
    mesh: trimesh.Trimesh,
    threshold: float = 0.05,
    max_hulls: int = 16,
    max_hull_tris: int = 128,
    max_depth: int = 6,
    voxel_resolution: int = 24,
) -> Dict[str, Any]:
    """
    Perform deterministic concavity-driven recursive binary plane splitting +
    scipy.spatial.ConvexHull approximate convex decomposition.
    """
    if max_hull_tris < 4:
        raise ValueError("--max-hull-tris must be >= 4")

    mesh_vol = safe_mesh_volume(mesh)
    root_diag = float(np.linalg.norm(mesh.extents))
    single_hull = build_convex_hull_mesh(mesh.vertices)
    single_hull_vol = float(single_hull.volume)

    interior_pts, voxel_vol = sample_interior_voxels(mesh, resolution=voxel_resolution)

    root_verts = np.asarray(mesh.vertices, dtype=np.float64)
    root_faces = np.asarray(mesh.faces, dtype=np.int64)
    root_concavity_info = compute_part_concavity(root_verts, root_faces, interior_pts, voxel_vol, root_diag)

    # Priority queue of parts: list of dicts sorted by concavity * hull_volume (split worst first)
    def make_node(v: np.ndarray, f: np.ndarray, ipts: np.ndarray, depth: int) -> Optional[Dict[str, Any]]:
        if len(v) < 4 or len(f) < 4:
            return None
        try:
            cinfo = compute_part_concavity(v, f, ipts, voxel_vol, root_diag)
        except Exception:
            return None
        return {
            "vertices": v,
            "faces": f,
            "interior_pts": ipts,
            "depth": depth,
            **cinfo,
        }

    root_node = make_node(root_verts, root_faces, interior_pts, 0)
    if root_node is None:
        raise RuntimeError("Failed to initialize root mesh for convex decomposition")

    active_parts: List[Dict[str, Any]] = [root_node]

    while len(active_parts) < max_hulls:
        # Pick the most concave splittable part
        candidates = [
            (idx, p)
            for idx, p in enumerate(active_parts)
            if p["concavity"] > threshold and p["depth"] < max_depth
        ]
        if not candidates:
            break

        # Highest concavity first (tie-break by hull_volume descending)
        candidates.sort(key=lambda item: (-item[1]["concavity"], -item[1]["hull_volume"]))
        split_done = False

        for idx, part in candidates:
            # First check for disconnected components (exact zero-cost split)
            comps = split_disconnected_components(part["vertices"], part["faces"], part["interior_pts"])
            if len(comps) > 1 and len(active_parts) - 1 + len(comps) <= max_hulls:
                new_nodes = []
                for cv, cf, cipts in comps:
                    nd = make_node(cv, cf, cipts, part["depth"] + 1)
                    if nd is not None:
                        new_nodes.append(nd)
                if len(new_nodes) >= 2:
                    active_parts.pop(idx)
                    active_parts.extend(new_nodes)
                    split_done = True
                    break

            # Otherwise find best cutting plane
            plane = find_best_splitting_plane(
                part["vertices"],
                part["faces"],
                part["deepest_point"],
                part["hull_volume"],
                part["concavity"],
                root_diag,
            )
            if plane is None:
                part["depth"] = max_depth  # mark unsplittable
                continue

            axis, offset, _ = plane

            v_pos, f_pos = clip_mesh_halfspace(part["vertices"], part["faces"], axis, offset)
            v_neg, f_neg = clip_mesh_halfspace(part["vertices"], part["faces"], -axis, -offset)

            if len(part["interior_pts"]) > 0:
                proj_i = part["interior_pts"] @ axis
                ipts_pos = part["interior_pts"][proj_i >= offset]
                ipts_neg = part["interior_pts"][proj_i < offset]
            else:
                ipts_pos = np.empty((0, 3), dtype=np.float64)
                ipts_neg = np.empty((0, 3), dtype=np.float64)

            # Immediately expand any newly disconnected components (e.g., arch pillars)
            children: List[Dict[str, Any]] = []
            for cv_all, cf_all, ci_all in ((v_pos, f_pos, ipts_pos), (v_neg, f_neg, ipts_neg)):
                if len(cv_all) < 4 or len(cf_all) < 4:
                    continue
                sub_comps = split_disconnected_components(cv_all, cf_all, ci_all)
                for cv, cf, cipts in sub_comps:
                    nd = make_node(cv, cf, cipts, part["depth"] + 1)
                    if nd is not None:
                        children.append(nd)

            if len(children) < 2 or (len(active_parts) - 1 + len(children) > max_hulls):
                part["depth"] = max_depth
                continue

            total_child_vol = sum(c["hull_volume"] for c in children)
            max_child_conc = max(c["concavity"] for c in children)

            # Accept split if total hull volume decreased OR structural cut reduced concavity without inflating volume
            if (total_child_vol < 0.99 * part["hull_volume"]) or (
                max_child_conc < 0.92 * part["concavity"] and total_child_vol <= 1.005 * part["hull_volume"]
            ):
                active_parts.pop(idx)
                active_parts.extend(children)
                split_done = True
                break
            else:
                part["depth"] = max_depth

        if not split_done:
            break

    # Post-merge pass: greedily merge touching parts if merged concavity stays <= threshold
    merged = True
    while merged and len(active_parts) > 1:
        merged = False
        best_pair: Optional[Tuple[int, int, Dict[str, Any]]] = None
        best_merge_conc = float("inf")
        tol_box = 0.01 * root_diag
        for i in range(len(active_parts)):
            bmin_i = np.min(active_parts[i]["vertices"], axis=0) - tol_box
            bmax_i = np.max(active_parts[i]["vertices"], axis=0) + tol_box
            for j in range(i + 1, len(active_parts)):
                bmin_j = np.min(active_parts[j]["vertices"], axis=0)
                bmax_j = np.max(active_parts[j]["vertices"], axis=0)
                if np.any(bmax_i < bmin_j) or np.any(bmax_j < bmin_i):
                    continue
                v_cat = np.vstack([active_parts[i]["vertices"], active_parts[j]["vertices"]])
                f_cat = np.vstack([
                    active_parts[i]["faces"],
                    active_parts[j]["faces"] + len(active_parts[i]["vertices"]),
                ])
                if len(active_parts[i]["interior_pts"]) > 0 or len(active_parts[j]["interior_pts"]) > 0:
                    i_cat = np.vstack([active_parts[i]["interior_pts"], active_parts[j]["interior_pts"]])
                else:
                    i_cat = np.empty((0, 3), dtype=np.float64)
                cand = make_node(v_cat, f_cat, i_cat, max(active_parts[i]["depth"], active_parts[j]["depth"]))
                if cand is None:
                    continue
                vol_sum = active_parts[i]["hull_volume"] + active_parts[j]["hull_volume"]
                if cand["concavity"] <= threshold and cand["hull_volume"] <= vol_sum * 1.02:
                    if cand["concavity"] < best_merge_conc:
                        best_merge_conc = cand["concavity"]
                        best_pair = (i, j, cand)
        if best_pair is not None:
            i, j, cand = best_pair
            active_parts.pop(j)
            active_parts.pop(i)
            active_parts.append(cand)
            merged = True

    # Sort hulls deterministically by centroid (Y, X, Z)
    active_parts.sort(key=lambda p: tuple(np.round(np.mean(p["vertices"], axis=0), 4)[[1, 0, 2]]))

    # Build final triangle-capped convex hulls
    hulls: List[trimesh.Trimesh] = []
    hull_records: List[Dict[str, Any]] = []
    total_hull_vol = 0.0
    max_conc_after = 0.0
    max_tris_observed = 0

    for idx, part in enumerate(active_parts):
        hmesh = build_convex_hull_mesh(part["vertices"], max_tris=max_hull_tris)
        hvol = float(hmesh.volume)
        htris = int(len(hmesh.faces))
        is_conv = verify_mesh_is_convex(hmesh)
        total_hull_vol += hvol
        max_conc_after = max(max_conc_after, float(part["concavity"]))
        max_tris_observed = max(max_tris_observed, htris)
        hulls.append(hmesh)
        hull_records.append({
            "index": idx,
            "vertices": int(len(hmesh.vertices)),
            "triangles": htris,
            "volume": round(hvol, 6),
            "concavity": round(float(part["concavity"]), 6),
            "is_convex": bool(is_conv),
            "is_watertight": bool(hmesh.is_watertight),
            "center": [round(float(x), 6) for x in hmesh.centroid],
            "bounds_min": [round(float(x), 6) for x in hmesh.bounds[0]],
            "bounds_max": [round(float(x), 6) for x in hmesh.bounds[1]],
        })

    single_excess = max(0.0, single_hull_vol - mesh_vol)
    compound_excess = max(0.0, total_hull_vol - mesh_vol)
    if single_excess > 1e-9:
        excess_reduction_pct = (single_excess - compound_excess) / single_excess * 100.0
    else:
        excess_reduction_pct = 0.0

    summary = {
        "mesh_volume": round(mesh_vol, 6),
        "single_hull_volume": round(single_hull_vol, 6),
        "single_hull_tris": int(len(single_hull.faces)),
        "single_hull_excess_volume": round(single_excess, 6),
        "compound_hull_count": len(hulls),
        "compound_hull_total_volume": round(total_hull_vol, 6),
        "compound_hull_excess_volume": round(compound_excess, 6),
        "excess_volume_reduction_pct": round(excess_reduction_pct, 2),
        "single_hull_volume_efficiency": round(min(1.0, mesh_vol / max(single_hull_vol, 1e-12)), 6),
        "compound_volume_efficiency": round(min(1.0, mesh_vol / max(total_hull_vol, 1e-12)), 6),
        "concavity_before": round(float(root_concavity_info["concavity"]), 6),
        "concavity_after_max": round(max_conc_after, 6),
        "max_hull_tris_budget": int(max_hull_tris),
        "max_hull_tris_observed": int(max_tris_observed),
        "all_hulls_convex": all(r["is_convex"] for r in hull_records),
        "all_hulls_watertight": all(r["is_watertight"] for r in hull_records),
        "unity_physx_255_compliant": bool(max_tris_observed <= 255),
    }

    return {
        "hulls": hulls,
        "hull_records": hull_records,
        "summary": summary,
    }


def export_engine_colliders(
    visual_mesh: trimesh.Trimesh,
    hulls: List[trimesh.Trimesh],
    hull_records: List[Dict[str, Any]],
    out_dir: Path,
    asset_name: str,
    engine: str = "all",
    export_format: str = "glb",
    include_visual: bool = True,
) -> Dict[str, Any]:
    """
    Export engine-named collider bundles:
      - Godot 4: <asset_name>_hull_00-convcolonly (triggers ConvexPolygonShape3D on import)
      - Unreal Engine 5: UCX_<asset_name>_00..N (FBX/Interchange glTF custom convex collision)
      - Unity: <asset_name>_Collider_00..N (compound convex MeshColliders, <= 255 tris each)
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    engines = ["godot", "unreal", "unity"] if engine == "all" else [engine]
    exported_files: Dict[str, str] = {}

    for eng in engines:
        scene = trimesh.Scene()
        if include_visual:
            scene.add_geometry(visual_mesh, node_name=asset_name, geom_name=asset_name)

        node_names: List[str] = []
        for idx, hmesh in enumerate(hulls):
            if eng == "godot":
                node_name = f"{asset_name}_hull_{idx:02d}-convcolonly"
                hull_records[idx]["godot_node_name"] = node_name
            elif eng == "unreal":
                node_name = f"UCX_{asset_name}_{idx:02d}"
                hull_records[idx]["unreal_node_name"] = node_name
            elif eng == "unity":
                node_name = f"{asset_name}_Collider_{idx:02d}"
                hull_records[idx]["unity_node_name"] = node_name
            else:
                raise ValueError(f"Unsupported engine: {eng}")
            node_names.append(node_name)
            scene.add_geometry(hmesh, node_name=node_name, geom_name=node_name)

        if export_format == "glb":
            out_path = out_dir / f"{asset_name}_{eng}.glb"
            scene.export(str(out_path), file_type="glb")
            exported_files[f"{eng}_glb"] = str(out_path)
        elif export_format == "obj":
            # Write multi-object OBJ preserving exact object `o <node_name>` headers
            out_path = out_dir / f"{asset_name}_{eng}.obj"
            write_named_obj(
                out_path,
                ([(asset_name, visual_mesh)] if include_visual else [])
                + list(zip(node_names, hulls)),
            )
            exported_files[f"{eng}_obj"] = str(out_path)
        else:
            raise ValueError(f"Unsupported export format: {export_format}")

    return exported_files


def write_named_obj(path: Path, named_meshes: List[Tuple[str, trimesh.Trimesh]]) -> None:
    """Write a multi-object Wavefront OBJ with explicit `o <name>` headers for Unreal/Godot/Unity."""
    lines: List[str] = ["# Exported by game-3d-collider-pipeline"]
    v_offset = 1
    for name, m in named_meshes:
        lines.append(f"o {name}")
        for vx, vy, vz in m.vertices:
            lines.append(f"v {vx:.6f} {vy:.6f} {vz:.6f}")
        for f0, f1, f2 in m.faces:
            lines.append(f"f {int(f0) + v_offset} {int(f1) + v_offset} {int(f2) + v_offset}")
        v_offset += len(m.vertices)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Subcommand 3: self-test (Synthetic Concave Stone Archway + High-Poly Cap Test)
# ---------------------------------------------------------------------------

def synthesize_concave_arch_mesh(
    outer_width: float = 2.0,
    outer_height: float = 2.2,
    depth: float = 0.6,
    inner_width: float = 1.2,
    pillar_straight_height: float = 1.2,
    arch_segments: int = 8,
) -> trimesh.Trimesh:
    """
    Synthesize a watertight, outward-oriented, strongly concave 3D stone archway mesh
    (extruded ring strip with curved arch opening) where a single convex hull wastes
    >80% excess volume over the hollow doorway.
    """
    half_ow = outer_width * 0.5
    half_iw = inner_width * 0.5
    half_d = depth * 0.5
    r_inner = half_iw

    # Build paired inner/outer 2D profile rings from left base -> over arch -> right base
    # Inner profile points (from left foot up to springline, around semicircle, down to right foot)
    inner_pts: List[Tuple[float, float]] = [(-half_iw, 0.0)]
    for i in range(arch_segments + 1):
        theta = math.pi - (math.pi * i / arch_segments)  # pi -> 0
        ix = r_inner * math.cos(theta)
        iy = pillar_straight_height + r_inner * math.sin(theta)
        inner_pts.append((ix, iy))
    inner_pts.append((half_iw, 0.0))

    # Matching outer profile points along the rectangular perimeter
    n_ring = len(inner_pts)
    outer_pts: List[Tuple[float, float]] = [(-half_ow, 0.0)]
    # Left top corner & top edge distributed smoothly to match arch segments
    for i in range(arch_segments + 1):
        t = i / arch_segments
        if i == 0:
            outer_pts.append((-half_ow, pillar_straight_height))
        elif i == arch_segments:
            outer_pts.append((half_ow, pillar_straight_height))
        else:
            # Map along left-top corner -> top edge -> right-top corner
            if t < 0.25:
                s = t / 0.25
                outer_pts.append((-half_ow, pillar_straight_height + s * (outer_height - pillar_straight_height)))
            elif t <= 0.75:
                s = (t - 0.25) / 0.5
                outer_pts.append((-half_ow + s * outer_width, outer_height))
            else:
                s = (t - 0.75) / 0.25
                outer_pts.append((half_ow, outer_height - s * (outer_height - pillar_straight_height)))
    outer_pts.append((half_ow, 0.0))

    assert len(inner_pts) == len(outer_pts) == n_ring

    # Vertex layout:
    # 0 .. n_ring-1           : front (+Z) inner
    # n_ring .. 2*n_ring-1    : front (+Z) outer
    # 2*n_ring .. 3*n_ring-1  : back (-Z) inner
    # 3*n_ring .. 4*n_ring-1  : back (-Z) outer
    verts: List[List[float]] = []
    for x, y in inner_pts:
        verts.append([x, y, half_d])
    for x, y in outer_pts:
        verts.append([x, y, half_d])
    for x, y in inner_pts:
        verts.append([x, y, -half_d])
    for x, y in outer_pts:
        verts.append([x, y, -half_d])

    fi = lambda k: k
    fo = lambda k: n_ring + k
    bi = lambda k: 2 * n_ring + k
    bo = lambda k: 3 * n_ring + k

    faces: List[List[int]] = []
    for k in range(n_ring - 1):
        # Front (+Z) quad: (fi(k), fo(k), fo(k+1), fi(k+1)) -> normal +Z
        faces.append([fi(k), fo(k), fo(k + 1)])
        faces.append([fi(k), fo(k + 1), fi(k + 1)])
        # Back (-Z) quad -> normal -Z
        faces.append([bi(k), bo(k + 1), bo(k)])
        faces.append([bi(k), bi(k + 1), bo(k + 1)])
        # Outer wall -> normal outward
        faces.append([fo(k), bo(k), bo(k + 1)])
        faces.append([fo(k), bo(k + 1), fo(k + 1)])
        # Inner arch wall -> normal toward doorway center
        faces.append([fi(k), fi(k + 1), bi(k + 1)])
        faces.append([fi(k), bi(k + 1), bi(k)])

    # Bottom cap for left pillar (k = 0): normal -Y
    faces.append([fi(0), bi(0), bo(0)])
    faces.append([fi(0), bo(0), fo(0)])
    # Bottom cap for right pillar (k = n_ring - 1): normal -Y
    last = n_ring - 1
    faces.append([fo(last), bo(last), bi(last)])
    faces.append([fo(last), bi(last), fi(last)])

    mesh = trimesh.Trimesh(vertices=np.array(verts, dtype=np.float64), faces=np.array(faces, dtype=np.int64), process=True)
    trimesh.repair.fix_normals(mesh)
    return mesh


def run_self_test() -> int:
    """
    End-to-end deterministic self-test:
      1. Synthesizes a strongly concave 3D archway mesh.
      2. Runs fit-primitives and verifies recommendation is convex_decomposition.
      3. Runs decompose (max_hull_tris=128) and verifies drastic excess-volume reduction,
         convexity, watertightness, and Unity PhysX 255-tri compliance.
      4. Verifies triangle-budget capping on a high-poly (1280-tri) icosphere hull.
      5. Exports Godot (-convcolonly) and Unreal (UCX_<name>_00..N) GLBs + colliders.json
         and reloads GLBs to verify exact node names.
    """
    arch = synthesize_concave_arch_mesh()
    assert arch.is_watertight, "Synthesized arch mesh must be watertight"

    # 1. Primitive fit check
    prim_report = compute_primitive_fits(arch, primitive_threshold=0.65)
    assert prim_report["recommendation"]["strategy"] == "convex_decomposition", (
        f"Expected convex_decomposition for concave arch, got {prim_report['recommendation']}"
    )

    # 2. Convex decomposition
    decomp = decompose_mesh(
        arch,
        threshold=0.05,
        max_hulls=12,
        max_hull_tris=128,
        max_depth=6,
        voxel_resolution=24,
    )
    summary = decomp["summary"]
    assert summary["compound_hull_count"] >= 3, f"Expected >=3 hulls for arch, got {summary['compound_hull_count']}"
    assert summary["excess_volume_reduction_pct"] >= 60.0, (
        f"Expected >=60% excess volume reduction, got {summary['excess_volume_reduction_pct']}%"
    )
    assert summary["all_hulls_convex"], "Not all generated hulls are convex!"
    assert summary["all_hulls_watertight"], "Not all generated hulls are watertight!"
    assert summary["max_hull_tris_observed"] <= 128, "Hull exceeded --max-hull-tris budget!"
    assert summary["unity_physx_255_compliant"], "Hull exceeded Unity PhysX 255-triangle limit!"

    # 3. High-poly hull triangle-budget cap test (1280-tri icosphere -> capped <= 128 tris)
    high_sphere = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    assert len(high_sphere.faces) > 255
    capped_hull = build_convex_hull_mesh(high_sphere.vertices, max_tris=128)
    assert len(capped_hull.faces) <= 128, f"Capped hull has {len(capped_hull.faces)} tris > 128"
    assert capped_hull.is_watertight and verify_mesh_is_convex(capped_hull), "Capped hull not convex/watertight"

    # 4. Engine export + reload verification in temp directory
    with tempfile.TemporaryDirectory(prefix="collider_selftest_") as tmpdir:
        tmp_path = Path(tmpdir)
        exported = export_engine_colliders(
            visual_mesh=arch,
            hulls=decomp["hulls"],
            hull_records=decomp["hull_records"],
            out_dir=tmp_path,
            asset_name="StoneArch",
            engine="all",
            export_format="glb",
            include_visual=True,
        )
        json_path = tmp_path / "colliders.json"
        payload = {
            "asset_name": "StoneArch",
            "primitive_fit": prim_report,
            "decomposition": summary,
            "hulls": decomp["hull_records"],
            "exported_files": exported,
        }
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        # Reload Godot GLB and verify -convcolonly node names
        godot_scene = trimesh.load(exported["godot_glb"], force="scene")
        godot_nodes = sorted(godot_scene.graph.nodes_geometry)
        expected_godot = sorted(
            ["StoneArch"] + [f"StoneArch_hull_{i:02d}-convcolonly" for i in range(summary["compound_hull_count"])]
        )
        assert godot_nodes == expected_godot, f"Godot nodes mismatch: {godot_nodes} vs {expected_godot}"

        # Reload Unreal GLB and verify UCX_<name>_00..N node names
        unreal_scene = trimesh.load(exported["unreal_glb"], force="scene")
        unreal_nodes = sorted(unreal_scene.graph.nodes_geometry)
        expected_unreal = sorted(
            ["StoneArch"] + [f"UCX_StoneArch_{i:02d}" for i in range(summary["compound_hull_count"])]
        )
        assert unreal_nodes == expected_unreal, f"Unreal nodes mismatch: {unreal_nodes} vs {expected_unreal}"

        # Reload Unity GLB and verify all collider meshes <= 255 tris
        unity_scene = trimesh.load(exported["unity_glb"], force="scene")
        for gname, gmesh in unity_scene.geometry.items():
            if "_Collider_" in gname:
                assert len(gmesh.faces) <= 255, f"Unity collider {gname} exceeded 255 tris"

        # Verify JSON parses cleanly
        loaded_json = json.loads(json_path.read_text(encoding="utf-8"))
        assert loaded_json["decomposition"]["compound_hull_count"] == summary["compound_hull_count"]

    report = {
        "status": "PASSED",
        "arch_input": {
            "vertices": int(len(arch.vertices)),
            "faces": int(len(arch.faces)),
            "watertight": bool(arch.is_watertight),
            "volume": round(float(arch.volume), 6),
        },
        "primitive_fit_summary": {
            "best_primitive": prim_report["ranked_by_efficiency"][0],
            "best_primitive_efficiency": prim_report["primitives"][prim_report["ranked_by_efficiency"][0]]["volume_efficiency"],
            "recommendation": prim_report["recommendation"]["strategy"],
        },
        "decomposition_metrics": summary,
        "high_poly_cap_test": {
            "input_tris": int(len(high_sphere.faces)),
            "capped_tris": int(len(capped_hull.faces)),
            "budget": 128,
            "is_convex": True,
            "is_watertight": True,
        },
        "verified_exports": {
            "godot_nodes": expected_godot,
            "unreal_nodes": expected_unreal,
            "unity_physx_255_compliant": True,
        },
    }
    print("SELF-TEST PASSED")
    print(json.dumps(report, indent=2))
    return 0


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="collider_pipeline.py",
        description="3D Physics Collision Hull, Approximate Convex Decomposition & Engine Collider Export",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # fit-primitives
    p_fit = sub.add_parser(
        "fit-primitives",
        help="Compute tightest OBB, AABB, Bounding Sphere, and Capsule fits with volume-efficiency ratios.",
    )
    p_fit.add_argument("input", help="Input 3D mesh path (.glb, .gltf, .obj, .stl, .ply)")
    p_fit.add_argument(
        "--primitive-threshold",
        type=float,
        default=0.65,
        help="Minimum volume efficiency (mesh_vol / prim_vol) to recommend a single primitive (default: 0.65)",
    )
    p_fit.add_argument("--out-json", default=None, help="Optional path to write JSON report")
    p_fit.add_argument(
        "--export-glb",
        default=None,
        help="Optional output .glb path containing visual mesh + best primitive collider",
    )
    p_fit.add_argument(
        "--engine",
        choices=["godot", "unreal", "unity"],
        default="godot",
        help="Naming convention when using --export-glb (default: godot)",
    )

    # decompose
    p_dec = sub.add_parser(
        "decompose",
        help="Concavity-driven recursive binary plane splitting + ConvexHull decomposition & engine export.",
    )
    p_dec.add_argument("input", help="Input 3D mesh path (.glb, .gltf, .obj, .stl, .ply)")
    p_dec.add_argument("--out-dir", required=True, help="Output directory for engine collider GLB/OBJ and colliders.json")
    p_dec.add_argument("--name", default=None, help="Base asset name (defaults to input file stem)")
    p_dec.add_argument(
        "--engine",
        choices=["godot", "unreal", "unity", "all"],
        default="all",
        help="Target engine naming convention (default: all)",
    )
    p_dec.add_argument(
        "--format",
        choices=["glb", "obj"],
        default="glb",
        help="Export mesh format (default: glb)",
    )
    p_dec.add_argument(
        "--threshold",
        type=float,
        default=0.05,
        help="Concavity stopping threshold (lower = tighter hulls, more parts; default: 0.05)",
    )
    p_dec.add_argument("--max-hulls", type=int, default=16, help="Maximum number of convex hulls (default: 16)")
    p_dec.add_argument(
        "--max-hull-tris",
        type=int,
        default=128,
        help="Maximum triangle count per convex hull (<= 255 for Unity PhysX; default: 128)",
    )
    p_dec.add_argument("--max-depth", type=int, default=6, help="Maximum binary split recursion depth (default: 6)")
    p_dec.add_argument(
        "--voxel-resolution",
        type=int,
        default=24,
        help="Interior voxel grid resolution along longest axis for volume tracking (default: 24)",
    )
    p_dec.add_argument(
        "--collider-only",
        action="store_true",
        help="Export only collision hull nodes without bundling the visual mesh",
    )

    # self-test
    sub.add_parser("self-test", help="Run deterministic synthetic concave archway & cap verification suite.")

    args = parser.parse_args(argv)

    if args.command == "self-test":
        return run_self_test()

    if args.command == "fit-primitives":
        mesh = load_mesh(args.input)
        report = compute_primitive_fits(mesh, primitive_threshold=args.primitive_threshold)
        if args.out_json:
            Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
        if args.export_glb:
            asset_name = Path(args.input).stem
            prim_type = report["recommendation"]["recommended_primitive"] or report["ranked_by_efficiency"][0]
            pmesh = make_primitive_mesh(report, prim_type)
            scene = trimesh.Scene()
            scene.add_geometry(mesh, node_name=asset_name, geom_name=asset_name)
            if args.engine == "godot":
                col_name = f"{asset_name}_{prim_type}-convcolonly"
            elif args.engine == "unreal":
                prefix = report["primitives"][prim_type]["unreal_prefix"]
                col_name = f"{prefix}{asset_name}_00"
            else:
                col_name = f"{asset_name}_Collider_00"
            scene.add_geometry(pmesh, node_name=col_name, geom_name=col_name)
            Path(args.export_glb).parent.mkdir(parents=True, exist_ok=True)
            scene.export(args.export_glb, file_type="glb")
            report["exported_glb"] = args.export_glb
            report["exported_collider_node"] = col_name
        print(json.dumps(report, indent=2))
        return 0

    if args.command == "decompose":
        mesh = load_mesh(args.input)
        asset_name = args.name or Path(args.input).stem
        out_dir = Path(args.out_dir)
        prim_report = compute_primitive_fits(mesh)
        decomp = decompose_mesh(
            mesh,
            threshold=args.threshold,
            max_hulls=args.max_hulls,
            max_hull_tris=args.max_hull_tris,
            max_depth=args.max_depth,
            voxel_resolution=args.voxel_resolution,
        )
        exported = export_engine_colliders(
            visual_mesh=mesh,
            hulls=decomp["hulls"],
            hull_records=decomp["hull_records"],
            out_dir=out_dir,
            asset_name=asset_name,
            engine=args.engine,
            export_format=args.format,
            include_visual=not args.collider_only,
        )
        json_path = out_dir / "colliders.json"
        payload = {
            "asset_name": asset_name,
            "source_mesh": str(args.input),
            "primitive_fit": prim_report,
            "decomposition": decomp["summary"],
            "hulls": decomp["hull_records"],
            "exported_files": exported,
        }
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(json.dumps({"colliders_json": str(json_path), "summary": decomp["summary"], "exported_files": exported}, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
