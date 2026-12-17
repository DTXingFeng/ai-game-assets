#!/usr/bin/env python3
"""
3D Humanoid Auto-Rigging & glTF 2.0 Skinning Pipeline (Pure Python / Zero GPU / Zero Blender).

Takes any static A-pose or T-pose humanoid .glb / .obj / .ply / .stl mesh and outputs:
  1. Spec-compliant binary glTF 2.0 (.glb) with a 19-bone standard Humanoid skeleton
     compatible with Godot 4 SkeletonProfileHumanoid, Unity Humanoid Avatar, Unreal, and Blender.
  2. Smooth bone-capsule distance + Laplacian mesh-graph diffused skinning weights
     (JOINTS_0 uint16 VEC4, WEIGHTS_0 float32 VEC4, top-4 strictly normalized to sum == 1.0).
  3. Exact column-major MAT4 inverseBindMatrices verified against the bind-pose node tree.
  4. Optional procedural Idle and Walk glTF 2.0 animations (unit-quaternion rotation & hip bob).
  5. rig_manifest.json with joint world positions, hierarchy, weight stats, and glTF checks.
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
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import sparse
import trimesh


# ---------------------------------------------------------------------------
# Canonical 19-Bone Humanoid Skeleton (Godot 4 SkeletonProfileHumanoid / Unity / Mixamo)
# glTF 2.0 coordinate convention: +Y Up, +Z Forward, +X Character-Left, -X Character-Right
# ---------------------------------------------------------------------------

BONE_SPECS: List[Tuple[str, Optional[str]]] = [
    ("Hips", None),
    ("Spine", "Hips"),
    ("Chest", "Spine"),
    ("Neck", "Chest"),
    ("Head", "Neck"),
    ("LeftShoulder", "Chest"),
    ("LeftUpperArm", "LeftShoulder"),
    ("LeftLowerArm", "LeftUpperArm"),
    ("LeftHand", "LeftLowerArm"),
    ("RightShoulder", "Chest"),
    ("RightUpperArm", "RightShoulder"),
    ("RightLowerArm", "RightUpperArm"),
    ("RightHand", "RightLowerArm"),
    ("LeftUpperLeg", "Hips"),
    ("LeftLowerLeg", "LeftUpperLeg"),
    ("LeftFoot", "LeftLowerLeg"),
    ("RightUpperLeg", "Hips"),
    ("RightLowerLeg", "RightUpperLeg"),
    ("RightFoot", "RightLowerLeg"),
]

BONE_NAMES: List[str] = [b[0] for b in BONE_SPECS]
BONE_INDEX: Dict[str, int] = {name: i for i, name in enumerate(BONE_NAMES)}
BONE_PARENTS: List[Optional[int]] = [
    None if parent is None else BONE_INDEX[parent] for _, parent in BONE_SPECS
]

# Primary child for defining each bone's capsule segment
BONE_PRIMARY_CHILD: Dict[str, Optional[str]] = {
    "Hips": "Spine",
    "Spine": "Chest",
    "Chest": "Neck",
    "Neck": "Head",
    "Head": None,
    "LeftShoulder": "LeftUpperArm",
    "LeftUpperArm": "LeftLowerArm",
    "LeftLowerArm": "LeftHand",
    "LeftHand": None,
    "RightShoulder": "RightUpperArm",
    "RightUpperArm": "RightLowerArm",
    "RightLowerArm": "RightHand",
    "RightHand": None,
    "LeftUpperLeg": "LeftLowerLeg",
    "LeftLowerLeg": "LeftFoot",
    "LeftFoot": None,
    "RightUpperLeg": "RightLowerLeg",
    "RightLowerLeg": "RightFoot",
    "RightFoot": None,
}

# Anatomical side tag: +1 = Left (+X), -1 = Right (-X), 0 = Center
BONE_SIDE: List[int] = [
    1 if name.startswith("Left") else (-1 if name.startswith("Right") else 0)
    for name in BONE_NAMES
]

# Limb group tag for cross-limb leakage suppression
BONE_GROUP: List[str] = [
    "left_arm" if name in ("LeftShoulder", "LeftUpperArm", "LeftLowerArm", "LeftHand")
    else "right_arm" if name in ("RightShoulder", "RightUpperArm", "RightLowerArm", "RightHand")
    else "left_leg" if name in ("LeftUpperLeg", "LeftLowerLeg", "LeftFoot")
    else "right_leg" if name in ("RightUpperLeg", "RightLowerLeg", "RightFoot")
    else "torso"
    for name in BONE_NAMES
]


# ---------------------------------------------------------------------------
# Math & Quaternion Utilities
# ---------------------------------------------------------------------------

def axis_angle_to_quat(axis: Tuple[float, float, float], angle_rad: float) -> np.ndarray:
    """Return normalized glTF quaternion [x, y, z, w] for rotation around axis by angle_rad."""
    ax = np.asarray(axis, dtype=np.float64)
    norm = np.linalg.norm(ax)
    if norm < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    ax /= norm
    half = 0.5 * angle_rad
    s = math.sin(half)
    c = math.cos(half)
    q = np.array([ax[0] * s, ax[1] * s, ax[2] * s, c], dtype=np.float64)
    q /= np.linalg.norm(q)
    return q.astype(np.float32)


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product of two [x, y, z, w] quaternions."""
    x1, y1, z1, w1 = [float(v) for v in q1]
    x2, y2, z2, w2 = [float(v) for v in q2]
    q = np.array([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ], dtype=np.float64)
    n = np.linalg.norm(q)
    if n > 1e-12:
        q /= n
    return q.astype(np.float32)


def euler_xyz_to_quat(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    """Compose X, then Y, then Z Euler rotations (degrees) into a unit glTF quaternion."""
    qx = axis_angle_to_quat((1.0, 0.0, 0.0), math.radians(rx_deg))
    qy = axis_angle_to_quat((0.0, 1.0, 0.0), math.radians(ry_deg))
    qz = axis_angle_to_quat((0.0, 0.0, 1.0), math.radians(rz_deg))
    return quat_mul(qz, quat_mul(qy, qx))


# ---------------------------------------------------------------------------
# Mesh Loading, Grounding & Anatomical Joint Placement
# ---------------------------------------------------------------------------

def load_and_ground_mesh(input_path: Path) -> Tuple[trimesh.Trimesh, Optional[np.ndarray], Dict[str, Any]]:
    """Load mesh (.glb/.gltf/.obj/.ply/.stl), merge scenes, and ground bottom-center to (0,0,0) in +Y up."""
    loaded = trimesh.load(str(input_path), process=False)
    if isinstance(loaded, trimesh.Scene):
        geoms = list(loaded.dump(concatenate=False))
        if not geoms:
            raise ValueError(f"Scene contains no triangle meshes: {input_path}")
        mesh = trimesh.util.concatenate(geoms)
    elif isinstance(loaded, trimesh.Trimesh):
        mesh = loaded.copy()
    else:
        raise ValueError(f"Unsupported geometry type {type(loaded).__name__} in {input_path}")

    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise ValueError(f"Empty mesh: {input_path}")

    verts = np.asarray(mesh.vertices, dtype=np.float64)
    bmin = verts.min(axis=0)
    bmax = verts.max(axis=0)
    extents = bmax - bmin
    if extents[1] < 1e-6:
        raise ValueError("Mesh height along +Y is degenerate (< 1e-6).")

    # Ground bottom to y=0, center X and Z using torso-band median for robustness
    h_norm = (verts[:, 1] - bmin[1]) / extents[1]
    torso_mask = (h_norm >= 0.45) & (h_norm <= 0.78)
    if np.count_nonzero(torso_mask) >= 16:
        cx = float(np.median(verts[torso_mask, 0]))
        cz = float(np.median(verts[torso_mask, 2]))
    else:
        cx = float(0.5 * (bmin[0] + bmax[0]))
        cz = float(0.5 * (bmin[2] + bmax[2]))
    min_y = float(bmin[1])

    shift = np.array([cx, min_y, cz], dtype=np.float64)
    mesh.vertices = verts - shift

    # Extract optional vertex colors as float32 RGBA in [0, 1]
    colors: Optional[np.ndarray] = None
    if hasattr(mesh.visual, "vertex_colors") and mesh.visual.vertex_colors is not None:
        vc = np.asarray(mesh.visual.vertex_colors)
        if vc.ndim == 2 and vc.shape[0] == len(mesh.vertices) and vc.shape[1] in (3, 4):
            vc_f = vc.astype(np.float32)
            if vc_f.max() > 1.0:
                vc_f /= 255.0
            if vc_f.shape[1] == 3:
                vc_f = np.concatenate([vc_f, np.ones((len(vc_f), 1), dtype=np.float32)], axis=1)
            colors = np.clip(vc_f, 0.0, 1.0)

    info = {
        "original_bounds_min": [round(float(v), 5) for v in bmin],
        "original_bounds_max": [round(float(v), 5) for v in bmax],
        "grounding_shift": [round(float(v), 5) for v in shift],
        "height_m": round(float(extents[1]), 5),
        "width_m": round(float(extents[0]), 5),
        "depth_m": round(float(extents[2]), 5),
        "vertex_count": int(len(mesh.vertices)),
        "triangle_count": int(len(mesh.faces)),
    }
    return mesh, colors, info


def _band_median_z(verts: np.ndarray, mask: np.ndarray, fallback: float = 0.0) -> float:
    if np.count_nonzero(mask) >= 4:
        return float(np.median(verts[mask, 2]))
    return fallback


def estimate_humanoid_joints(mesh: trimesh.Trimesh) -> Dict[str, np.ndarray]:
    """
    Analyze vertical height bands and X-extents of a grounded +Y-up A-pose / T-pose humanoid mesh
    to place all 19 anatomical joints accurately.
    """
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    H = float(verts[:, 1].max() - verts[:, 1].min())
    h = verts[:, 1] / H  # normalized height in [0, 1]
    x = verts[:, 0]
    z = verts[:, 2]

    # 1. Detect crotch height (highest slice in [0.36, 0.56] where centerline |x| < 0.025*H is sparse)
    crotch_h = 0.47
    for band_h in np.linspace(0.55, 0.36, 20):
        sl = (h >= band_h - 0.015) & (h <= band_h + 0.015)
        if np.count_nonzero(sl) < 8:
            continue
        left_cnt = np.count_nonzero(sl & (x > 0.025 * H))
        right_cnt = np.count_nonzero(sl & (x < -0.025 * H))
        mid_cnt = np.count_nonzero(sl & (np.abs(x) <= 0.022 * H))
        if left_cnt >= 3 and right_cnt >= 3 and mid_cnt <= max(1, int(0.06 * np.count_nonzero(sl))):
            crotch_h = float(np.clip(band_h + 0.02, 0.42, 0.52))
            break

    # 2. Detect neck height (narrowest X-span slice in [0.78, 0.87])
    neck_h = 0.825
    best_width = float("inf")
    for band_h in np.linspace(0.78, 0.87, 19):
        sl = (h >= band_h - 0.012) & (h <= band_h + 0.012) & (np.abs(x) < 0.16 * H)
        if np.count_nonzero(sl) < 6:
            continue
        w = float(np.percentile(x[sl], 95) - np.percentile(x[sl], 5))
        if w < best_width:
            best_width = w
            neck_h = float(band_h)
    neck_h = float(np.clip(neck_h, 0.79, 0.86))

    # 3. Spine chain (Hips, Spine, Chest, Neck, Head)
    hips_y = min(0.56, crotch_h + 0.05) * H
    spine_y = (hips_y / H + 0.25 * (neck_h - hips_y / H)) * H
    chest_y = (hips_y / H + 0.62 * (neck_h - hips_y / H)) * H
    neck_y = neck_h * H
    head_y = min(0.92, neck_h + 0.065) * H

    torso_x = np.abs(x) < 0.14 * H
    z_hips = _band_median_z(verts, torso_x & (np.abs(h - hips_y / H) < 0.04))
    z_spine = _band_median_z(verts, torso_x & (np.abs(h - spine_y / H) < 0.04), z_hips)
    z_chest = _band_median_z(verts, torso_x & (np.abs(h - chest_y / H) < 0.04), z_spine)
    z_neck = _band_median_z(verts, torso_x & (np.abs(h - neck_h) < 0.03), z_chest)
    z_head = _band_median_z(verts, torso_x & (h >= neck_h + 0.02), z_neck)

    joints: Dict[str, np.ndarray] = {
        "Hips": np.array([0.0, hips_y, z_hips], dtype=np.float64),
        "Spine": np.array([0.0, spine_y, z_spine], dtype=np.float64),
        "Chest": np.array([0.0, chest_y, z_chest], dtype=np.float64),
        "Neck": np.array([0.0, neck_y, z_neck], dtype=np.float64),
        "Head": np.array([0.0, head_y, z_head], dtype=np.float64),
    }

    # 4. Arms (adaptive to both A-pose and T-pose)
    shoulder_y = (neck_h - 0.035) * H
    for side_name, sign in (("Left", 1.0), ("Right", -1.0)):
        # Candidate arm vertices beyond torso margin
        arm_mask = (sign * x > 0.14 * H) & (h >= 0.34) & (h <= 0.92)
        if np.count_nonzero(arm_mask) >= 10:
            ax_vals = sign * x[arm_mask]
            max_arm_x = float(np.percentile(ax_vals, 98))
            tip_mask = arm_mask & (sign * x >= 0.90 * max_arm_x)
            if np.count_nonzero(tip_mask) < 3:
                tip_mask = arm_mask & (sign * x >= 0.85 * max_arm_x)
            tip_pos = np.array([
                float(np.median(x[tip_mask])),
                float(np.median(verts[tip_mask, 1])),
                float(np.median(z[tip_mask])),
            ], dtype=np.float64)

            # Upper-arm socket near shoulder band
            upper_x = sign * min(0.125 * H, 0.36 * max_arm_x)
            sh_slice = (sign * x >= 0.09 * H) & (sign * x <= 0.18 * H) & (h >= 0.70) & (h <= 0.85)
            upper_y = float(np.median(verts[sh_slice, 1])) if np.count_nonzero(sh_slice) >= 4 else shoulder_y
            upper_z = _band_median_z(verts, sh_slice, z_chest)
            upper_arm_pos = np.array([upper_x, upper_y, upper_z], dtype=np.float64)

            # Wrist/hand sits at 86% of socket-to-fingertip vector
            hand_pos = upper_arm_pos + 0.86 * (tip_pos - upper_arm_pos)

            # Elbow near midpoint between upper arm and hand, snapped to local arm slice centroid
            mid_pos = 0.5 * (upper_arm_pos + hand_pos)
            elbow_band = arm_mask & (np.abs(x - mid_pos[0]) < 0.05 * H) & (np.abs(verts[:, 1] - mid_pos[1]) < 0.08 * H)
            if np.count_nonzero(elbow_band) >= 4:
                lower_arm_pos = np.array([
                    mid_pos[0],
                    float(np.median(verts[elbow_band, 1])),
                    float(np.median(z[elbow_band])),
                ], dtype=np.float64)
            else:
                lower_arm_pos = mid_pos
        else:
            # Fallback canonical A-pose coordinates
            upper_arm_pos = np.array([sign * 0.12 * H, shoulder_y, z_chest], dtype=np.float64)
            lower_arm_pos = np.array([sign * 0.24 * H, 0.65 * H, z_chest], dtype=np.float64)
            hand_pos = np.array([sign * 0.35 * H, 0.52 * H, z_chest], dtype=np.float64)

        shoulder_pos = np.array([
            sign * min(0.055 * H, abs(upper_arm_pos[0]) * 0.48),
            0.5 * (chest_y + upper_arm_pos[1]),
            0.5 * (z_chest + upper_arm_pos[2]),
        ], dtype=np.float64)

        joints[f"{side_name}Shoulder"] = shoulder_pos
        joints[f"{side_name}UpperArm"] = upper_arm_pos
        joints[f"{side_name}LowerArm"] = lower_arm_pos
        joints[f"{side_name}Hand"] = hand_pos

    # 5. Legs (UpperLeg, LowerLeg/Knee, Foot/Ankle)
    upper_leg_y = min(crotch_h + 0.015, 0.50) * H
    knee_y = 0.27 * H
    foot_y = 0.05 * H

    for side_name, sign in (("Left", 1.0), ("Right", -1.0)):
        # Restrict X to leg column (exclude hanging hands in A-pose)
        leg_x_limit = 0.17 * H
        side_leg = (sign * x > 0.01 * H) & (sign * x < leg_x_limit)

        hip_band = side_leg & (h >= crotch_h - 0.10) & (h <= crotch_h + 0.02)
        knee_band = side_leg & (h >= 0.22) & (h <= 0.32)
        foot_band = side_leg & (h >= 0.02) & (h <= 0.09)

        ux = float(np.median(x[hip_band])) if np.count_nonzero(hip_band) >= 4 else sign * 0.068 * H
        uz = _band_median_z(verts, hip_band, z_hips)

        kx = float(np.median(x[knee_band])) if np.count_nonzero(knee_band) >= 4 else ux
        kz = _band_median_z(verts, knee_band, uz)

        fx = float(np.median(x[foot_band])) if np.count_nonzero(foot_band) >= 4 else kx
        fz = _band_median_z(verts, foot_band, kz)

        joints[f"{side_name}UpperLeg"] = np.array([ux, upper_leg_y, uz], dtype=np.float64)
        joints[f"{side_name}LowerLeg"] = np.array([kx, knee_y, kz], dtype=np.float64)
        joints[f"{side_name}Foot"] = np.array([fx, foot_y, fz], dtype=np.float64)

    return joints


# ---------------------------------------------------------------------------
# Smooth Bone-Capsule Distance-Diffusion Skinning
# ---------------------------------------------------------------------------

def _point_to_segment_distances(points: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Vectorized Euclidean distance from N points (N,3) to line segment AB."""
    ab = b - a
    ab_len_sq = float(np.dot(ab, ab))
    if ab_len_sq < 1e-12:
        return np.linalg.norm(points - a[None, :], axis=1)
    ap = points - a[None, :]
    t = np.clip((ap @ ab) / ab_len_sq, 0.0, 1.0)
    closest = a[None, :] + t[:, None] * ab[None, :]
    return np.linalg.norm(points - closest, axis=1)


def _build_bone_segments(joints: Dict[str, np.ndarray], height: float) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Define anatomical capsule line segments (A, B) for all 19 bones."""
    segments: List[Tuple[np.ndarray, np.ndarray]] = []
    for name in BONE_NAMES:
        a = joints[name]
        child = BONE_PRIMARY_CHILD[name]
        if child is not None:
            b = joints[child]
        elif name == "Head":
            b = a + np.array([0.0, 0.08 * height, 0.0], dtype=np.float64)
        elif name in ("LeftHand", "RightHand"):
            parent = "LeftLowerArm" if name == "LeftHand" else "RightLowerArm"
            d = a - joints[parent]
            dn = np.linalg.norm(d)
            dir_v = d / dn if dn > 1e-6 else np.array([1.0 if name == "LeftHand" else -1.0, 0.0, 0.0])
            b = a + dir_v * (0.06 * height)
        elif name in ("LeftFoot", "RightFoot"):
            b = np.array([a[0], 0.01 * height, a[2] + 0.06 * height], dtype=np.float64)
        else:
            b = a.copy()
        segments.append((a, b))
    return segments


def _build_vertex_averaging_operator(num_verts: int, faces: np.ndarray) -> sparse.csr_matrix:
    """Build row-normalized mesh graph adjacency matrix D^-1 A for Laplacian weight diffusion."""
    i0 = faces[:, 0]
    i1 = faces[:, 1]
    i2 = faces[:, 2]
    rows = np.concatenate([i0, i1, i1, i2, i2, i0])
    cols = np.concatenate([i1, i0, i2, i1, i0, i2])
    data = np.ones(len(rows), dtype=np.float64)
    adj = sparse.coo_matrix((data, (rows, cols)), shape=(num_verts, num_verts)).tocsr()
    adj.data[:] = 1.0
    deg = np.asarray(adj.sum(axis=1)).ravel()
    inv_deg = np.where(deg > 0.0, 1.0 / deg, 0.0)
    # Isolated vertices keep their own weight via self-loop
    diag_self = np.where(deg > 0.0, 0.0, 1.0)
    return sparse.diags(inv_deg) @ adj + sparse.diags(diag_self)


def compute_skin_weights(
    mesh: trimesh.Trimesh,
    joints: Dict[str, np.ndarray],
    smooth_iters: int = 4,
    smooth_lambda: float = 0.45,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Compute smooth bone-capsule distance weights + Laplacian mesh-graph diffusion.
    Returns:
      joints_0: (N, 4) uint16
      weights_0: (N, 4) float32 with sum == 1.0 per vertex
      stats: summary metrics dict
    """
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    n_verts = len(verts)
    n_bones = len(BONE_NAMES)
    H = float(verts[:, 1].max() - verts[:, 1].min())

    segments = _build_bone_segments(joints, H)
    dists = np.empty((n_verts, n_bones), dtype=np.float64)
    for j, (a, b) in enumerate(segments):
        dists[:, j] = _point_to_segment_distances(verts, a, b)

    # Suppress cross-side bleeding (e.g., left leg pulling right leg, left arm pulling right side)
    x = verts[:, 0]
    side_margin = 0.015 * H
    for j in range(n_bones):
        bs = BONE_SIDE[j]
        if bs != 0:
            wrong_side = (bs * x) < -side_margin
            dists[wrong_side, j] += 0.35 * H

    # Inverse-power kernel (sharp anatomical isolation before topology-aware smoothing)
    eps = 0.014 * H
    power = 4.0
    W = 1.0 / np.power(dists + eps, power)
    row_sums = W.sum(axis=1, keepdims=True)
    W /= np.maximum(row_sums, 1e-12)

    # Topology-aware Laplacian weight diffusion along mesh edges
    if smooth_iters > 0:
        avg_op = _build_vertex_averaging_operator(n_verts, faces)
        lam = float(np.clip(smooth_lambda, 0.0, 0.9))
        for _ in range(smooth_iters):
            W = (1.0 - lam) * W + lam * (avg_op @ W)
        W /= np.maximum(W.sum(axis=1, keepdims=True), 1e-12)

    # Top-4 bone influences per vertex + strict sum-to-1 normalization in float32
    top4_idx = np.argpartition(W, -4, axis=1)[:, -4:]
    top4_w = np.take_along_axis(W, top4_idx, axis=1)

    # Sort descending per vertex
    order = np.argsort(-top4_w, axis=1)
    top4_idx = np.take_along_axis(top4_idx, order, axis=1)
    top4_w = np.take_along_axis(top4_w, order, axis=1)

    # Prune tiny noise weights while guaranteeing at least 1 active joint
    top4_w = np.where(top4_w < 1e-6, 0.0, top4_w)
    zero_rows = top4_w.sum(axis=1) <= 1e-12
    if np.any(zero_rows):
        top4_w[zero_rows, 0] = 1.0

    # Normalize in float64 then convert to float32 and absorb rounding residual into largest weight
    top4_w = top4_w / top4_w.sum(axis=1, keepdims=True)
    weights_0 = top4_w.astype(np.float32)
    residual = 1.0 - weights_0.sum(axis=1)
    weights_0[:, 0] += residual

    joints_0 = top4_idx.astype(np.uint16)
    # Zeroed slots should point to joint 0 by convention
    joints_0 = np.where(weights_0 > 0.0, joints_0, np.uint16(0))

    sum_err = np.abs(weights_0.sum(axis=1) - 1.0)
    active_per_vert = (weights_0 > 0.0).sum(axis=1)
    stats = {
        "max_weight_sum_error": float(sum_err.max()),
        "mean_active_influences": round(float(active_per_vert.mean()), 3),
        "smooth_iters": int(smooth_iters),
        "all_weights_normalized_1e5": bool(sum_err.max() < 1e-5),
    }
    return joints_0, weights_0, stats


# ---------------------------------------------------------------------------
# Procedural Idle & Walk glTF 2.0 Animations
# ---------------------------------------------------------------------------

def build_demo_animations(
    joints: Dict[str, np.ndarray],
    joint_node_indices: List[int],
    height: float,
) -> List[Dict[str, Any]]:
    """
    Build two seamless looping glTF 2.0 animation definitions (Idle and Walk).
    Each entry contains: name, channels: list of {node, path, times (float32), values (float32)}.
    """
    hips_bind = joints["Hips"].astype(np.float32)
    node_of = {name: joint_node_indices[BONE_INDEX[name]] for name in BONE_NAMES}

    animations: List[Dict[str, Any]] = []

    # 1. Idle (2.4s loop, 9 keyframes)
    t_idle = np.linspace(0.0, 2.4, 9, dtype=np.float32)
    phi_idle = 2.0 * np.pi * (t_idle / 2.4)

    idle_channels: List[Dict[str, Any]] = []
    # Subtle breathing hip bob
    hips_t_idle = np.repeat(hips_bind[None, :], len(t_idle), axis=0)
    hips_t_idle[:, 1] += (0.004 * height * np.sin(phi_idle)).astype(np.float32)
    idle_channels.append({"node": node_of["Hips"], "path": "translation", "times": t_idle, "values": hips_t_idle})

    idle_specs = {
        "Spine": lambda p: euler_xyz_to_quat(1.8 * math.sin(p), 0.0, 0.8 * math.sin(p)),
        "Chest": lambda p: euler_xyz_to_quat(2.2 * math.sin(p), 0.0, -0.8 * math.sin(p)),
        "Head": lambda p: euler_xyz_to_quat(-2.0 * math.sin(p), 2.5 * math.sin(p), 0.0),
        "LeftUpperArm": lambda p: euler_xyz_to_quat(0.0, 0.0, -2.5 * math.sin(p)),
        "RightUpperArm": lambda p: euler_xyz_to_quat(0.0, 0.0, 2.5 * math.sin(p)),
    }
    for bname, fn in idle_specs.items():
        quats = np.stack([fn(float(p)) for p in phi_idle], axis=0).astype(np.float32)
        idle_channels.append({"node": node_of[bname], "path": "rotation", "times": t_idle, "values": quats})

    animations.append({"name": "Idle", "channels": idle_channels})

    # 2. Walk (1.0s loop, 9 keyframes)
    t_walk = np.linspace(0.0, 1.0, 9, dtype=np.float32)
    phi_walk = 2.0 * np.pi * (t_walk / 1.0)

    walk_channels: List[Dict[str, Any]] = []
    # Double-frequency vertical stride bob on Hips
    hips_t_walk = np.repeat(hips_bind[None, :], len(t_walk), axis=0)
    hips_t_walk[:, 1] += (0.015 * height * np.abs(np.sin(phi_walk))).astype(np.float32)
    walk_channels.append({"node": node_of["Hips"], "path": "translation", "times": t_walk, "values": hips_t_walk})

    # Note: In glTF (+Y up, +Z forward), positive +X rotation swings a -Y limb backward (-Z);
    # negative -X rotation swings a -Y limb forward (+Z).
    def knee_bend(phase: float) -> float:
        # Knee bends backward (+X) during swing phase
        return max(0.0, math.sin(phase - 0.6)) * 36.0 + 4.0

    walk_specs = {
        "Hips": lambda p: euler_xyz_to_quat(2.0, 6.0 * math.sin(p), 2.5 * math.cos(p)),
        "Spine": lambda p: euler_xyz_to_quat(2.0, -4.0 * math.sin(p), -1.5 * math.cos(p)),
        "Chest": lambda p: euler_xyz_to_quat(1.5, -5.0 * math.sin(p), -1.0 * math.cos(p)),
        "Head": lambda p: euler_xyz_to_quat(-2.5, 3.0 * math.sin(p), 0.0),
        "LeftUpperLeg": lambda p: euler_xyz_to_quat(-26.0 * math.sin(p), 0.0, 0.0),
        "LeftLowerLeg": lambda p: euler_xyz_to_quat(knee_bend(p), 0.0, 0.0),
        "LeftFoot": lambda p: euler_xyz_to_quat(-10.0 * math.cos(p), 0.0, 0.0),
        "RightUpperLeg": lambda p: euler_xyz_to_quat(26.0 * math.sin(p), 0.0, 0.0),
        "RightLowerLeg": lambda p: euler_xyz_to_quat(knee_bend(p + math.pi), 0.0, 0.0),
        "RightFoot": lambda p: euler_xyz_to_quat(10.0 * math.cos(p), 0.0, 0.0),
        "LeftUpperArm": lambda p: euler_xyz_to_quat(20.0 * math.sin(p), 0.0, 0.0),
        "LeftLowerArm": lambda p: euler_xyz_to_quat(-14.0 - 8.0 * max(0.0, -math.sin(p)), 0.0, 0.0),
        "RightUpperArm": lambda p: euler_xyz_to_quat(-20.0 * math.sin(p), 0.0, 0.0),
        "RightLowerArm": lambda p: euler_xyz_to_quat(-14.0 - 8.0 * max(0.0, math.sin(p)), 0.0, 0.0),
    }
    for bname, fn in walk_specs.items():
        quats = np.stack([fn(float(p)) for p in phi_walk], axis=0).astype(np.float32)
        walk_channels.append({"node": node_of[bname], "path": "rotation", "times": t_walk, "values": quats})

    animations.append({"name": "Walk", "channels": walk_channels})
    return animations


# ---------------------------------------------------------------------------
# Spec-Compliant Binary glTF 2.0 (.glb) Writer
# ---------------------------------------------------------------------------

COMPONENT_TYPE_USHORT = 5123
COMPONENT_TYPE_UINT = 5125
COMPONENT_TYPE_FLOAT = 5126
TARGET_ARRAY_BUFFER = 34962
TARGET_ELEMENT_ARRAY_BUFFER = 34963


class _GLBBufferBuilder:
    """Packs typed numpy arrays into a single 4-byte-aligned glTF BIN buffer."""

    def __init__(self) -> None:
        self.buf = bytearray()
        self.buffer_views: List[Dict[str, Any]] = []
        self.accessors: List[Dict[str, Any]] = []

    def add_accessor(
        self,
        array: np.ndarray,
        component_type: int,
        accessor_type: str,
        target: Optional[int] = None,
        include_minmax: bool = False,
    ) -> int:
        raw = np.ascontiguousarray(array).tobytes()
        # Pad buffer to 4-byte alignment before writing
        pad = (-len(self.buf)) % 4
        if pad:
            self.buf.extend(b"\x00" * pad)

        byte_offset = len(self.buf)
        self.buf.extend(raw)

        bv: Dict[str, Any] = {
            "buffer": 0,
            "byteOffset": byte_offset,
            "byteLength": len(raw),
        }
        if target is not None:
            bv["target"] = target
        bv_idx = len(self.buffer_views)
        self.buffer_views.append(bv)

        acc: Dict[str, Any] = {
            "bufferView": bv_idx,
            "byteOffset": 0,
            "componentType": component_type,
            "count": int(array.shape[0]),
            "type": accessor_type,
        }
        if include_minmax:
            if array.ndim == 1:
                acc["min"] = [float(array.min())]
                acc["max"] = [float(array.max())]
            else:
                acc["min"] = [float(v) for v in array.min(axis=0)]
                acc["max"] = [float(v) for v in array.max(axis=0)]
        acc_idx = len(self.accessors)
        self.accessors.append(acc)
        return acc_idx

    def finalize_bytes(self) -> bytes:
        pad = (-len(self.buf)) % 4
        if pad:
            self.buf.extend(b"\x00" * pad)
        return bytes(self.buf)


def write_skinned_glb(
    output_path: Path,
    mesh: trimesh.Trimesh,
    joints: Dict[str, np.ndarray],
    joints_0: np.ndarray,
    weights_0: np.ndarray,
    vertex_colors: Optional[np.ndarray] = None,
    add_demo_anim: bool = False,
) -> Dict[str, Any]:
    """Write a complete, spec-compliant binary glTF 2.0 (.glb) skinned humanoid file."""
    verts = np.asarray(mesh.vertices, dtype=np.float32)
    normals = np.asarray(mesh.vertex_normals, dtype=np.float32)
    # Normalize normals safely
    n_len = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.where(n_len > 1e-8, normals / np.maximum(n_len, 1e-8), np.array([0.0, 1.0, 0.0], dtype=np.float32))
    faces = np.asarray(mesh.faces, dtype=np.int64).ravel()

    builder = _GLBBufferBuilder()

    # Mesh geometry accessors
    pos_acc = builder.add_accessor(verts, COMPONENT_TYPE_FLOAT, "VEC3", TARGET_ARRAY_BUFFER, include_minmax=True)
    norm_acc = builder.add_accessor(normals, COMPONENT_TYPE_FLOAT, "VEC3", TARGET_ARRAY_BUFFER)
    joints_acc = builder.add_accessor(joints_0.astype(np.uint16), COMPONENT_TYPE_USHORT, "VEC4", TARGET_ARRAY_BUFFER)
    weights_acc = builder.add_accessor(weights_0.astype(np.float32), COMPONENT_TYPE_FLOAT, "VEC4", TARGET_ARRAY_BUFFER)

    attributes: Dict[str, int] = {
        "POSITION": pos_acc,
        "NORMAL": norm_acc,
        "JOINTS_0": joints_acc,
        "WEIGHTS_0": weights_acc,
    }
    if vertex_colors is not None:
        color_acc = builder.add_accessor(
            vertex_colors.astype(np.float32), COMPONENT_TYPE_FLOAT, "VEC4", TARGET_ARRAY_BUFFER
        )
        attributes["COLOR_0"] = color_acc

    if len(verts) <= 65535:
        idx_acc = builder.add_accessor(faces.astype(np.uint16), COMPONENT_TYPE_USHORT, "SCALAR", TARGET_ELEMENT_ARRAY_BUFFER)
    else:
        idx_acc = builder.add_accessor(faces.astype(np.uint32), COMPONENT_TYPE_UINT, "SCALAR", TARGET_ELEMENT_ARRAY_BUFFER)

    # Inverse bind matrices: M_bind_j is pure translation by joints[name], so M_inv_j translates by -joints[name].
    # glTF 2.0 stores MAT4 in column-major order!
    ibm_list = []
    for name in BONE_NAMES:
        p = joints[name]
        inv_row_major = np.eye(4, dtype=np.float32)
        inv_row_major[0, 3] = -float(p[0])
        inv_row_major[1, 3] = -float(p[1])
        inv_row_major[2, 3] = -float(p[2])
        ibm_list.append(inv_row_major.T.reshape(16))  # column-major 16 floats
    ibm_array = np.stack(ibm_list, axis=0).astype(np.float32)
    ibm_acc = builder.add_accessor(ibm_array, COMPONENT_TYPE_FLOAT, "MAT4", target=None)

    # Scene nodes:
    #   Node 0: CharacterRoot (children: [1, 2])
    #   Node 1: HumanoidMesh (mesh: 0, skin: 0)
    #   Node 2..20: 19 Skeleton joint nodes (Hips .. RightFoot)
    joint_node_offset = 2
    joint_node_indices = [joint_node_offset + i for i in range(len(BONE_NAMES))]

    children_map: Dict[int, List[int]] = {i: [] for i in range(len(BONE_NAMES))}
    for i, parent_idx in enumerate(BONE_PARENTS):
        if parent_idx is not None:
            children_map[parent_idx].append(joint_node_offset + i)

    nodes: List[Dict[str, Any]] = [
        {"name": "CharacterRoot", "children": [1, joint_node_offset]},
        {"name": "HumanoidMesh", "mesh": 0, "skin": 0},
    ]
    for i, name in enumerate(BONE_NAMES):
        parent_idx = BONE_PARENTS[i]
        if parent_idx is None:
            local_t = joints[name]
        else:
            local_t = joints[name] - joints[BONE_NAMES[parent_idx]]
        node_obj: Dict[str, Any] = {
            "name": name,
            "translation": [float(local_t[0]), float(local_t[1]), float(local_t[2])],
        }
        if children_map[i]:
            node_obj["children"] = children_map[i]
        nodes.append(node_obj)

    # Animations
    gltf_animations: List[Dict[str, Any]] = []
    if add_demo_anim:
        height = float(verts[:, 1].max() - verts[:, 1].min())
        anim_defs = build_demo_animations(joints, joint_node_indices, height)
        for anim in anim_defs:
            samplers: List[Dict[str, Any]] = []
            channels: List[Dict[str, Any]] = []
            for ch in anim["channels"]:
                t_acc = builder.add_accessor(ch["times"], COMPONENT_TYPE_FLOAT, "SCALAR", target=None, include_minmax=True)
                v_type = "VEC3" if ch["path"] == "translation" else "VEC4"
                v_acc = builder.add_accessor(ch["values"], COMPONENT_TYPE_FLOAT, v_type, target=None)
                s_idx = len(samplers)
                samplers.append({"input": t_acc, "interpolation": "LINEAR", "output": v_acc})
                channels.append({"sampler": s_idx, "target": {"node": ch["node"], "path": ch["path"]}})
            gltf_animations.append({"name": anim["name"], "channels": channels, "samplers": samplers})

    bin_bytes = builder.finalize_bytes()

    gltf_json: Dict[str, Any] = {
        "asset": {
            "version": "2.0",
            "generator": "game-3d-humanoid-autorig v1.0",
        },
        "scene": 0,
        "scenes": [{"name": "HumanoidScene", "nodes": [0]}],
        "nodes": nodes,
        "materials": [
            {
                "name": "HumanoidMaterial",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.82, 0.82, 0.85, 1.0],
                    "metallicFactor": 0.05,
                    "roughnessFactor": 0.65,
                },
            }
        ],
        "meshes": [
            {
                "name": "HumanoidMesh",
                "primitives": [
                    {
                        "attributes": attributes,
                        "indices": idx_acc,
                        "material": 0,
                        "mode": 4,
                    }
                ],
            }
        ],
        "skins": [
            {
                "name": "HumanoidSkin",
                "inverseBindMatrices": ibm_acc,
                "skeleton": joint_node_offset,
                "joints": joint_node_indices,
            }
        ],
        "accessors": builder.accessors,
        "bufferViews": builder.buffer_views,
        "buffers": [{"byteLength": len(bin_bytes)}],
    }
    if gltf_animations:
        gltf_json["animations"] = gltf_animations

    json_bytes = json.dumps(gltf_json, separators=(",", ":")).encode("utf-8")
    json_pad = (-len(json_bytes)) % 4
    if json_pad:
        json_bytes += b" " * json_pad

    total_length = 12 + 8 + len(json_bytes) + 8 + len(bin_bytes)
    header = struct.pack("<III", 0x46546C67, 2, total_length)
    json_chunk = struct.pack("<II", len(json_bytes), 0x4E4F534A) + json_bytes
    bin_chunk = struct.pack("<II", len(bin_bytes), 0x004E4942) + bin_bytes

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as f:
        f.write(header)
        f.write(json_chunk)
        f.write(bin_chunk)

    return {
        "glb_path": str(output_path),
        "glb_bytes": total_length,
        "animation_names": [a["name"] for a in gltf_animations],
        "has_vertex_colors": vertex_colors is not None,
    }


# ---------------------------------------------------------------------------
# Binary GLB Parser & Spec Verifier
# ---------------------------------------------------------------------------

def _read_accessor(gltf: Dict[str, Any], bin_data: bytes, acc_idx: int) -> np.ndarray:
    acc = gltf["accessors"][acc_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    count = acc["count"]
    ctype = acc["componentType"]
    atype = acc["type"]

    dtype_map = {
        5120: np.int8,
        5121: np.uint8,
        5122: np.int16,
        5123: np.uint16,
        5125: np.uint32,
        5126: np.float32,
    }
    comps_map = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
    dtype = dtype_map[ctype]
    n_comp = comps_map[atype]
    arr = np.frombuffer(bin_data, dtype=dtype, count=count * n_comp, offset=offset)
    if n_comp == 1:
        return arr.copy()
    if atype == "MAT4":
        # Column-major in glTF -> transpose each 4x4 to row-major for numpy matmul
        return arr.reshape(count, 4, 4).transpose(0, 2, 1).copy()
    return arr.reshape(count, n_comp).copy()


def verify_glb_rig(glb_path: Path) -> Dict[str, Any]:
    """Parse a binary .glb directly from bytes and validate glTF 2.0 skinning & animations."""
    raw = glb_path.read_bytes()
    magic, version, length = struct.unpack_from("<III", raw, 0)
    assert magic == 0x46546C67, f"Bad GLB magic: {hex(magic)}"
    assert version == 2, f"Unsupported glTF version: {version}"
    assert length == len(raw), f"GLB length mismatch: header={length}, actual={len(raw)}"

    json_len, json_type = struct.unpack_from("<II", raw, 12)
    assert json_type == 0x4E4F534A, "First chunk is not JSON"
    gltf = json.loads(raw[20 : 20 + json_len].decode("utf-8"))

    bin_header_off = 20 + json_len
    bin_len, bin_type = struct.unpack_from("<II", raw, bin_header_off)
    assert bin_type == 0x004E4942, "Second chunk is not BIN"
    bin_data = raw[bin_header_off + 8 : bin_header_off + 8 + bin_len]

    # 1. Verify 19 joints and exact names
    assert "skins" in gltf and len(gltf["skins"]) == 1, "Missing skins[0]"
    skin = gltf["skins"][0]
    joint_nodes = skin["joints"]
    assert len(joint_nodes) == 19, f"Expected 19 joints, found {len(joint_nodes)}"
    parsed_names = [gltf["nodes"][ni]["name"] for ni in joint_nodes]
    assert parsed_names == BONE_NAMES, f"Bone names mismatch: {parsed_names}"

    # 2. Verify M_world * inverseBindMatrix == I for all 19 joints
    nodes = gltf["nodes"]
    world_mats: Dict[int, np.ndarray] = {}

    def traverse(node_idx: int, parent_m: np.ndarray) -> None:
        node = nodes[node_idx]
        local_m = np.eye(4, dtype=np.float64)
        if "translation" in node:
            t = node["translation"]
            local_m[0, 3], local_m[1, 3], local_m[2, 3] = t[0], t[1], t[2]
        wm = parent_m @ local_m
        world_mats[node_idx] = wm
        for ch in node.get("children", []):
            traverse(ch, wm)

    for root_idx in gltf["scenes"][gltf["scene"]]["nodes"]:
        traverse(root_idx, np.eye(4, dtype=np.float64))

    ibms = _read_accessor(gltf, bin_data, skin["inverseBindMatrices"]).astype(np.float64)
    assert ibms.shape == (19, 4, 4), f"Bad IBM shape: {ibms.shape}"
    max_ibm_err = 0.0
    for j_i, node_idx in enumerate(joint_nodes):
        prod = world_mats[node_idx] @ ibms[j_i]
        err = float(np.max(np.abs(prod - np.eye(4))))
        max_ibm_err = max(max_ibm_err, err)
    assert max_ibm_err < 1e-5, f"M * invBind != I (max err {max_ibm_err})"

    # 3. Verify JOINTS_0 and WEIGHTS_0
    prim = gltf["meshes"][0]["primitives"][0]
    attrs = prim["attributes"]
    for req in ("POSITION", "NORMAL", "JOINTS_0", "WEIGHTS_0"):
        assert req in attrs, f"Missing attribute {req}"

    pos = _read_accessor(gltf, bin_data, attrs["POSITION"])
    j0 = _read_accessor(gltf, bin_data, attrs["JOINTS_0"])
    w0 = _read_accessor(gltf, bin_data, attrs["WEIGHTS_0"])
    assert j0.dtype == np.uint16 and j0.shape == (len(pos), 4)
    assert w0.dtype == np.float32 and w0.shape == (len(pos), 4)
    assert int(j0.max()) < 19, f"Out-of-range joint index {j0.max()}"
    assert float(w0.min()) >= 0.0, f"Negative weight {w0.min()}"
    max_w_err = float(np.max(np.abs(w0.sum(axis=1) - 1.0)))
    assert max_w_err < 1e-5, f"Weight sum error too high: {max_w_err}"

    # 4. Verify animations if present
    anim_summary: List[Dict[str, Any]] = []
    max_quat_err = 0.0
    for anim in gltf.get("animations", []):
        ch_count = len(anim["channels"])
        assert ch_count > 0, f"Animation {anim['name']} has no channels"
        for ch in anim["channels"]:
            samp = anim["samplers"][ch["sampler"]]
            times = _read_accessor(gltf, bin_data, samp["input"])
            vals = _read_accessor(gltf, bin_data, samp["output"])
            assert len(times) == len(vals) and len(times) >= 2
            assert np.all(np.diff(times) > 0), "Animation timestamps not strictly increasing"
            if ch["target"]["path"] == "rotation":
                q_norms = np.linalg.norm(vals, axis=1)
                max_quat_err = max(max_quat_err, float(np.max(np.abs(q_norms - 1.0))))
        anim_summary.append({"name": anim["name"], "channels": ch_count, "samplers": len(anim["samplers"])})
    assert max_quat_err < 1e-5, f"Non-unit animation quaternion (err={max_quat_err})"

    return {
        "glb_valid": True,
        "joint_count": len(joint_nodes),
        "vertex_count": int(len(pos)),
        "max_ibm_identity_error": max_ibm_err,
        "max_weight_sum_error": max_w_err,
        "max_anim_quat_norm_error": max_quat_err,
        "animations": anim_summary,
    }


# ---------------------------------------------------------------------------
# Subcommand: rig
# ---------------------------------------------------------------------------

def run_rig(
    input_mesh: Path,
    output_dir: Path,
    add_demo_anim: bool = False,
    smooth_iters: int = 4,
) -> Dict[str, Any]:
    mesh, colors, mesh_info = load_and_ground_mesh(input_mesh)
    joints = estimate_humanoid_joints(mesh)
    joints_0, weights_0, weight_stats = compute_skin_weights(mesh, joints, smooth_iters=smooth_iters)

    output_dir.mkdir(parents=True, exist_ok=True)
    glb_path = output_dir / "rigged_humanoid.glb"
    export_info = write_skinned_glb(
        output_path=glb_path,
        mesh=mesh,
        joints=joints,
        joints_0=joints_0,
        weights_0=weights_0,
        vertex_colors=colors,
        add_demo_anim=add_demo_anim,
    )
    validation = verify_glb_rig(glb_path)

    manifest = {
        "input_mesh": str(input_mesh),
        "output_glb": str(glb_path),
        "mesh_info": mesh_info,
        "skeleton": {
            "profile": "Humanoid-19 (Godot 4 SkeletonProfileHumanoid / Unity Humanoid / Mixamo)",
            "bone_count": len(BONE_NAMES),
            "hierarchy": [
                {
                    "index": i,
                    "name": name,
                    "parent": parent,
                    "world_position": [round(float(v), 5) for v in joints[name]],
                }
                for i, (name, parent) in enumerate(BONE_SPECS)
            ],
        },
        "skinning_stats": weight_stats,
        "export_info": export_info,
        "gltf_validation": validation,
    }
    manifest_path = output_dir / "rig_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


# ---------------------------------------------------------------------------
# Subcommand: self-test (Synthetic 3D A-Pose Humanoid + Full Binary GLB Verification)
# ---------------------------------------------------------------------------

def synthesize_apose_humanoid() -> trimesh.Trimesh:
    """Synthesize a clean 1.75m 3D A-pose humanoid mesh (torso, head, 2 arms, 2 legs)."""
    parts: List[trimesh.Trimesh] = []

    def add_capsule_between(p0: Tuple[float, float, float], p1: Tuple[float, float, float], radius: float) -> None:
        a = np.asarray(p0, dtype=np.float64)
        b = np.asarray(p1, dtype=np.float64)
        vec = b - a
        length = float(np.linalg.norm(vec))
        cap = trimesh.creation.capsule(height=max(length, 1e-4), radius=radius, count=[8, 12])
        # trimesh capsule is centered at origin along +Z
        z_axis = np.array([0.0, 0.0, 1.0])
        dir_v = vec / max(length, 1e-8)
        rot = trimesh.geometry.align_vectors(z_axis, dir_v)
        cap.apply_transform(rot)
        cap.apply_translation(0.5 * (a + b))
        parts.append(cap)

    # Torso & pelvis
    add_capsule_between((0.0, 0.90, 0.0), (0.0, 1.33, 0.0), radius=0.145)
    # Neck
    add_capsule_between((0.0, 1.36, 0.0), (0.0, 1.47, 0.0), radius=0.055)
    # Head
    head = trimesh.creation.icosphere(subdivisions=2, radius=0.115)
    head.apply_scale([0.92, 1.08, 0.98])
    head.apply_translation([0.0, 1.62, 0.01])
    parts.append(head)

    # Arms (A-pose, angled ~42 degrees down from horizontal)
    for sign in (1.0, -1.0):
        sh = (sign * 0.19, 1.36, 0.0)
        el = (sign * 0.39, 1.15, -0.01)
        wr = (sign * 0.56, 0.94, 0.01)
        tip = (sign * 0.63, 0.86, 0.02)
        add_capsule_between(sh, el, radius=0.052)
        add_capsule_between(el, wr, radius=0.044)
        add_capsule_between(wr, tip, radius=0.036)

    # Legs & Feet
    for sign in (1.0, -1.0):
        hip = (sign * 0.105, 0.85, 0.0)
        knee = (sign * 0.11, 0.47, 0.01)
        ankle = (sign * 0.11, 0.08, 0.0)
        toe = (sign * 0.11, 0.045, 0.13)
        add_capsule_between(hip, knee, radius=0.072)
        add_capsule_between(knee, ankle, radius=0.055)
        add_capsule_between((sign * 0.11, 0.045, -0.03), toe, radius=0.045)

    combined = trimesh.util.concatenate(parts)
    # Add subtle vertex colors to verify COLOR_0 preservation
    vc = np.tile(np.array([195, 205, 220, 255], dtype=np.uint8), (len(combined.vertices), 1))
    combined.visual = trimesh.visual.ColorVisuals(mesh=combined, vertex_colors=vc)
    return combined


def run_self_test() -> None:
    with tempfile.TemporaryDirectory(prefix="humanoid_autorig_test_") as tmp:
        tmp_dir = Path(tmp)
        src_obj = tmp_dir / "synthetic_apose.glb"
        out_dir = tmp_dir / "out"

        synth = synthesize_apose_humanoid()
        synth.export(str(src_obj))

        manifest = run_rig(src_obj, out_dir, add_demo_anim=True, smooth_iters=4)
        glb_path = Path(manifest["output_glb"])

        # Secondary check: ensure trimesh can also reload the exported .glb cleanly
        reloaded = trimesh.load(str(glb_path))
        assert reloaded is not None, "trimesh failed to reload exported .glb"

        val = manifest["gltf_validation"]
        assert val["glb_valid"] is True
        assert val["joint_count"] == 19
        assert val["max_ibm_identity_error"] < 1e-5
        assert val["max_weight_sum_error"] < 1e-5
        assert val["max_anim_quat_norm_error"] < 1e-5
        anim_names = [a["name"] for a in val["animations"]]
        assert anim_names == ["Idle", "Walk"], f"Unexpected animations: {anim_names}"

        metrics = {
            "status": "SELF-TEST PASSED",
            "vertex_count": val["vertex_count"],
            "triangle_count": manifest["mesh_info"]["triangle_count"],
            "height_m": manifest["mesh_info"]["height_m"],
            "joint_count": val["joint_count"],
            "max_ibm_identity_error": val["max_ibm_identity_error"],
            "max_weight_sum_error": val["max_weight_sum_error"],
            "mean_active_influences": manifest["skinning_stats"]["mean_active_influences"],
            "max_anim_quat_norm_error": val["max_anim_quat_norm_error"],
            "animations": val["animations"],
            "glb_bytes": manifest["export_info"]["glb_bytes"],
        }
        print("SELF-TEST PASSED")
        print(json.dumps(metrics, indent=2))


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        prog="humanoid_autorig.py",
        description="Pure-Python 3D Humanoid Auto-Rigging & glTF 2.0 Skinning Pipeline.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_rig = sub.add_parser("rig", help="Auto-rig a static A-pose/T-pose humanoid mesh to skinned glTF 2.0 .glb")
    p_rig.add_argument("input_mesh", type=Path, help="Input static mesh (.glb, .gltf, .obj, .ply, .stl)")
    p_rig.add_argument("--output-dir", type=Path, required=True, help="Directory for rigged_humanoid.glb and rig_manifest.json")
    p_rig.add_argument("--add-demo-anim", action="store_true", help="Embed procedural Idle and Walk glTF animations")
    p_rig.add_argument("--smooth-iters", type=int, default=4, help="Laplacian mesh-graph weight smoothing iterations (default: 4)")

    sub.add_parser("self-test", help="Run synthetic A-pose humanoid auto-rig and binary GLB spec verification")

    args = parser.parse_args()
    if args.command == "rig":
        manifest = run_rig(
            input_mesh=args.input_mesh,
            output_dir=args.output_dir,
            add_demo_anim=args.add_demo_anim,
            smooth_iters=args.smooth_iters,
        )
        print(json.dumps(manifest, indent=2))
        return 0
    if args.command == "self-test":
        run_self_test()
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
