#!/usr/bin/env python3
"""2D Character Skeletal Part Cutter, Joint Overlap Padding & Spine/Godot Skeleton2D Exporter.

Slices a transparent RGBA 2D character sprite into hierarchical skeletal parts
(via automatic humanoid silhouette partitioning or a user-supplied JSON/mask spec),
extends rounded circular joint-cap overlap at every joint pivot using nearest-interior
RGB dilation so limb rotations up to +-45 deg show zero seam gaps, and exports:
  - Trimmed RGBA part PNGs (<output_dir>/parts/<part>.png)
  - Spine-compatible JSON (<output_dir>/skeleton.json)
  - Godot 4 Skeleton2D / Bone2D / Sprite2D scene (<output_dir>/character_rig.tscn)
  - Rig manifest (<output_dir>/rig_manifest.json)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage


# Standard back-to-front draw order for 6-part humanoid cutout rigs
HUMANOID_DRAW_ORDER = ["arm_l", "leg_l", "leg_r", "torso", "head", "arm_r"]

# Godot node PascalCase names for humanoid parts
def to_pascal_case(name: str) -> str:
    return "".join(seg.capitalize() for seg in name.replace("-", "_").split("_") if seg)


@dataclass
class PartSpec:
    name: str
    parent: str
    pivot: Tuple[float, float]  # (x, y) in full-image pixel coordinates
    tip: Tuple[float, float]    # (x, y) distal end for bone length & angle
    draw_order: int
    mask: np.ndarray            # bool (H, W)
    joint_radius: float = 0.0   # 0 => auto-compute
    apply_joint_cap: bool = True


@dataclass
class ExportedPart:
    name: str
    parent: str
    pivot: Tuple[float, float]
    tip: Tuple[float, float]
    draw_order: int
    bbox: Tuple[int, int, int, int]  # (x0, y0, x1, y1) in full-image coords
    width: int
    height: int
    center: Tuple[float, float]      # (cx, cy) in full-image coords
    joint_radius: float
    overlap_pixels_added: int
    opaque_pixels: int
    png_path: str
    rel_png_path: str


def _alpha_bbox(alpha: np.ndarray, threshold: int = 16) -> Tuple[int, int, int, int]:
    ys, xs = np.where(alpha > threshold)
    if len(xs) == 0:
        raise ValueError("Input sprite has no visible foreground pixels (alpha > 16).")
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _row_runs(row_bool: np.ndarray) -> List[Tuple[int, int]]:
    """Return list of (start_x, end_x_exclusive) contiguous True runs in a 1D bool array."""
    padded = np.concatenate(([False], row_bool, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def partition_humanoid_silhouette(
    rgba: np.ndarray,
    alpha_threshold: int = 16,
) -> Tuple[Tuple[float, float], List[PartSpec]]:
    """Automatically partition an RGBA humanoid silhouette into 6 anatomical parts:
    torso, head, arm_l, arm_r, leg_l, leg_r.

    Returns:
        root_pivot: (root_x, root_y) at bottom-center of character
        parts: list of PartSpec in parent-before-child order
    """
    h, w, _ = rgba.shape
    fg = rgba[:, :, 3] > alpha_threshold
    x0, y0, x1, y1 = _alpha_bbox(rgba[:, :, 3], threshold=alpha_threshold)
    fw = float(x1 - x0)
    fh = float(y1 - y0)

    # Estimate horizontal symmetry center cx from central torso band
    band_y0 = int(round(y0 + 0.25 * fh))
    band_y1 = int(round(y0 + 0.55 * fh))
    _, band_xs = np.where(fg[band_y0:band_y1, :])
    cx = float(np.median(band_xs)) if len(band_xs) > 0 else 0.5 * (x0 + x1)

    # 1. Detect neck Y: narrowest horizontal span in [0.14*fh, 0.32*fh]
    neck_s = max(y0 + 1, int(round(y0 + 0.14 * fh)))
    neck_e = min(y1 - 1, int(round(y0 + 0.32 * fh)))
    best_neck_y = int(round(y0 + 0.22 * fh))
    best_neck_w = float("inf")
    for y in range(neck_s, neck_e + 1):
        xs = np.where(fg[y, :])[0]
        if len(xs) > 0:
            span = int(xs.max() - xs.min() + 1)
            if span < best_neck_w:
                best_neck_w = span
                best_neck_y = y
    y_neck = float(best_neck_y)

    # 2. Detect crotch / hip split Y: first row in [0.46*fh, 0.72*fh] with a central gap
    hip_s = max(best_neck_y + 4, int(round(y0 + 0.46 * fh)))
    hip_e = min(y1 - 2, int(round(y0 + 0.72 * fh)))
    crotch_y: Optional[int] = None
    cx_int = int(round(cx))
    for y in range(hip_s, hip_e + 1):
        runs = _row_runs(fg[y, :])
        # Filter tiny noise runs
        major_runs = [r for r in runs if (r[1] - r[0]) >= max(3, int(0.02 * fw))]
        left_runs = [r for r in major_runs if r[1] <= cx_int + max(3, int(0.04 * fw))]
        right_runs = [r for r in major_runs if r[0] >= cx_int - max(3, int(0.04 * fw))]
        if len(major_runs) >= 2 and left_runs and right_runs and not fg[y, cx_int]:
            crotch_y = y
            break
    if crotch_y is not None:
        y_hip = max(y0 + 0.48 * fh, min(y0 + 0.64 * fh, float(crotch_y) - 0.03 * fh))
    else:
        y_hip = y0 + 0.56 * fh

    # 3. Detect torso lateral edges using central run containing cx in [y_neck, y_hip]
    torso_l_samples: List[int] = []
    torso_r_samples: List[int] = []
    t_start = int(round(y_neck + 0.20 * (y_hip - y_neck)))
    t_end = int(round(y_hip))
    for y in range(max(y0, t_start), min(y1, t_end)):
        runs = _row_runs(fg[y, :])
        if len(runs) >= 2:
            for r0, r1 in runs:
                if r0 <= cx_int < r1:
                    torso_l_samples.append(r0)
                    torso_r_samples.append(r1)
                    break

    if len(torso_l_samples) >= 3:
        x_torso_l = float(np.median(torso_l_samples))
        x_torso_r = float(np.median(torso_r_samples))
    else:
        # Fallback anatomical torso half-width
        half_w = min(0.24 * fw, 0.14 * fh)
        x_torso_l = cx - half_w
        x_torso_r = cx + half_w

    # Ensure sensible torso bounds
    min_half_torso = max(6.0, 0.06 * fh)
    if x_torso_r - x_torso_l < 2.0 * min_half_torso:
        x_torso_l = cx - min_half_torso
        x_torso_r = cx + min_half_torso

    yy, xx = np.mgrid[0:h, 0:w]

    # 4. Initial anatomical region assignment
    head_mask = fg & (yy <= y_neck)
    # Keep head connected component closest to top-center
    if np.any(head_mask):
        lbl, n_cc = ndimage.label(head_mask)
        if n_cc > 1:
            best_cc = max(
                range(1, n_cc + 1),
                key=lambda k: int(np.sum(lbl == k)),
            )
            head_mask = lbl == best_cc

    body_fg = fg & (~head_mask)

    # Arms: pixels outside torso lateral bounds above hip+12% height, plus downward-connected forearm/hand pixels
    arm_l_seed = body_fg & (xx < x_torso_l) & (yy <= y_hip + 0.12 * fh)
    arm_r_seed = body_fg & (xx > x_torso_r) & (yy <= y_hip + 0.12 * fh)

    # Extend arm masks to any connected pixels outside [x_torso_l, x_torso_r] below y_hip (hanging hands)
    outside_torso = body_fg & ((xx < x_torso_l) | (xx > x_torso_r))
    out_lbl, _ = ndimage.label(outside_torso)
    arm_l_mask = arm_l_seed.copy()
    arm_r_mask = arm_r_seed.copy()
    if np.any(arm_l_seed):
        seed_ids = set(np.unique(out_lbl[arm_l_seed])) - {0}
        for sid in seed_ids:
            arm_l_mask |= (out_lbl == sid) & (xx < cx)
    if np.any(arm_r_seed):
        seed_ids = set(np.unique(out_lbl[arm_r_seed])) - {0}
        for sid in seed_ids:
            arm_r_mask |= (out_lbl == sid) & (xx >= cx)

    # Legs: remaining foreground below y_hip
    rem_after_arms = body_fg & (~arm_l_mask) & (~arm_r_mask)
    leg_l_mask = rem_after_arms & (yy > y_hip) & (xx < cx)
    leg_r_mask = rem_after_arms & (yy > y_hip) & (xx >= cx)

    # Torso: remaining central foreground
    torso_mask = rem_after_arms & (~leg_l_mask) & (~leg_r_mask)

    # Reassign any stray tiny fragments so every foreground pixel belongs to one part
    raw_masks = {
        "torso": torso_mask,
        "head": head_mask,
        "arm_l": arm_l_mask,
        "arm_r": arm_r_mask,
        "leg_l": leg_l_mask,
        "leg_r": leg_r_mask,
    }
    cleaned_masks: Dict[str, np.ndarray] = {}
    for name, m in raw_masks.items():
        if not np.any(m):
            cleaned_masks[name] = m
            continue
        lbl, n_cc = ndimage.label(m)
        if n_cc <= 1:
            cleaned_masks[name] = m
            continue
        sizes = ndimage.sum(m, lbl, range(1, n_cc + 1))
        max_sz = float(np.max(sizes))
        keep = np.zeros_like(m, dtype=bool)
        for idx, sz in enumerate(sizes, start=1):
            if sz >= max(4.0, 0.08 * max_sz):
                keep |= (lbl == idx)
        cleaned_masks[name] = keep

    # Assign any unassigned foreground pixels to nearest part mask
    assigned = np.zeros_like(fg, dtype=bool)
    for m in cleaned_masks.values():
        assigned |= m
    orphans = fg & (~assigned)
    if np.any(orphans):
        part_names = list(cleaned_masks.keys())
        dist_stack = []
        for name in part_names:
            if np.any(cleaned_masks[name]):
                d = ndimage.distance_transform_edt(~cleaned_masks[name])
            else:
                d = np.full((h, w), 1e9, dtype=np.float64)
            dist_stack.append(d)
        nearest_idx = np.argmin(np.stack(dist_stack, axis=0), axis=0)
        oy, ox = np.where(orphans)
        for py_o, px_o in zip(oy, ox):
            cleaned_masks[part_names[int(nearest_idx[py_o, px_o])]][py_o, px_o] = True

    # 5. Compute anatomical joint pivots and distal tips
    torso_h = max(8.0, y_hip - y_neck)
    sh_min_y = y_neck + 0.08 * torso_h
    sh_max_y = y_neck + 0.36 * torso_h

    def _shoulder_y(arm_m: np.ndarray, edge_x: float, side: int, fallback_y: float) -> float:
        # Restrict attachment search strictly to upper-torso shoulder zone (never fooled by capes/skirts)
        band_w = max(6.0, 0.05 * fw)
        upper_zone = (yy >= y_neck) & (yy <= y_neck + 0.45 * torso_h)
        if side < 0:
            near = arm_m & upper_zone & (xx >= edge_x - band_w) & (xx <= edge_x + 2.0)
        else:
            near = arm_m & upper_zone & (xx >= edge_x - 2.0) & (xx <= edge_x + band_w)
        ays, _ = np.where(near)
        if len(ays) >= 4:
            val = float(np.percentile(ays, 35))
            return float(np.clip(val, sh_min_y, sh_max_y))
        return float(np.clip(fallback_y, sh_min_y, sh_max_y))

    y_shoulder_default = y_neck + 0.20 * (y_hip - y_neck)
    y_shoulder_l = _shoulder_y(cleaned_masks["arm_l"], x_torso_l, -1, y_shoulder_default)
    y_shoulder_r = _shoulder_y(cleaned_masks["arm_r"], x_torso_r, +1, y_shoulder_default)
    y_shoulder = 0.5 * (y_shoulder_l + y_shoulder_r)

    root_pivot = (cx, float(y1))
    torso_pivot = (cx, y_hip)
    head_pivot = (cx, y_neck)
    arm_l_pivot = (x_torso_l, y_shoulder)
    arm_r_pivot = (x_torso_r, y_shoulder)

    # Hip pivots centered horizontally over each leg's upper thigh
    def _leg_hip_x(leg_m: np.ndarray, default_x: float) -> float:
        band = leg_m & (yy >= y_hip) & (yy <= y_hip + 0.15 * fh)
        _, lxs = np.where(band)
        if len(lxs) > 0:
            return float(np.median(lxs))
        _, lxs_all = np.where(leg_m)
        return float(np.median(lxs_all)) if len(lxs_all) > 0 else default_x

    leg_l_pivot = (_leg_hip_x(cleaned_masks["leg_l"], 0.5 * (x_torso_l + cx)), y_hip)
    leg_r_pivot = (_leg_hip_x(cleaned_masks["leg_r"], 0.5 * (x_torso_r + cx)), y_hip)

    def _distal_tip(part_m: np.ndarray, pivot_xy: Tuple[float, float], fallback_dx: float, fallback_dy: float) -> Tuple[float, float]:
        pys, pxs = np.where(part_m)
        if len(pxs) == 0:
            return (pivot_xy[0] + fallback_dx, pivot_xy[1] + fallback_dy)
        d2 = (pxs - pivot_xy[0]) ** 2 + (pys - pivot_xy[1]) ** 2
        idx = int(np.argmax(d2))
        return (float(pxs[idx]), float(pys[idx]))

    draw_order_map = {name: i for i, name in enumerate(HUMANOID_DRAW_ORDER)}
    specs = [
        PartSpec(
            name="torso",
            parent="root",
            pivot=torso_pivot,
            tip=(cx, y_neck),
            draw_order=draw_order_map["torso"],
            mask=cleaned_masks["torso"],
            apply_joint_cap=False,  # Torso is the central hub
        ),
        PartSpec(
            name="head",
            parent="torso",
            pivot=head_pivot,
            tip=_distal_tip(cleaned_masks["head"], head_pivot, 0.0, -0.2 * fh),
            draw_order=draw_order_map["head"],
            mask=cleaned_masks["head"],
            apply_joint_cap=True,
        ),
        PartSpec(
            name="arm_l",
            parent="torso",
            pivot=arm_l_pivot,
            tip=_distal_tip(cleaned_masks["arm_l"], arm_l_pivot, -0.2 * fw, 0.25 * fh),
            draw_order=draw_order_map["arm_l"],
            mask=cleaned_masks["arm_l"],
            apply_joint_cap=True,
        ),
        PartSpec(
            name="arm_r",
            parent="torso",
            pivot=arm_r_pivot,
            tip=_distal_tip(cleaned_masks["arm_r"], arm_r_pivot, 0.2 * fw, 0.25 * fh),
            draw_order=draw_order_map["arm_r"],
            mask=cleaned_masks["arm_r"],
            apply_joint_cap=True,
        ),
        PartSpec(
            name="leg_l",
            parent="torso",
            pivot=leg_l_pivot,
            tip=_distal_tip(cleaned_masks["leg_l"], leg_l_pivot, 0.0, 0.4 * fh),
            draw_order=draw_order_map["leg_l"],
            mask=cleaned_masks["leg_l"],
            apply_joint_cap=True,
        ),
        PartSpec(
            name="leg_r",
            parent="torso",
            pivot=leg_r_pivot,
            tip=_distal_tip(cleaned_masks["leg_r"], leg_r_pivot, 0.0, 0.4 * fh),
            draw_order=draw_order_map["leg_r"],
            mask=cleaned_masks["leg_r"],
            apply_joint_cap=True,
        ),
    ]
    return root_pivot, specs


def load_parts_from_json(
    rgba: np.ndarray,
    parts_json_path: str,
    alpha_threshold: int = 16,
) -> Tuple[Tuple[float, float], List[PartSpec]]:
    """Load custom part definitions from a user-supplied JSON file.

    Supported per-part geometry fields (at least one required):
      - "mask": path to grayscale/RGBA mask PNG (resolved relative to JSON dir)
      - "polygon": list of [x, y] vertices
      - "bbox": [x0, y0, x1, y1]
    """
    h, w, _ = rgba.shape
    fg = rgba[:, :, 3] > alpha_threshold
    json_path = Path(parts_json_path)
    base_dir = json_path.parent
    data = json.loads(json_path.read_text(encoding="utf-8"))

    x0, y0, x1, y1 = _alpha_bbox(rgba[:, :, 3], threshold=alpha_threshold)
    root_raw = data.get("root_pivot", [0.5 * (x0 + x1), float(y1)])
    root_pivot = (float(root_raw[0]), float(root_raw[1]))

    specs: List[PartSpec] = []
    for idx, item in enumerate(data["parts"]):
        name = str(item["name"])
        parent = str(item.get("parent", "root"))
        pivot = (float(item["pivot"][0]), float(item["pivot"][1]))
        draw_order = int(item.get("draw_order", idx))
        joint_radius = float(item.get("joint_radius", 0.0))
        apply_joint_cap = bool(item.get("apply_joint_cap", parent != "root"))

        if "mask" in item and item["mask"]:
            mp = Path(item["mask"])
            if not mp.is_absolute():
                mp = base_dir / mp
            m_img = Image.open(mp).convert("L")
            if m_img.size != (w, h):
                m_img = m_img.resize((w, h), Image.NEAREST)
            part_mask = (np.asarray(m_img) > 127) & fg
        elif "polygon" in item and item["polygon"]:
            poly_img = Image.new("L", (w, h), 0)
            pts = [(float(p[0]), float(p[1])) for p in item["polygon"]]
            ImageDraw.Draw(poly_img).polygon(pts, fill=255)
            part_mask = (np.asarray(poly_img) > 127) & fg
        elif "bbox" in item and item["bbox"]:
            bx0, by0, bx1, by1 = [int(round(v)) for v in item["bbox"]]
            part_mask = np.zeros((h, w), dtype=bool)
            part_mask[max(0, by0):min(h, by1), max(0, bx0):min(w, bx1)] = True
            part_mask &= fg
        else:
            raise ValueError(f"Part '{name}' must specify 'mask', 'polygon', or 'bbox'.")

        if "tip" in item and item["tip"]:
            tip = (float(item["tip"][0]), float(item["tip"][1]))
        else:
            pys, pxs = np.where(part_mask)
            if len(pxs) > 0:
                d2 = (pxs - pivot[0]) ** 2 + (pys - pivot[1]) ** 2
                far = int(np.argmax(d2))
                tip = (float(pxs[far]), float(pys[far]))
            else:
                tip = (pivot[0], pivot[1] + 20.0)

        specs.append(
            PartSpec(
                name=name,
                parent=parent,
                pivot=pivot,
                tip=tip,
                draw_order=draw_order,
                mask=part_mask,
                joint_radius=joint_radius,
                apply_joint_cap=apply_joint_cap,
            )
        )

    # Topological sort: parents before children
    ordered: List[PartSpec] = []
    remaining = list(specs)
    resolved = {"root"}
    while remaining:
        progressed = False
        for s in list(remaining):
            if s.parent in resolved:
                ordered.append(s)
                resolved.add(s.name)
                remaining.remove(s)
                progressed = True
        if not progressed:
            raise ValueError(
                f"Cyclic or unknown parent bone reference in parts JSON: {[s.name for s in remaining]}"
            )
    return root_pivot, ordered


def estimate_joint_radius(part: PartSpec, default_min: float = 8.0) -> float:
    """Estimate circular joint-cap overlap radius from local limb thickness near pivot."""
    if part.joint_radius > 0.0:
        return part.joint_radius
    pys, pxs = np.where(part.mask)
    if len(pxs) == 0:
        return default_min

    px, py = part.pivot
    tx, ty = part.tip
    vx, vy = tx - px, ty - py
    length = math.hypot(vx, vy)
    if length < 1e-3:
        return default_min
    ux, uy = vx / length, vy / length
    # Perpendicular unit vector
    nx, ny = -uy, ux

    dx = pxs - px
    dy = pys - py
    along = dx * ux + dy * uy
    perp = np.abs(dx * nx + dy * ny)

    # Sample limb half-width in the proximal 15%-40% of the limb
    near = (along >= 0.05 * length) & (along <= 0.40 * length)
    if np.sum(near) >= 10:
        half_width = float(np.percentile(perp[near], 92))
    else:
        half_width = float(np.percentile(perp, 85))

    # For +-45 deg rotation, circular cap radius >= 0.95 * half_width covers the full shoulder/hip corner
    radius = max(default_min, min(0.45 * length, 1.05 * half_width))
    return float(round(radius, 2))


def extract_part_with_joint_cap(
    rgba: np.ndarray,
    part: PartSpec,
    parent_mask: Optional[np.ndarray],
    override_radius: Optional[float] = None,
    feather_px: float = 1.5,
    pad_px: int = 2,
) -> Tuple[np.ndarray, Tuple[int, int, int, int], float, int]:
    """Cut a part from RGBA sprite and extend a smooth circular joint-cap overlap at its pivot.

    Uses nearest-interior RGB dilation (Euclidean distance transform) so extended cap pixels
    inherit clean interior limb colors with zero dark halo or seam gaps up to +-45 deg rotation.

    Returns:
        cropped_rgba: (ch, cw, 4) uint8 array
        bbox: (x0, y0, x1, y1) in full-image coords
        used_radius: float joint-cap radius in px
        overlap_pixels_added: int count of newly added joint-cap pixels
    """
    h, w, _ = rgba.shape
    src_rgb = rgba[:, :, :3].astype(np.float32)
    src_a = rgba[:, :, 3].astype(np.float32) / 255.0

    orig_mask = part.mask
    orig_alpha = np.where(orig_mask, src_a, 0.0)

    used_radius = 0.0
    overlap_pixels_added = 0

    if part.apply_joint_cap and np.any(orig_mask):
        used_radius = (
            float(override_radius)
            if (override_radius is not None and override_radius > 0.0)
            else estimate_joint_radius(part)
        )
        px, py = part.pivot

        # Compute smooth radial circular joint cap centered at (px, py)
        yy, xx = np.mgrid[0:h, 0:w]
        dist = np.hypot(xx - px, yy - py)
        feather = max(0.5, float(feather_px))
        cap_alpha = np.clip((used_radius - dist) / feather + 0.5, 0.0, 1.0)

        # Constrain cap softly within the dilated union of part + parent silhouette
        # so the circular cap stays hidden inside the parent socket in rest pose
        if parent_mask is not None and np.any(parent_mask):
            union_mask = orig_mask | parent_mask
            dist_out = ndimage.distance_transform_edt(~union_mask)
            # Allow a tiny 1.5px tolerance while keeping cap inside character silhouette
            socket_env = np.clip((1.5 - dist_out) / feather + 0.5, 0.0, 1.0)
            cap_alpha = cap_alpha * socket_env

        # Combine original part alpha with circular joint-cap alpha
        new_alpha = np.maximum(orig_alpha, cap_alpha)
        added_mask = (new_alpha > 0.05) & (orig_alpha <= 0.05)
        overlap_pixels_added = int(np.sum(added_mask))

        # Nearest-interior RGB dilation from opaque interior pixels of THIS part
        interior = orig_mask & (src_a >= 0.5)
        if not np.any(interior):
            interior = orig_mask
        _, nearest_idx = ndimage.distance_transform_edt(~interior, return_indices=True)
        dilated_rgb = src_rgb[nearest_idx[0], nearest_idx[1]]

        # Slightly smooth only the newly extended cap RGB to avoid sharp Voronoi seams
        if overlap_pixels_added > 0:
            smooth_rgb = np.stack(
                [ndimage.gaussian_filter(dilated_rgb[:, :, c], sigma=1.2) for c in range(3)],
                axis=-1,
            )
            # Blend original part pixels vs smooth dilated pixels in the cap region
            orig_weight = np.clip(orig_alpha / np.maximum(new_alpha, 1e-5), 0.0, 1.0)[:, :, None]
            out_rgb = src_rgb * orig_weight + smooth_rgb * (1.0 - orig_weight)
        else:
            out_rgb = np.where(orig_mask[:, :, None], src_rgb, dilated_rgb)
    else:
        new_alpha = orig_alpha
        # Still dilate RGB into border pixels for clean straight-alpha anti-aliasing
        if np.any(orig_mask):
            interior = orig_mask & (src_a >= 0.5)
            if not np.any(interior):
                interior = orig_mask
            _, nearest_idx = ndimage.distance_transform_edt(~interior, return_indices=True)
            dilated_rgb = src_rgb[nearest_idx[0], nearest_idx[1]]
            out_rgb = np.where(orig_mask[:, :, None], src_rgb, dilated_rgb)
        else:
            out_rgb = np.zeros_like(src_rgb)

    # Zero out RGB where alpha is completely transparent for clean PNGs
    alpha_u8 = np.clip(np.round(new_alpha * 255.0), 0, 255).astype(np.uint8)
    rgb_u8 = np.clip(np.round(out_rgb), 0, 255).astype(np.uint8)
    rgb_u8[alpha_u8 == 0] = 0

    full_part = np.dstack([rgb_u8, alpha_u8])

    # Trim to tight bounding box + padding
    ys, xs = np.where(alpha_u8 > 0)
    if len(xs) == 0:
        bx0, by0, bx1, by1 = 0, 0, 1, 1
    else:
        bx0 = max(0, int(xs.min()) - pad_px)
        by0 = max(0, int(ys.min()) - pad_px)
        bx1 = min(w, int(xs.max()) + 1 + pad_px)
        by1 = min(h, int(ys.max()) + 1 + pad_px)

    cropped = full_part[by0:by1, bx0:bx1].copy()
    return cropped, (bx0, by0, bx1, by1), used_radius, overlap_pixels_added


def build_spine_json(
    root_pivot: Tuple[float, float],
    parts: List[ExportedPart],
    images_dir: str = "./parts/",
    spine_version: str = "4.1.00",
) -> Dict[str, Any]:
    """Build Spine-compatible skeleton JSON (skeleton, bones, slots, skins).

    Coordinate convention: Spine uses +X right, +Y UP, origin at root bone.
    """
    rx, ry = root_pivot

    # Compute overall AABB in Spine (+Y up) coordinates
    min_x = min(p.bbox[0] - rx for p in parts)
    max_x = max(p.bbox[2] - rx for p in parts)
    min_y = min(-(p.bbox[3] - ry) for p in parts)
    max_y = max(-(p.bbox[1] - ry) for p in parts)

    # World Spine coordinates for each bone
    bone_world: Dict[str, Tuple[float, float]] = {"root": (0.0, 0.0)}
    for p in parts:
        bone_world[p.name] = (p.pivot[0] - rx, -(p.pivot[1] - ry))

    # Bones array (parents strictly before children)
    bones: List[Dict[str, Any]] = [{"name": "root"}]
    for p in parts:
        wx, wy = bone_world[p.name]
        pwx, pwy = bone_world[p.parent]
        rel_x = round(wx - pwx, 2)
        rel_y = round(wy - pwy, 2)
        length = round(math.hypot(p.tip[0] - p.pivot[0], p.tip[1] - p.pivot[1]), 2)
        bone_entry: Dict[str, Any] = {
            "name": p.name,
            "parent": p.parent,
            "length": length,
            "x": rel_x,
            "y": rel_y,
        }
        bones.append(bone_entry)

    # Slots array ordered back-to-front by draw_order
    sorted_for_draw = sorted(parts, key=lambda p: p.draw_order)
    slots: List[Dict[str, Any]] = [
        {"name": p.name, "bone": p.name, "attachment": p.name}
        for p in sorted_for_draw
    ]

    # Default skin attachments (region attachments)
    attachments: Dict[str, Dict[str, Any]] = {}
    for p in sorted_for_draw:
        att_x = round(p.center[0] - p.pivot[0], 2)
        att_y = round(-(p.center[1] - p.pivot[1]), 2)
        attachments[p.name] = {
            p.name: {
                "x": att_x,
                "y": att_y,
                "width": p.width,
                "height": p.height,
            }
        }

    payload_for_hash = json.dumps({"bones": bones, "slots": slots, "attachments": attachments}, sort_keys=True)
    skel_hash = hashlib.sha1(payload_for_hash.encode("utf-8")).hexdigest()[:16]

    return {
        "skeleton": {
            "hash": skel_hash,
            "spine": spine_version,
            "x": round(min_x, 2),
            "y": round(min_y, 2),
            "width": round(max_x - min_x, 2),
            "height": round(max_y - min_y, 2),
            "fps": 30,
            "images": images_dir,
        },
        "bones": bones,
        "slots": slots,
        "skins": [
            {
                "name": "default",
                "attachments": attachments,
            }
        ],
        "animations": {},
    }


def build_godot_tscn(
    root_pivot: Tuple[float, float],
    parts: List[ExportedPart],
    res_prefix: str = "res://character_rig",
    pixel_art: bool = False,
) -> str:
    """Generate a Godot 4 (format=3) .tscn scene with Skeleton2D, hierarchical Bone2D
    nodes (with rest Transform2D), and Sprite2D attachments with z_index draw ordering.
    """
    rx, ry = root_pivot
    res_prefix = res_prefix.rstrip("/")
    load_steps = len(parts) + 1

    lines: List[str] = [
        f"[gd_scene load_steps={load_steps} format=3]",
        "",
    ]

    # External Texture2D resources
    ext_ids: Dict[str, str] = {}
    for idx, p in enumerate(parts, start=1):
        eid = f"{idx}_{p.name}"
        ext_ids[p.name] = eid
        res_path = f"{res_prefix}/{p.rel_png_path}"
        lines.append(f'[ext_resource type="Texture2D" path="{res_path}" id="{eid}"]')

    lines.append("")
    lines.append('[node name="CharacterRig" type="Node2D"]')
    lines.append("")
    lines.append('[node name="Skeleton2D" type="Skeleton2D" parent="."]')
    lines.append("")

    # Track Godot node paths & world coords for parent-relative Bone2D placement
    node_paths: Dict[str, str] = {"root": "Skeleton2D"}
    bone_world: Dict[str, Tuple[float, float]] = {"root": (0.0, 0.0)}

    for p in parts:
        wx = p.pivot[0] - rx
        wy = p.pivot[1] - ry
        bone_world[p.name] = (wx, wy)

        pwx, pwy = bone_world[p.parent]
        dx = round(wx - pwx, 3)
        dy = round(wy - pwy, 3)

        bone_node_name = to_pascal_case(p.name)
        parent_path = node_paths[p.parent]
        bone_path = f"{parent_path}/{bone_node_name}"
        node_paths[p.name] = bone_path

        length = round(math.hypot(p.tip[0] - p.pivot[0], p.tip[1] - p.pivot[1]), 3)
        bone_angle = round(math.atan2(p.tip[1] - p.pivot[1], p.tip[0] - p.pivot[0]), 5)

        lines.append(f'[node name="{bone_node_name}" type="Bone2D" parent="{parent_path}"]')
        lines.append(f"position = Vector2({dx}, {dy})")
        lines.append(f"rest = Transform2D(1, 0, 0, 1, {dx}, {dy})")
        lines.append("auto_calculate_length_and_angle = false")
        lines.append(f"length = {length}")
        lines.append(f"bone_angle = {bone_angle}")
        lines.append("")

        # Sprite2D child attached to this Bone2D with offset = (center - pivot)
        off_x = round(p.center[0] - p.pivot[0], 3)
        off_y = round(p.center[1] - p.pivot[1], 3)
        sprite_name = f"{bone_node_name}Sprite"
        lines.append(f'[node name="{sprite_name}" type="Sprite2D" parent="{bone_path}"]')
        lines.append(f"z_index = {p.draw_order}")
        if pixel_art:
            lines.append("texture_filter = 1")
        lines.append(f'texture = ExtResource("{ext_ids[p.name]}")')
        lines.append(f"offset = Vector2({off_x}, {off_y})")
        lines.append("")

    return "\n".join(lines)


def run_cut(
    input_path: str,
    output_dir: str,
    preset: Optional[str] = None,
    parts_json: Optional[str] = None,
    joint_radius: Optional[float] = None,
    feather_px: float = 1.5,
    pad_px: int = 2,
    res_prefix: str = "res://character_rig",
    images_dir: str = "./parts/",
    spine_version: str = "4.1.00",
    pixel_art: bool = False,
) -> Dict[str, Any]:
    """Execute the full skeletal part-cutting, joint-cap padding, and engine export pipeline."""
    if not preset and not parts_json:
        preset = "humanoid"

    img = Image.open(input_path).convert("RGBA")
    rgba = np.asarray(img, dtype=np.uint8)

    if parts_json:
        root_pivot, specs = load_parts_from_json(rgba, parts_json)
    elif preset == "humanoid":
        root_pivot, specs = partition_humanoid_silhouette(rgba)
    else:
        raise ValueError(f"Unsupported preset: {preset}. Use 'humanoid' or pass --parts-json.")

    out_root = Path(output_dir)
    parts_dir = out_root / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    mask_lookup: Dict[str, np.ndarray] = {s.name: s.mask for s in specs}
    exported: List[ExportedPart] = []

    for spec in specs:
        parent_mask = mask_lookup.get(spec.parent)
        cropped, bbox, used_r, added_px = extract_part_with_joint_cap(
            rgba=rgba,
            part=spec,
            parent_mask=parent_mask,
            override_radius=joint_radius,
            feather_px=feather_px,
            pad_px=pad_px,
        )
        png_filename = f"{spec.name}.png"
        png_path = parts_dir / png_filename
        Image.fromarray(cropped, mode="RGBA").save(png_path)

        bx0, by0, bx1, by1 = bbox
        cw = bx1 - bx0
        ch = by1 - by0
        center = (bx0 + 0.5 * cw, by0 + 0.5 * ch)
        opaque_px = int(np.sum(cropped[:, :, 3] > 16))

        exported.append(
            ExportedPart(
                name=spec.name,
                parent=spec.parent,
                pivot=spec.pivot,
                tip=spec.tip,
                draw_order=spec.draw_order,
                bbox=bbox,
                width=cw,
                height=ch,
                center=center,
                joint_radius=used_r,
                overlap_pixels_added=added_px,
                opaque_pixels=opaque_px,
                png_path=str(png_path),
                rel_png_path=f"parts/{png_filename}",
            )
        )

    # Export Spine JSON
    spine_data = build_spine_json(
        root_pivot=root_pivot,
        parts=exported,
        images_dir=images_dir,
        spine_version=spine_version,
    )
    spine_path = out_root / "skeleton.json"
    spine_path.write_text(json.dumps(spine_data, indent=2), encoding="utf-8")

    # Export Godot 4 Skeleton2D .tscn
    tscn_text = build_godot_tscn(
        root_pivot=root_pivot,
        parts=exported,
        res_prefix=res_prefix,
        pixel_art=pixel_art,
    )
    tscn_path = out_root / "character_rig.tscn"
    tscn_path.write_text(tscn_text, encoding="utf-8")

    manifest = {
        "source_image": str(Path(input_path).resolve()),
        "image_size": [int(rgba.shape[1]), int(rgba.shape[0])],
        "root_pivot": [round(root_pivot[0], 2), round(root_pivot[1], 2)],
        "spine_json": str(spine_path),
        "godot_tscn": str(tscn_path),
        "parts": [
            {
                "name": p.name,
                "parent": p.parent,
                "pivot": [round(p.pivot[0], 2), round(p.pivot[1], 2)],
                "tip": [round(p.tip[0], 2), round(p.tip[1], 2)],
                "draw_order": p.draw_order,
                "bbox": list(p.bbox),
                "size": [p.width, p.height],
                "joint_radius": round(p.joint_radius, 2),
                "overlap_pixels_added": p.overlap_pixels_added,
                "opaque_pixels": p.opaque_pixels,
                "png": p.rel_png_path,
            }
            for p in exported
        ],
    }
    manifest_path = out_root / "rig_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _synthesize_test_humanoid(width: int = 256, height: int = 320) -> Image.Image:
    """Synthesize a clean RGBA humanoid character sprite in a neutral A-pose."""
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    cx = width // 2

    # Back/left and front/right legs
    draw.rounded_rectangle([cx - 34, 182, cx - 6, 296], radius=12, fill=(52, 73, 118, 255))
    draw.rounded_rectangle([cx + 6, 182, cx + 34, 296], radius=12, fill=(58, 80, 128, 255))

    # Left and right arms in slight A-pose
    draw.polygon(
        [(cx - 38, 92), (cx - 62, 102), (cx - 86, 184), (cx - 64, 190), (cx - 42, 122)],
        fill=(196, 84, 72, 255),
    )
    draw.polygon(
        [(cx + 38, 92), (cx + 62, 102), (cx + 86, 184), (cx + 64, 190), (cx + 42, 122)],
        fill=(212, 92, 78, 255),
    )
    # Hands
    draw.ellipse([cx - 88, 178, cx - 64, 202], fill=(238, 196, 164, 255))
    draw.ellipse([cx + 64, 178, cx + 88, 202], fill=(238, 196, 164, 255))

    # Torso
    draw.rounded_rectangle([cx - 40, 86, cx + 40, 192], radius=16, fill=(74, 144, 186, 255))
    # Belt detail
    draw.rectangle([cx - 40, 168, cx + 40, 182], fill=(92, 62, 42, 255))

    # Neck
    draw.rectangle([cx - 10, 72, cx + 10, 92], fill=(232, 188, 156, 255))

    # Head
    draw.ellipse([cx - 28, 22, cx + 28, 78], fill=(242, 200, 168, 255))
    # Eyes
    draw.ellipse([cx - 13, 44, cx - 7, 52], fill=(32, 36, 48, 255))
    draw.ellipse([cx + 7, 44, cx + 13, 52], fill=(32, 36, 48, 255))

    return img


def _verify_rotation_gap_free(
    torso_png: str,
    torso_bbox: Tuple[int, int, int, int],
    limb_png: str,
    limb_bbox: Tuple[int, int, int, int],
    pivot: Tuple[float, float],
    canvas_size: Tuple[int, int],
    angles_deg: Tuple[float, ...] = (-45.0, 45.0),
) -> Dict[str, Any]:
    """Rotate a child limb around its joint pivot over the torso and check pivot neighborhood coverage."""
    w, h = canvas_size
    torso_full = np.zeros((h, w), dtype=np.float32)
    t_arr = np.asarray(Image.open(torso_png).convert("RGBA"), dtype=np.float32)[:, :, 3] / 255.0
    tx0, ty0, tx1, ty1 = torso_bbox
    torso_full[ty0:ty1, tx0:tx1] = t_arr

    limb_full = np.zeros((h, w), dtype=np.float32)
    l_arr = np.asarray(Image.open(limb_png).convert("RGBA"), dtype=np.float32)[:, :, 3] / 255.0
    lx0, ly0, lx1, ly1 = limb_bbox
    limb_full[ly0:ly1, lx0:lx1] = l_arr

    px, py = pivot
    yy, xx = np.mgrid[0:h, 0:w]
    pivot_disk = np.hypot(xx - px, yy - py) <= 5.0

    min_coverage = 1.0
    for ang in angles_deg:
        rad = math.radians(ang)
        cos_a, sin_a = math.cos(rad), math.sin(rad)
        # Inverse-map rotated limb alpha around (px, py)
        dx = xx - px
        dy = yy - py
        src_x = px + cos_a * dx + sin_a * dy
        src_y = py - sin_a * dx + cos_a * dy
        rot_limb = ndimage.map_coordinates(limb_full, [src_y, src_x], order=1, mode="constant", cval=0.0)
        combined = np.maximum(torso_full, rot_limb)
        cov = float(np.mean(combined[pivot_disk] > 0.5))
        min_coverage = min(min_coverage, cov)

    return {"min_pivot_coverage_at_45deg": round(min_coverage, 4)}


def run_self_test() -> int:
    """Synthesize a humanoid sprite, run cut --preset humanoid, and verify all outputs."""
    with tempfile.TemporaryDirectory(prefix="rig_part_cutter_test_") as tmpdir:
        tmp = Path(tmpdir)
        sprite_path = tmp / "test_humanoid.png"
        out_dir = tmp / "rig_out"

        synth = _synthesize_test_humanoid(256, 320)
        synth.save(sprite_path)

        manifest = run_cut(
            input_path=str(sprite_path),
            output_dir=str(out_dir),
            preset="humanoid",
        )

        expected_parts = ["torso", "head", "arm_l", "arm_r", "leg_l", "leg_r"]
        part_map = {p["name"]: p for p in manifest["parts"]}

        # 1. Verify all 6 part PNGs exist with clean alpha
        for name in expected_parts:
            assert name in part_map, f"Missing part '{name}' in manifest"
            png_file = out_dir / part_map[name]["png"]
            assert png_file.exists(), f"Missing part PNG: {png_file}"
            arr = np.asarray(Image.open(png_file))
            assert arr.ndim == 3 and arr.shape[2] == 4, f"Part '{name}' is not RGBA"
            assert int(np.sum(arr[:, :, 3] > 200)) > 50, f"Part '{name}' has too few opaque pixels"
            # Verify clean alpha (zero RGB on fully transparent pixels)
            zero_alpha = arr[:, :, 3] == 0
            if np.any(zero_alpha):
                assert int(np.max(arr[zero_alpha, :3])) == 0, f"Part '{name}' has dirty RGB in transparent pixels"

        # 2. Verify joint-cap overlap pixels are non-zero for all 5 child limbs + +-45 deg coverage
        child_limbs = ["head", "arm_l", "arm_r", "leg_l", "leg_r"]
        overlap_metrics: Dict[str, int] = {}
        rotation_metrics: Dict[str, float] = {}
        torso_info = part_map["torso"]
        for name in child_limbs:
            added = int(part_map[name]["overlap_pixels_added"])
            overlap_metrics[name] = added
            assert added > 0, f"Joint-cap overlap pixels should be > 0 for '{name}', got {added}"
            rot = _verify_rotation_gap_free(
                torso_png=str(out_dir / torso_info["png"]),
                torso_bbox=tuple(torso_info["bbox"]),
                limb_png=str(out_dir / part_map[name]["png"]),
                limb_bbox=tuple(part_map[name]["bbox"]),
                pivot=tuple(part_map[name]["pivot"]),
                canvas_size=(256, 320),
            )
            rotation_metrics[name] = rot["min_pivot_coverage_at_45deg"]
            assert rot["min_pivot_coverage_at_45deg"] >= 0.95, (
                f"Seam gap detected at +-45 deg rotation for '{name}': coverage={rot['min_pivot_coverage_at_45deg']}"
            )

        # 3. Verify Spine JSON hierarchy and attachments
        spine_path = Path(manifest["spine_json"])
        assert spine_path.exists(), "Missing skeleton.json"
        spine = json.loads(spine_path.read_text(encoding="utf-8"))
        for key in ("skeleton", "bones", "slots", "skins"):
            assert key in spine, f"Spine JSON missing top-level key '{key}'"

        bone_parents = {b["name"]: b.get("parent") for b in spine["bones"]}
        assert bone_parents.get("root") is None
        assert bone_parents.get("torso") == "root"
        for name in child_limbs:
            assert bone_parents.get(name) == "torso", f"Expected '{name}' parent='torso', got {bone_parents.get(name)}"

        slot_names = [s["name"] for s in spine["slots"]]
        assert set(slot_names) == set(expected_parts), f"Spine slots mismatch: {slot_names}"
        default_skin = next((sk for sk in spine["skins"] if sk["name"] == "default"), None)
        assert default_skin is not None, "Spine JSON missing 'default' skin"
        for name in expected_parts:
            assert name in default_skin["attachments"], f"Missing attachment slot '{name}' in default skin"
            att = default_skin["attachments"][name][name]
            assert att["width"] == part_map[name]["size"][0]
            assert att["height"] == part_map[name]["size"][1]

        # 4. Verify Godot 4 .tscn
        tscn_path = Path(manifest["godot_tscn"])
        assert tscn_path.exists(), "Missing character_rig.tscn"
        tscn_text = tscn_path.read_text(encoding="utf-8")
        assert 'format=3]' in tscn_text, "Godot .tscn must be format=3"
        assert 'type="Skeleton2D"' in tscn_text, "Godot .tscn missing Skeleton2D"
        for name in expected_parts:
            node_name = to_pascal_case(name)
            assert f'[node name="{node_name}" type="Bone2D"' in tscn_text, f"Missing Bone2D '{node_name}'"
            assert f'[node name="{node_name}Sprite" type="Sprite2D"' in tscn_text, f"Missing Sprite2D '{node_name}Sprite'"
        assert "rest = Transform2D(" in tscn_text, "Godot Bone2D missing rest Transform2D"

        metrics = {
            "status": "PASS",
            "parts_exported": len(expected_parts),
            "part_sizes": {name: part_map[name]["size"] for name in expected_parts},
            "joint_radii_px": {name: part_map[name]["joint_radius"] for name in child_limbs},
            "joint_cap_overlap_pixels": overlap_metrics,
            "min_pivot_coverage_at_pm45deg": rotation_metrics,
            "spine_bone_count": len(spine["bones"]),
            "spine_slot_count": len(spine["slots"]),
            "godot_bone2d_count": tscn_text.count('type="Bone2D"'),
            "godot_sprite2d_count": tscn_text.count('type="Sprite2D"'),
        }
        print("SELF-TEST PASSED")
        print(json.dumps(metrics, indent=2))
        return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="2D Character Skeletal Part Cutter, Joint Overlap Padding & Spine/Godot Skeleton2D Exporter"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_cut = sub.add_parser("cut", help="Cut an RGBA character sprite into rigged skeletal parts")
    p_cut.add_argument("input_image", help="Path to transparent RGBA character PNG")
    p_cut.add_argument("--output-dir", "-o", required=True, help="Output directory for parts, Spine JSON, and Godot .tscn")
    p_cut.add_argument("--preset", choices=["humanoid"], default=None, help="Automatic anatomical partitioning preset")
    p_cut.add_argument("--parts-json", default=None, help="Path to custom JSON defining part masks/polygons/bboxes & pivots")
    p_cut.add_argument("--joint-radius", type=float, default=None, help="Override circular joint-cap overlap radius (px)")
    p_cut.add_argument("--feather-px", type=float, default=1.5, help="Smooth anti-aliased edge feather for joint cap (px)")
    p_cut.add_argument("--pad-px", type=int, default=2, help="Transparent padding around each trimmed part PNG (px)")
    p_cut.add_argument("--res-prefix", default="res://character_rig", help="Godot res:// prefix for Texture2D paths")
    p_cut.add_argument("--images-dir", default="./parts/", help="Spine skeleton.images relative path")
    p_cut.add_argument("--spine-version", default="4.1.00", help="Spine version string written to skeleton.json")
    p_cut.add_argument("--pixel-art", action="store_true", help="Set texture_filter = 1 (Nearest) on Godot Sprite2D nodes")

    sub.add_parser("self-test", help="Run built-in end-to-end verification test")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "cut":
        manifest = run_cut(
            input_path=args.input_image,
            output_dir=args.output_dir,
            preset=args.preset,
            parts_json=args.parts_json,
            joint_radius=args.joint_radius,
            feather_px=args.feather_px,
            pad_px=args.pad_px,
            res_prefix=args.res_prefix,
            images_dir=args.images_dir,
            spine_version=args.spine_version,
            pixel_art=args.pixel_art,
        )
        print(json.dumps(manifest, indent=2))
        return 0
    if args.command == "self-test":
        return run_self_test()
    return 1


if __name__ == "__main__":
    sys.exit(main())
