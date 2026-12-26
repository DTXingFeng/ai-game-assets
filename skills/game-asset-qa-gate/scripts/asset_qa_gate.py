#!/usr/bin/env python3
"""
Cross-Domain Automated Game Asset QA Gate & Self-Healing Validator.

Validates 2D sprites, pixel art, seamless tiles, normal maps, 3D GLB/OBJ meshes,
and WAV game audio against quantitative engine-ready thresholds grounded in
Godot 4, Unity, Unreal Engine, and Khronos glTF 2.0 guidelines.

Emits structured JSON PASS/WARN/FAIL reports with exact `recommended_skill`
and `repair_command` hints for autonomous agent retry loops.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from scipy import ndimage
import trimesh


# ---------------------------------------------------------------------------
# Ecosystem Skill Routing & Repair Command Templates
# ---------------------------------------------------------------------------

ECOSYSTEM_SKILLS = {
    "alpha-fringe": "python3 skills/game-asset-qa-gate/scripts/asset_qa_gate.py repair-alpha {path} --output {out}",
    "ai-pixel-art-fixer": "python3 skills/ai-pixel-art-fixer/scripts/pixel_fixer.py fix --input \"{path}\" --output \"{out}\"",
    "seamless-terrain-tileset": "python3 skills/seamless-terrain-tileset/scripts/terrain_tools.py quilt \"{path}\" \"{out}\"",
    "sprite-normal-map-gen": "python3 skills/sprite-normal-map-gen/scripts/sprite_normals.py generate --input \"{path}\" --output \"{out}\"",
    "ai-spritesheet-stabilizer": "python3 skills/ai-spritesheet-stabilizer/scripts/spritesheet_stabilizer.py stabilize --input \"{path}\" --output \"{out}\"",
    "pbr-material-extractor": "python3 skills/pbr-material-extractor/scripts/pbr_extractor.py extract \"{path}\" -o \"{out_dir}\"",
    "ai-3d-mesh-pipeline": "python3 skills/ai-3d-mesh-pipeline/scripts/mesh_pipeline.py clean \"{path}\" \"{out}\" --target-height 1.8",
    "ai-3d-mesh-pipeline-lod": "python3 skills/ai-3d-mesh-pipeline/scripts/mesh_pipeline.py lod \"{path}\" \"{out_dir}\"",
    "game-ui-icon-pipeline": "python3 skills/game-ui-icon-pipeline/scripts/ui_icon_pipeline.py normalize-icons \"{path}\" -o \"{out_dir}\"",
    "game-vfx-flipbook-pipeline": "python3 skills/game-vfx-flipbook-pipeline/scripts/vfx_pipeline.py extract-alpha \"{path}\" \"{out}\"",
    "game-audio-sfx-pipeline": "python3 skills/game-audio-sfx-pipeline/scripts/game_audio_tools.py clean \"{path}\" \"{out}\" --mono",
    "game-audio-sfx-pipeline-loop": "python3 skills/game-audio-sfx-pipeline/scripts/game_audio_tools.py loop \"{path}\" \"{out}\" --crossfade-ms 500",
}


def _repair_cmd(skill_key: str, path: str) -> str:
    p = Path(path)
    out = str(p.with_name(f"{p.stem}_fixed{p.suffix}"))
    out_dir = str(p.parent / f"{p.stem}_fixed")
    if skill_key == "alpha-fringe":
        return ECOSYSTEM_SKILLS[skill_key].format(
            path=shlex.quote(str(p)), out=shlex.quote(str(p.with_name(f"{p.stem}_fixed.png")))
        )
    tmpl = ECOSYSTEM_SKILLS.get(skill_key, "")
    return tmpl.format(path=str(p), out=out, out_dir=out_dir)


def _is_pot(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _finalize_report(
    asset_path: str,
    domain: str,
    metrics: Dict[str, Any],
    violations: List[Dict[str, Any]],
) -> Dict[str, Any]:
    has_fail = any(v["severity"] == "FAIL" for v in violations)
    has_warn = any(v["severity"] == "WARN" for v in violations)
    if has_fail:
        status = "FAIL"
    elif has_warn:
        status = "WARN"
    else:
        status = "PASS"

    primary = None
    for sev in (status,):
        for v in violations:
            if v["severity"] == sev and v.get("recommended_skill"):
                primary = v
                break
        if primary:
            break

    return {
        "asset_path": str(asset_path),
        "domain": domain,
        "status": status,
        "metrics": metrics,
        "violations": violations,
        "recommended_skill": primary["recommended_skill"] if primary else None,
        "repair_command": primary["repair_command"] if primary else None,
    }


def _default_2d_skill_for_hint(asset_hint: Optional[str]) -> str:
    mapping = {
        "pixel_art": "ai-pixel-art-fixer",
        "terrain": "seamless-terrain-tileset",
        "normal": "sprite-normal-map-gen",
        "spritesheet": "ai-spritesheet-stabilizer",
        "pbr": "pbr-material-extractor",
        "ui": "game-ui-icon-pipeline",
        "vfx": "game-vfx-flipbook-pipeline",
        "sprite": "ai-spritesheet-stabilizer",
    }
    return mapping.get((asset_hint or "").lower(), "ai-spritesheet-stabilizer")


# ---------------------------------------------------------------------------
# 1. 2D Image / Sprite / Pixel Art / Seamless / Normal Map Validator
# ---------------------------------------------------------------------------

def repair_alpha_fringe(input_path: str, output_path: str) -> int:
    """Fill the two-pixel exterior ring from the nearest alpha > 12 pixel.

    Preserve dimensions, alpha, and every pixel of nonzero alpha. This is a
    reversible RGB-only repair, not a crop or another spritesheet stabilization.
    """
    if Path(output_path).suffix.lower() != ".png":
        raise ValueError("Alpha repair requires a lossless PNG output.")
    with Image.open(input_path) as img:
        rgba = np.array(img.convert("RGBA"), dtype=np.uint8)
    opaque = rgba[..., 3] > 12
    ring = ndimage.binary_dilation(opaque, iterations=2) & (rgba[..., 3] == 0)
    if np.any(ring):
        nearest = ndimage.distance_transform_edt(~opaque, return_distances=False, return_indices=True)
        rgba[ring, :3] = rgba[nearest[0][ring], nearest[1][ring], :3]
    Image.fromarray(rgba).save(output_path)
    return int(np.count_nonzero(ring))


def check_2d(
    input_path: str,
    pixel_art: bool = False,
    seamless: bool = False,
    normal_map: bool = False,
    pot_policy: str = "warn",
    asset_hint: Optional[str] = None,
    max_fringe_pct: float = 5.0,
    min_fft_snr: float = 5.0,
    max_wrap_ratio: float = 2.2,
    max_normal_len_err: float = 0.12,
    max_neg_z_pct: float = 1.0,
) -> Dict[str, Any]:
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {input_path}")

    img = Image.open(path)
    orig_mode = img.mode
    rgba = np.asarray(img.convert("RGBA"), dtype=np.uint8)
    h, w, _ = rgba.shape
    rgb = rgba[..., :3].astype(np.float32)
    alpha = rgba[..., 3]

    violations: List[Dict[str, Any]] = []
    metrics: Dict[str, Any] = {
        "width": int(w),
        "height": int(h),
        "mode": orig_mode,
        "is_pot": bool(_is_pot(w) and _is_pot(h)),
    }

    fallback_skill = _default_2d_skill_for_hint(asset_hint)

    # 1a. Power-of-Two (POT) check
    if pot_policy != "ignore" and not metrics["is_pot"]:
        sev = "FAIL" if pot_policy == "fail" else "WARN"
        skill = "pbr-material-extractor" if asset_hint == "pbr" else (
            "seamless-terrain-tileset" if seamless else fallback_skill
        )
        violations.append({
            "rule": "NON_POWER_OF_TWO",
            "severity": sev,
            "message": f"Texture dimensions {w}x{h} are not power-of-two (impacts VRAM compression & mipmaps).",
            "actual": f"{w}x{h}",
            "threshold": "2^n x 2^m",
            "recommended_skill": skill,
            "repair_command": _repair_cmd(skill, str(path)),
        })

    # 1b. Alpha fringe / dirty RGB on alpha == 0 (Godot Fix Alpha Border principle)
    has_transparency = bool(np.any(alpha == 0) and np.any(alpha > 12))
    metrics["has_transparency"] = has_transparency
    if has_transparency:
        opaque_mask = alpha > 12
        transparent_mask = alpha == 0
        # 2px exterior ring around opaque pixels where bilinear filtering samples alpha==0 RGB
        dilated = ndimage.binary_dilation(opaque_mask, iterations=2)
        ring_mask = dilated & transparent_mask

        if np.any(ring_mask):
            _, nearest_idx = ndimage.distance_transform_edt(~opaque_mask, return_indices=True)
            nearest_rgb = rgb[nearest_idx[0], nearest_idx[1]]
            ring_diff = np.linalg.norm(rgb[ring_mask] - nearest_rgb[ring_mask], axis=-1)
            dirty_ring_pct = float(np.mean(ring_diff > 35.0) * 100.0)
            mean_ring_diff = float(np.mean(ring_diff))
        else:
            dirty_ring_pct = 0.0
            mean_ring_diff = 0.0

        # Also inspect all alpha==0 pixels for non-black chroma residue (e.g. uncleaned green-screen RGB)
        zero_rgb = rgb[transparent_mask]
        nonzero_zero_alpha_pct = float(np.mean(np.max(zero_rgb, axis=-1) > 8.0) * 100.0)

        metrics["alpha_fringe_ring_pct"] = round(dirty_ring_pct, 3)
        metrics["alpha_fringe_mean_rgb_diff"] = round(mean_ring_diff, 3)
        metrics["alpha_zero_nonzero_rgb_pct"] = round(nonzero_zero_alpha_pct, 3)

        if dirty_ring_pct > max_fringe_pct:
            skill = "game-asset-qa-gate"
            violations.append({
                "rule": "ALPHA_FRINGE_DIRTY_RGB",
                "severity": "FAIL",
                "message": (
                    f"{dirty_ring_pct:.1f}% of exterior alpha==0 border pixels have dirty/unbled RGB "
                    f"(mean RGB delta {mean_ring_diff:.1f} vs nearest opaque edge), causing bilinear halo artifacts."
                ),
                "actual": round(dirty_ring_pct, 3),
                "threshold": f"<= {max_fringe_pct}%",
                "recommended_skill": skill,
                "repair_command": _repair_cmd("alpha-fringe", str(path)),
            })

    # 1c. Optional Pixel-Art FFT Grid SNR check
    if pixel_art:
        lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
        opaque_for_colors = rgba[alpha > 12, :3] if np.any(alpha > 12) else rgba.reshape(-1, 4)[:, :3]
        unique_colors = int(len(np.unique(opaque_for_colors.reshape(-1, 3), axis=0)))
        semi_alpha_pct = float(np.mean((alpha > 0) & (alpha < 255)) * 100.0)

        # Native 1x1 pixel art check (small canvas, crisp palette, binary alpha)
        is_native_1x1 = (max(w, h) <= 128) and (unique_colors <= 64) and (semi_alpha_pct <= 2.0)

        gx = np.abs(np.diff(lum, axis=1)).mean(axis=0)
        gy = np.abs(np.diff(lum, axis=0)).mean(axis=1)

        def _fft_snr(profile: np.ndarray) -> float:
            n = len(profile)
            if n < 16:
                return 0.0
            centered = profile - np.mean(profile)
            spec = np.abs(np.fft.rfft(centered))
            # Restrict to plausible pixel-cell frequencies (cell size 2..32 px)
            lo = max(4, n // 32)
            valid = spec[lo:]
            if len(valid) < 5:
                return 0.0
            # Local neighborhood median prevents smooth low-pass blur from faking high SNR
            local_med = ndimage.median_filter(valid, size=min(9, len(valid)))
            ratios = valid / np.maximum(local_med, 1e-6)
            return float(np.max(ratios))

        snr_x = _fft_snr(gx)
        snr_y = _fft_snr(gy)
        min_snr = min(snr_x, snr_y)

        metrics["pixel_art_unique_colors"] = unique_colors
        metrics["pixel_art_semi_alpha_pct"] = round(semi_alpha_pct, 3)
        metrics["pixel_art_fft_snr_x"] = round(snr_x, 3)
        metrics["pixel_art_fft_snr_y"] = round(snr_y, 3)
        metrics["pixel_art_native_1x1"] = is_native_1x1

        if not is_native_1x1 and (min_snr < min_fft_snr or semi_alpha_pct > 5.0 or unique_colors > 128):
            violations.append({
                "rule": "PIXEL_ART_GRID_SNR_LOW",
                "severity": "FAIL",
                "message": (
                    f"Blurry/off-grid mixels detected: FFT grid SNR=({snr_x:.2f}, {snr_y:.2f}), "
                    f"semi-transparent alpha={semi_alpha_pct:.1f}%, unique_colors={unique_colors}."
                ),
                "actual": round(min_snr, 3),
                "threshold": f">= {min_fft_snr} (or native 1x1 <=128px, <=64 colors)",
                "recommended_skill": "ai-pixel-art-fixer",
                "repair_command": _repair_cmd("ai-pixel-art-fixer", str(path)),
            })

    # 1d. Optional Seamless Periodic Wrap Seam Ratio check
    if seamless:
        seam_lr = float(np.mean(np.abs(rgb[:, 0, :] - rgb[:, -1, :])))
        interior_lr = float(np.mean(np.abs(rgb[:, 1:, :] - rgb[:, :-1, :])))
        seam_tb = float(np.mean(np.abs(rgb[0, :, :] - rgb[-1, :, :])))
        interior_tb = float(np.mean(np.abs(rgb[1:, :, :] - rgb[:-1, :, :])))

        ratio_x = seam_lr / max(interior_lr, 1.0)
        ratio_y = seam_tb / max(interior_tb, 1.0)
        worst_ratio = max(ratio_x, ratio_y)

        metrics["seamless_wrap_ratio_x"] = round(ratio_x, 3)
        metrics["seamless_wrap_ratio_y"] = round(ratio_y, 3)
        metrics["seamless_max_wrap_ratio"] = round(worst_ratio, 3)

        if worst_ratio > max_wrap_ratio:
            violations.append({
                "rule": "SEAMLESS_WRAP_DISCONTINUITY",
                "severity": "FAIL",
                "message": (
                    f"Visible tiling seam detected: periodic boundary-to-interior gradient ratio is "
                    f"{worst_ratio:.2f}x (X={ratio_x:.2f}x, Y={ratio_y:.2f}x)."
                ),
                "actual": round(worst_ratio, 3),
                "threshold": f"<= {max_wrap_ratio}",
                "recommended_skill": "seamless-terrain-tileset",
                "repair_command": _repair_cmd("seamless-terrain-tileset", str(path)),
            })

    # 1e. Optional Tangent-Space Normal Map Unit-Length & Z>0 check
    if normal_map:
        mask = (alpha > 12) if np.any(alpha > 12) else np.ones((h, w), dtype=bool)
        normals = (rgb[mask] / 255.0) * 2.0 - 1.0
        lengths = np.linalg.norm(normals, axis=-1)
        mean_len_err = float(np.mean(np.abs(lengths - 1.0)))
        pct_non_unit = float(np.mean(np.abs(lengths - 1.0) > 0.15) * 100.0)
        pct_neg_z = float(np.mean(normals[:, 2] <= 0.0) * 100.0)
        mean_z = float(np.mean(normals[:, 2]))

        metrics["normal_mean_length_error"] = round(mean_len_err, 4)
        metrics["normal_non_unit_pct"] = round(pct_non_unit, 3)
        metrics["normal_negative_z_pct"] = round(pct_neg_z, 3)
        metrics["normal_mean_z"] = round(mean_z, 4)

        norm_skill = "pbr-material-extractor" if asset_hint == "pbr" else "sprite-normal-map-gen"

        if pct_neg_z > max_neg_z_pct or mean_z < 0.2:
            violations.append({
                "rule": "NORMAL_MAP_NEGATIVE_Z",
                "severity": "FAIL",
                "message": (
                    f"Tangent-space normal map has {pct_neg_z:.1f}% pixels with Z<=0 "
                    f"(mean Z={mean_z:.3f}); normals must point outward (Z>0, B>127)."
                ),
                "actual": round(pct_neg_z, 3),
                "threshold": f"<= {max_neg_z_pct}% and mean_z >= 0.2",
                "recommended_skill": norm_skill,
                "repair_command": _repair_cmd(norm_skill, str(path)),
            })

        if mean_len_err > max_normal_len_err or pct_non_unit > 5.0:
            violations.append({
                "rule": "NORMAL_MAP_NON_UNIT_LENGTH",
                "severity": "FAIL",
                "message": (
                    f"Normal vectors are not unit-length: mean |len-1|={mean_len_err:.3f}, "
                    f"{pct_non_unit:.1f}% pixels deviate by >0.15."
                ),
                "actual": round(mean_len_err, 4),
                "threshold": f"<= {max_normal_len_err}",
                "recommended_skill": norm_skill,
                "repair_command": _repair_cmd(norm_skill, str(path)),
            })

    return _finalize_report(str(path), "2d", metrics, violations)


# ---------------------------------------------------------------------------
# 2. 3D Mesh (GLB / GLTF / OBJ / PLY / STL) Validator
# ---------------------------------------------------------------------------

def check_3d(
    input_path: str,
    max_triangles: int = 50000,
    min_scale_m: float = 0.05,
    max_scale_m: float = 20.0,
    max_pivot_offset_m: float = 0.05,
    max_islands: Optional[int] = None,
    require_watertight: bool = False,
    island_policy: str = "auto",
) -> Dict[str, Any]:
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"3D mesh not found: {input_path}")

    if island_policy not in ("auto", "single", "multipart"):
        raise ValueError("island_policy must be auto, single or multipart")
    if max_islands is not None and max_islands < 1:
        raise ValueError("max_islands must be at least 1")
    loaded = trimesh.load(str(path), force="mesh")
    if isinstance(loaded, trimesh.Scene):
        geoms = list(loaded.geometry.values())
        if not geoms:
            raise ValueError(f"Empty 3D scene: {input_path}")
        mesh = trimesh.util.concatenate(geoms)
    else:
        mesh = loaded

    tri_count = int(len(mesh.faces))
    vert_count = int(len(mesh.vertices))

    # Non-manifold (>2 incident faces) and boundary (==1 incident face) edges
    if len(mesh.edges_sorted) > 0:
        _, edge_counts = np.unique(mesh.edges_sorted, axis=0, return_counts=True)
        non_manifold_edges = int(np.sum(edge_counts > 2))
        boundary_edges = int(np.sum(edge_counts == 1))
    else:
        non_manifold_edges = 0
        boundary_edges = 0

    is_watertight = bool(mesh.is_watertight)
    suspect_islands = 0
    substantial_islands = 0
    if len(mesh.faces) > 0 and len(mesh.vertices) > 0:
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import connected_components as _cc
        _b = mesh.bounds
        _diag = float(np.linalg.norm(_b[1] - _b[0]))
        _eps = max(1e-6, _diag * 1e-5)
        _q = np.round(np.asarray(mesh.vertices, dtype=np.float64) / _eps).astype(np.int64)
        _, _inv = np.unique(_q, axis=0, return_inverse=True)
        _qf = _inv[mesh.faces]
        _nu = int(_inv.max()) + 1
        _r = np.concatenate([_qf[:, 0], _qf[:, 1], _qf[:, 2], _qf[:, 1], _qf[:, 2], _qf[:, 0]])
        _c = np.concatenate([_qf[:, 1], _qf[:, 2], _qf[:, 0], _qf[:, 0], _qf[:, 1], _qf[:, 2]])
        _adj = csr_matrix((np.ones(len(_r), dtype=np.int8), (_r, _c)), shape=(_nu, _nu))
        _, labels = _cc(_adj, directed=False)
        # Ignore unused vertices and group UV-split vertices by position.
        face_labels = labels[_qf[:, 0]]
        _, face_ids = np.unique(face_labels, return_inverse=True)
        island_count = int(face_ids.max()) + 1
        if island_count > 1:
            areas = np.bincount(face_ids, weights=mesh.area_faces)
            substantial = set(np.flatnonzero(areas >= float(areas.max()) * 0.02).tolist())
            substantial_islands = len(substantial)
            points = mesh.vertices[mesh.faces]
            mins = np.full((island_count, 3), np.inf)
            maxs = np.full((island_count, 3), -np.inf)
            np.minimum.at(mins, face_ids, points.min(axis=1))
            np.maximum.at(maxs, face_ids, points.max(axis=1))
            # A small piece contacting a major piece (or another attached
            # detail) is not evidence of debris. Inspect distant tiny pieces
            # conservatively; AABB contact alone does not certify geometry.
            attached = set(substantial)
            queue = list(substantial)
            limit = max(1e-6, _diag * 0.01)
            while queue:
                i = queue.pop()
                gaps = np.linalg.norm(np.maximum(0, np.maximum(
                    mins - maxs[i], mins[i] - maxs)), axis=1)
                for j in np.flatnonzero(gaps <= limit):
                    if int(j) not in attached:
                        attached.add(int(j))
                        queue.append(int(j))
            suspect_islands = island_count - len(attached)
        else:
            substantial_islands = island_count
    else:
        island_count = 0

    bounds = mesh.bounds
    bmin, bmax = bounds[0], bounds[1]
    extents = bmax - bmin
    max_extent_m = float(np.max(extents))
    min_extent_m = float(np.min(extents))

    # Bottom-center pivot grounding check assuming +Y up (glTF 2.0 / Godot / Unity)
    center_x = float(0.5 * (bmin[0] + bmax[0]))
    bottom_y = float(bmin[1])
    center_z = float(0.5 * (bmin[2] + bmax[2]))
    pivot_offset_m = float(math.sqrt(center_x**2 + bottom_y**2 + center_z**2))

    metrics: Dict[str, Any] = {
        "triangles": tri_count,
        "vertices": vert_count,
        "non_manifold_edges": non_manifold_edges,
        "boundary_edges": boundary_edges,
        "is_watertight": is_watertight,
        "island_count": island_count,
        "island_policy": island_policy,
        "substantial_islands": substantial_islands,
        "suspected_detached_debris": suspect_islands,
        "extents_m": [round(float(x), 4) for x in extents],
        "max_extent_m": round(max_extent_m, 4),
        "pivot_bottom_center_xyz": [round(center_x, 4), round(bottom_y, 4), round(center_z, 4)],
        "pivot_offset_m": round(pivot_offset_m, 4),
    }

    violations: List[Dict[str, Any]] = []

    if tri_count > max_triangles:
        violations.append({
            "rule": "MESH_TRIANGLE_BUDGET_EXCEEDED",
            "severity": "FAIL",
            "message": f"Mesh has {tri_count} triangles, exceeding budget of {max_triangles}.",
            "actual": tri_count,
            "threshold": f"<= {max_triangles}",
            "recommended_skill": "ai-3d-mesh-pipeline",
            "repair_command": _repair_cmd("ai-3d-mesh-pipeline-lod", str(path)),
        })

    if non_manifold_edges > 0:
        violations.append({
            "rule": "MESH_NON_MANIFOLD_EDGES",
            "severity": "FAIL",
            "message": f"Mesh contains {non_manifold_edges} non-manifold edges (>2 incident faces).",
            "actual": non_manifold_edges,
            "threshold": "== 0",
            "recommended_skill": "ai-3d-mesh-pipeline",
            "repair_command": _repair_cmd("ai-3d-mesh-pipeline", str(path)),
        })

    if not is_watertight:
        sev = "FAIL" if require_watertight else "WARN"
        violations.append({
            "rule": "MESH_NOT_WATERTIGHT",
            "severity": sev,
            "message": f"Mesh is not watertight ({boundary_edges} open boundary edges).",
            "actual": False,
            "threshold": "watertight == True",
            "recommended_skill": "ai-3d-mesh-pipeline" if require_watertight else None,
            "repair_command": _repair_cmd("ai-3d-mesh-pipeline", str(path)) if require_watertight else None,
        })

    limit = max_islands if max_islands is not None else (1 if island_policy == "single" else None)
    if limit is not None and island_count > limit:
        violations.append({
            "rule": "MESH_FLOATING_ISLANDS",
            "severity": "FAIL",
            "message": f"Mesh contains {island_count} components; exceeds explicit limit {limit}. Review legitimate parts before removing anything.",
            "actual": island_count,
            "threshold": f"<= {limit}",
            "recommended_skill": None,
            "repair_command": None,
        })
    elif limit is None and suspect_islands > 0:
        violations.append({
            "rule": "MESH_SUSPECTED_DEBRIS",
            "severity": "WARN" if island_policy == "multipart" else "FAIL",
            "message": f"{suspect_islands} tiny components are spatially detached from substantial parts. Review before removing.",
            "actual": suspect_islands,
            "threshold": "no distant tiny components (heuristic)",
            "recommended_skill": None,
            "repair_command": None,
        })
    elif limit is None and island_count > 1 and island_policy == "auto":
        violations.append({
            "rule": "MESH_MULTIPART_REVIEW",
            "severity": "WARN",
            "message": f"Mesh contains {island_count} components with no distant tiny debris detected; confirm intentional construction or use the multipart policy.",
            "actual": island_count,
            "threshold": "review intentional parts",
            "recommended_skill": None,
            "repair_command": None,
        })

    if pivot_offset_m > max_pivot_offset_m:
        violations.append({
            "rule": "MESH_PIVOT_NOT_GROUNDED",
            "severity": "FAIL",
            "message": (
                f"Bottom-center pivot is offset by {pivot_offset_m:.3f}m from (0,0,0) "
                f"(actual bottom-center: [{center_x:.3f}, {bottom_y:.3f}, {center_z:.3f}])."
            ),
            "actual": round(pivot_offset_m, 4),
            "threshold": f"<= {max_pivot_offset_m}m",
            "recommended_skill": "ai-3d-mesh-pipeline",
            "repair_command": _repair_cmd("ai-3d-mesh-pipeline", str(path)),
        })

    if max_extent_m < min_scale_m or max_extent_m > max_scale_m:
        violations.append({
            "rule": "MESH_METRIC_SCALE_OUT_OF_BOUNDS",
            "severity": "FAIL",
            "message": (
                f"Max metric extent {max_extent_m:.3f}m is outside [{min_scale_m}m, {max_scale_m}m] "
                f"(glTF 2.0 real-world meters)."
            ),
            "actual": round(max_extent_m, 4),
            "threshold": f"[{min_scale_m}m, {max_scale_m}m]",
            "recommended_skill": "ai-3d-mesh-pipeline",
            "repair_command": _repair_cmd("ai-3d-mesh-pipeline", str(path)),
        })

    return _finalize_report(str(path), "3d", metrics, violations)


# ---------------------------------------------------------------------------
# 3. Game Audio WAV Validator
# ---------------------------------------------------------------------------

def _read_wav_float(path: Path) -> Tuple[np.ndarray, int, int, int]:
    """Read PCM WAV into float32 array of shape (frames, channels) in [-1.0, 1.0]."""
    with wave.open(str(path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)

    if sampwidth == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        padded = np.zeros((b.shape[0], 4), dtype=np.uint8)
        padded[:, 1:4] = b
        ints = padded.view(np.int32).reshape(-1) >> 8
        data = ints.astype(np.float32) / 8388608.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

    samples = data.reshape(-1, channels)
    return samples, framerate, channels, sampwidth


def check_audio(
    input_path: str,
    max_leading_silence_ms: float = 20.0,
    silence_threshold_dbfs: float = -50.0,
    max_peak_dbfs: float = -0.1,
    min_rms_dbfs: float = -30.0,
    max_rms_dbfs: float = -6.0,
    channel_policy: str = "mono",
    loop: bool = False,
    max_loop_click_delta: float = 0.05,
) -> Dict[str, Any]:
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"WAV file not found: {input_path}")

    samples, sr, channels, sampwidth = _read_wav_float(path)
    nframes = samples.shape[0]
    duration_ms = (nframes / float(sr)) * 1000.0 if sr > 0 else 0.0

    # Leading dead-silence detection (Godot -50 dB Trim threshold)
    thresh_lin = 10.0 ** (silence_threshold_dbfs / 20.0)
    frame_amp = np.max(np.abs(samples), axis=1) if nframes > 0 else np.array([], dtype=np.float32)
    above = np.flatnonzero(frame_amp >= thresh_lin)
    if len(above) > 0:
        leading_silence_ms = (int(above[0]) / float(sr)) * 1000.0
        active_samples = samples[int(above[0]): int(above[-1]) + 1]
    else:
        leading_silence_ms = duration_ms
        active_samples = samples

    peak_lin = float(np.max(np.abs(samples))) if nframes > 0 else 0.0
    peak_dbfs = 20.0 * math.log10(max(peak_lin, 1e-12))
    clipped_samples = int(np.sum(np.abs(samples) >= 0.999))

    rms_full_lin = float(np.sqrt(np.mean(samples ** 2))) if nframes > 0 else 0.0
    rms_active_lin = float(np.sqrt(np.mean(active_samples ** 2))) if len(active_samples) > 0 else 0.0
    rms_full_dbfs = 20.0 * math.log10(max(rms_full_lin, 1e-12))
    rms_active_dbfs = 20.0 * math.log10(max(rms_active_lin, 1e-12))

    metrics: Dict[str, Any] = {
        "sample_rate": int(sr),
        "channels": int(channels),
        "bit_depth": int(sampwidth * 8),
        "duration_ms": round(duration_ms, 2),
        "leading_silence_ms": round(leading_silence_ms, 2),
        "peak_dbfs": round(peak_dbfs, 2),
        "clipped_samples": clipped_samples,
        "rms_active_dbfs": round(rms_active_dbfs, 2),
        "rms_full_dbfs": round(rms_full_dbfs, 2),
    }

    violations: List[Dict[str, Any]] = []

    if leading_silence_ms > max_leading_silence_ms:
        violations.append({
            "rule": "AUDIO_LEADING_SILENCE",
            "severity": "FAIL",
            "message": (
                f"Leading dead silence of {leading_silence_ms:.1f}ms below {silence_threshold_dbfs} dBFS "
                f"adds playback latency (limit: {max_leading_silence_ms}ms)."
            ),
            "actual": round(leading_silence_ms, 2),
            "threshold": f"<= {max_leading_silence_ms}ms",
            "recommended_skill": "game-audio-sfx-pipeline",
            "repair_command": _repair_cmd("game-audio-sfx-pipeline", str(path)),
        })

    if peak_dbfs > max_peak_dbfs or clipped_samples > 0:
        violations.append({
            "rule": "AUDIO_CLIPPING",
            "severity": "FAIL",
            "message": (
                f"Digital clipping detected: peak={peak_dbfs:.2f} dBFS "
                f"({clipped_samples} samples >= 0.999 full scale; ceiling {max_peak_dbfs} dBFS)."
            ),
            "actual": round(peak_dbfs, 2),
            "threshold": f"<= {max_peak_dbfs} dBFS",
            "recommended_skill": "game-audio-sfx-pipeline",
            "repair_command": _repair_cmd("game-audio-sfx-pipeline", str(path)),
        })

    if rms_active_dbfs < min_rms_dbfs or rms_active_dbfs > max_rms_dbfs:
        violations.append({
            "rule": "AUDIO_RMS_OUT_OF_RANGE",
            "severity": "FAIL",
            "message": (
                f"Active RMS loudness {rms_active_dbfs:.2f} dBFS is outside target range "
                f"[{min_rms_dbfs}, {max_rms_dbfs}] dBFS."
            ),
            "actual": round(rms_active_dbfs, 2),
            "threshold": f"[{min_rms_dbfs}, {max_rms_dbfs}] dBFS",
            "recommended_skill": "game-audio-sfx-pipeline",
            "repair_command": _repair_cmd("game-audio-sfx-pipeline", str(path)),
        })

    if channel_policy == "mono" and channels != 1:
        violations.append({
            "rule": "AUDIO_CHANNEL_POLICY_MISMATCH",
            "severity": "FAIL",
            "message": f"Expected mono (1ch) for 3D spatialized SFX, found {channels} channels.",
            "actual": channels,
            "threshold": "1 (mono)",
            "recommended_skill": "game-audio-sfx-pipeline",
            "repair_command": _repair_cmd("game-audio-sfx-pipeline", str(path)),
        })
    elif channel_policy == "stereo" and channels != 2:
        violations.append({
            "rule": "AUDIO_CHANNEL_POLICY_MISMATCH",
            "severity": "FAIL",
            "message": f"Expected stereo (2ch) for BGM/ambient track, found {channels} channels.",
            "actual": channels,
            "threshold": "2 (stereo)",
            "recommended_skill": "game-audio-sfx-pipeline",
            "repair_command": _repair_cmd("game-audio-sfx-pipeline", str(path)),
        })

    if loop and nframes >= 4:
        # Compare sample step across loop boundary vs typical adjacent sample step
        boundary_delta = float(np.max(np.abs(samples[-1] - samples[0])))
        win = min(int(sr * 0.02), nframes // 4)
        if win >= 2:
            head_rms = float(np.sqrt(np.mean(samples[:win] ** 2)))
            tail_rms = float(np.sqrt(np.mean(samples[-win:] ** 2)))
            rms_jump_db = abs(
                20.0 * math.log10(max(head_rms, 1e-6))
                - 20.0 * math.log10(max(tail_rms, 1e-6))
            )
        else:
            rms_jump_db = 0.0

        metrics["loop_boundary_delta"] = round(boundary_delta, 4)
        metrics["loop_edge_rms_jump_db"] = round(rms_jump_db, 2)

        if boundary_delta > max_loop_click_delta or rms_jump_db > 6.0:
            violations.append({
                "rule": "AUDIO_LOOP_SEAM_CLICK",
                "severity": "FAIL",
                "message": (
                    f"Loop boundary discontinuity detected: sample jump={boundary_delta:.4f} "
                    f"(limit {max_loop_click_delta}), edge RMS jump={rms_jump_db:.2f} dB (limit 6.0 dB)."
                ),
                "actual": round(boundary_delta, 4),
                "threshold": f"<= {max_loop_click_delta} and <= 6.0 dB",
                "recommended_skill": "game-audio-sfx-pipeline",
                "repair_command": _repair_cmd("game-audio-sfx-pipeline-loop", str(path)),
            })

    return _finalize_report(str(path), "audio", metrics, violations)


# ---------------------------------------------------------------------------
# 4. Directory Auditor (Manifest or Filename Conventions)
# ---------------------------------------------------------------------------

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".tga"}
MESH_EXTS = {".glb", ".gltf", ".obj", ".ply", ".stl"}
AUDIO_EXTS = {".wav"}


def _infer_2d_flags(path: Path) -> Dict[str, Any]:
    name = path.name.lower()
    full = str(path).lower()
    flags: Dict[str, Any] = {
        "pixel_art": False,
        "seamless": False,
        "normal_map": False,
        "asset_hint": "sprite",
    }
    if any(k in name for k in ("normal", "_nrm", "_n.", "norm_")):
        flags["normal_map"] = True
        flags["asset_hint"] = "pbr" if any(k in full for k in ("pbr", "material", "_mat", "albedo", "_orm", "orm_")) else "normal"
    elif any(k in name for k in ("pixel", "_px", "8bit", "16bit")):
        flags["pixel_art"] = True
        flags["asset_hint"] = "pixel_art"
    elif any(k in name for k in ("seamless", "tile", "terrain", "grass", "stone", "brick", "ground")):
        flags["seamless"] = True
        flags["asset_hint"] = "terrain"
    elif any(k in name for k in ("vfx", "flipbook", "particle", "_fx", "fire", "smoke", "explosion")):
        flags["asset_hint"] = "vfx"
    elif any(k in name for k in ("ui_", "panel", "button", "btn", "icon", "9slice", "frame")):
        flags["asset_hint"] = "ui"
    elif any(k in name for k in ("pbr", "albedo", "rough", "metal", "orm", "maskmap")):
        flags["asset_hint"] = "pbr"
    elif any(k in name for k in ("sheet", "atlas", "walk", "run", "idle", "anim")):
        flags["asset_hint"] = "spritesheet"
    return flags


def audit_dir(
    directory: str,
    manifest_path: Optional[str] = None,
) -> Dict[str, Any]:
    root = Path(directory)
    if not root.exists():
        raise FileNotFoundError(f"Directory not found: {directory}")

    manifest_map: Dict[str, Dict[str, Any]] = {}
    if manifest_path:
        with open(manifest_path, "r", encoding="utf-8") as f:
            raw_m = json.load(f)
        entries = raw_m if isinstance(raw_m, list) else raw_m.get("assets", [])
        for entry in entries:
            rel = str(Path(entry["path"]))
            manifest_map[rel] = entry

    results: List[Dict[str, Any]] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        ext = p.suffix.lower()
        rel = str(p.relative_to(root))
        cfg = manifest_map.get(rel, manifest_map.get(p.name, {}))

        if ext in IMAGE_EXTS:
            inferred = _infer_2d_flags(p)
            res = check_2d(
                str(p),
                pixel_art=bool(cfg.get("pixel_art", inferred["pixel_art"])),
                seamless=bool(cfg.get("seamless", inferred["seamless"])),
                normal_map=bool(cfg.get("normal_map", inferred["normal_map"])),
                pot_policy=str(cfg.get("pot_policy", "warn")),
                asset_hint=cfg.get("asset_hint", inferred["asset_hint"]),
            )
            results.append(res)
        elif ext in MESH_EXTS:
            res = check_3d(
                str(p),
                max_triangles=int(cfg.get("max_triangles", 50000)),
                min_scale_m=float(cfg.get("min_scale_m", 0.05)),
                max_scale_m=float(cfg.get("max_scale_m", 20.0)),
                max_pivot_offset_m=float(cfg.get("max_pivot_offset_m", 0.05)),
                max_islands=int(cfg["max_islands"]) if cfg.get("max_islands") is not None else None,
                island_policy=str(cfg.get("island_policy", "auto")),
                require_watertight=bool(cfg.get("require_watertight", False)),
            )
            results.append(res)
        elif ext in AUDIO_EXTS:
            name = p.name.lower()
            is_loop = bool(cfg.get("loop", any(k in name for k in ("loop", "bgm", "ambient", "amb"))))
            default_ch = "stereo" if any(k in name for k in ("bgm", "music", "ambient")) else "mono"
            res = check_audio(
                str(p),
                channel_policy=str(cfg.get("channel_policy", default_ch)),
                loop=is_loop,
            )
            results.append(res)

    total = len(results)
    passed = sum(1 for r in results if r["status"] == "PASS")
    warned = sum(1 for r in results if r["status"] == "WARN")
    failed = sum(1 for r in results if r["status"] == "FAIL")
    pass_rate = round(passed / total, 4) if total > 0 else 1.0

    skills_referenced = sorted({
        r["recommended_skill"] for r in results if r.get("recommended_skill")
    })

    return {
        "directory": str(root),
        "summary": {
            "total": total,
            "passed": passed,
            "warned": warned,
            "failed": failed,
            "pass_rate": pass_rate,
        },
        "recommended_skills": skills_referenced,
        "results": results,
    }


# ---------------------------------------------------------------------------
# 5. Synthetic Self-Test Suite
# ---------------------------------------------------------------------------

def _write_wav_16bit(path: Path, data: np.ndarray, sr: int = 44100) -> None:
    """Write float32 array shape (frames, channels) in [-1, 1] to 16-bit PCM WAV."""
    clipped = np.clip(data, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(pcm.shape[1])
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def run_self_test() -> int:
    with tempfile.TemporaryDirectory(prefix="qa_gate_selftest_") as tmpdir:
        root = Path(tmpdir)
        checks_summary: List[Dict[str, Any]] = []

        # --- 1. 2D Sprite (Alpha Fringe + NPOT) ---
        # Defective: 200x150 NPOT, red circle on dirty bright-green (0,255,0,0) transparent border
        yy, xx = np.ogrid[:150, :200]
        circle_bad = (xx - 100) ** 2 + (yy - 75) ** 2 <= 40 ** 2
        bad_sprite = np.zeros((150, 200, 4), dtype=np.uint8)
        bad_sprite[:, :, 1] = 255  # dirty green RGB where alpha == 0
        bad_sprite[circle_bad] = [220, 40, 40, 255]
        p_bad_sprite = root / "defective_walk_sheet.png"
        Image.fromarray(bad_sprite, "RGBA").save(p_bad_sprite)

        # Clean: 128x128 POT, red circle with proper alpha-bled RGB (220,40,40,0) on transparent pixels
        yy, xx = np.ogrid[:128, :128]
        circle_ok = (xx - 64) ** 2 + (yy - 64) ** 2 <= 36 ** 2
        ok_sprite = np.zeros((128, 128, 4), dtype=np.uint8)
        ok_sprite[:, :, :3] = [220, 40, 40]  # properly alpha-bled
        ok_sprite[circle_ok, 3] = 255
        p_ok_sprite = root / "clean_walk_sheet.png"
        Image.fromarray(ok_sprite, "RGBA").save(p_ok_sprite)

        r_bad_sprite = check_2d(str(p_bad_sprite), asset_hint="spritesheet")
        r_ok_sprite = check_2d(str(p_ok_sprite), asset_hint="spritesheet")
        assert r_bad_sprite["status"] == "FAIL", f"Expected FAIL for bad sprite: {r_bad_sprite}"
        assert r_bad_sprite["recommended_skill"] == "game-asset-qa-gate"
        # Exercise the actual emitted command (with this interpreter).
        command = shlex.split(r_bad_sprite["repair_command"])
        repaired = p_bad_sprite.with_name(f"{p_bad_sprite.stem}_fixed.png")
        subprocess.run([sys.executable, *command[1:]], check=True,
                       cwd=Path(__file__).resolve().parents[3], capture_output=True)
        repaired_pixels = np.array(Image.open(repaired))
        assert np.array_equal(repaired_pixels[..., 3], bad_sprite[..., 3])
        assert np.array_equal(repaired_pixels[circle_bad], bad_sprite[circle_bad])
        repaired_report = check_2d(str(repaired), asset_hint="spritesheet")
        assert repaired_report["status"] == "WARN"  # NPOT warning remains
        assert repaired_report["metrics"]["alpha_fringe_ring_pct"] == 0.0
        assert r_ok_sprite["status"] == "PASS", f"Expected PASS for clean sprite: {r_ok_sprite}"
        checks_summary.extend([r_bad_sprite, r_ok_sprite, repaired_report])

        # --- 2. 2D Pixel Art (FFT Grid SNR) ---
        # Defective: 256x256 blurry Gaussian smooth noise with soft semi-alpha
        rng = np.random.default_rng(42)
        blurry = ndimage.gaussian_filter(rng.uniform(0, 255, (256, 256, 3)), sigma=(7, 7, 0)).astype(np.uint8)
        p_bad_px = root / "defective_pixel_hero.png"
        Image.fromarray(blurry, "RGB").save(p_bad_px)

        # Clean: 64x64 crisp native 1x1 pixel art (8 palette colors, binary alpha)
        clean_px = np.zeros((64, 64, 4), dtype=np.uint8)
        clean_px[:, :, :3] = [60, 140, 220]
        clean_px[12:52, 12:52] = [60, 140, 220, 255]
        clean_px[20:44, 20:44] = [240, 200, 60, 255]
        p_ok_px = root / "clean_pixel_hero.png"
        Image.fromarray(clean_px, "RGBA").save(p_ok_px)

        r_bad_px = check_2d(str(p_bad_px), pixel_art=True, asset_hint="pixel_art")
        r_ok_px = check_2d(str(p_ok_px), pixel_art=True, asset_hint="pixel_art")
        assert r_bad_px["status"] == "FAIL", f"Expected FAIL for bad pixel art: {r_bad_px}"
        assert r_bad_px["recommended_skill"] == "ai-pixel-art-fixer"
        assert r_ok_px["status"] == "PASS", f"Expected PASS for clean pixel art: {r_ok_px}"
        checks_summary.extend([r_bad_px, r_ok_px])

        # --- 3. 2D Seamless Tile ---
        # Defective: 128x128 linear ramp (hard seam at wrap edge)
        ramp = np.tile(np.linspace(0, 255, 128, dtype=np.uint8), (128, 1))
        bad_tile = np.stack([ramp, ramp, ramp], axis=-1)
        p_bad_tile = root / "defective_grass_tile.png"
        Image.fromarray(bad_tile, "RGB").save(p_bad_tile)

        # Clean: 128x128 periodic 2D sinusoid
        u = np.linspace(0, 2 * math.pi, 128, endpoint=False)
        gx, gy = np.meshgrid(u, u)
        wave2d = ((np.sin(gx * 2) * np.cos(gy * 2) * 0.5 + 0.5) * 200 + 25).astype(np.uint8)
        ok_tile = np.stack([wave2d, np.clip(wave2d + 20, 0, 255).astype(np.uint8), wave2d], axis=-1)
        p_ok_tile = root / "clean_grass_tile.png"
        Image.fromarray(ok_tile, "RGB").save(p_ok_tile)

        r_bad_tile = check_2d(str(p_bad_tile), seamless=True, asset_hint="terrain")
        r_ok_tile = check_2d(str(p_ok_tile), seamless=True, asset_hint="terrain")
        assert r_bad_tile["status"] == "FAIL", f"Expected FAIL for bad tile: {r_bad_tile}"
        assert r_bad_tile["recommended_skill"] == "seamless-terrain-tileset"
        assert r_ok_tile["status"] == "PASS", f"Expected PASS for clean tile: {r_ok_tile}"
        checks_summary.extend([r_bad_tile, r_ok_tile])

        # --- 4. 2D Tangent-Space Normal Map ---
        # Defective: negative Z (B=20) and non-unit vectors
        bad_norm = np.full((128, 128, 3), [10, 10, 20], dtype=np.uint8)
        p_bad_norm = root / "defective_sprite_normal.png"
        Image.fromarray(bad_norm, "RGB").save(p_bad_norm)

        # Clean: unit-length outward tangent-space normal map (Z > 0)
        nx = np.sin(gx) * 0.3
        ny = np.cos(gy) * 0.3
        nz = np.sqrt(np.clip(1.0 - nx**2 - ny**2, 0.0, 1.0))
        ok_norm = np.stack([
            np.round((nx * 0.5 + 0.5) * 255),
            np.round((ny * 0.5 + 0.5) * 255),
            np.round((nz * 0.5 + 0.5) * 255),
        ], axis=-1).astype(np.uint8)
        p_ok_norm = root / "clean_sprite_normal.png"
        Image.fromarray(ok_norm, "RGB").save(p_ok_norm)

        r_bad_norm = check_2d(str(p_bad_norm), normal_map=True, asset_hint="normal")
        r_ok_norm = check_2d(str(p_ok_norm), normal_map=True, asset_hint="normal")
        assert r_bad_norm["status"] == "FAIL", f"Expected FAIL for bad normal map: {r_bad_norm}"
        assert r_bad_norm["recommended_skill"] == "sprite-normal-map-gen"
        assert r_ok_norm["status"] == "PASS", f"Expected PASS for clean normal map: {r_ok_norm}"
        checks_summary.extend([r_bad_norm, r_ok_norm])

        # --- 5. 3D Mesh (GLB) ---
        # Defective: 2 floating islands, ungrounded pivot, oversized 40m scale
        box_big = trimesh.creation.box(extents=[40.0, 40.0, 40.0])
        box_big.apply_translation([5.0, 25.0, -3.0])
        debris = trimesh.creation.box(extents=[1.0, 1.0, 1.0])
        debris.apply_translation([30.0, 30.0, 30.0])
        bad_mesh = trimesh.util.concatenate([box_big, debris])
        p_bad_mesh = root / "defective_prop.glb"
        bad_mesh.export(str(p_bad_mesh))

        # Clean: single watertight 1.0m box grounded at bottom-center (0, 0, 0)
        ok_mesh = trimesh.creation.box(extents=[1.0, 1.6, 0.8])
        ok_mesh.apply_translation([0.0, 0.8, 0.0])  # bottom y = 0.0, center x=0, z=0
        p_ok_mesh = root / "clean_prop.glb"
        ok_mesh.export(str(p_ok_mesh))

        r_bad_mesh = check_3d(str(p_bad_mesh))
        r_ok_mesh = check_3d(str(p_ok_mesh))
        assert r_bad_mesh["status"] == "FAIL", f"Expected FAIL for bad mesh: {r_bad_mesh}"
        assert r_bad_mesh["recommended_skill"] == "ai-3d-mesh-pipeline"
        assert r_ok_mesh["status"] == "PASS", f"Expected PASS for clean mesh: {r_ok_mesh}"
        checks_summary.extend([r_bad_mesh, r_ok_mesh])

        # Intentional multipart prop: adjacent bolt and main body. A
        # distant small component must still trigger auto QA.
        main = trimesh.creation.box(extents=[1, 1, 1])
        main.apply_translation([0, .5, 0])
        detail = trimesh.creation.box(extents=[.06, .06, .06])
        detail.apply_translation([.53, .5, 0])
        distant = detail.copy()
        distant.apply_translation([0, 2, 0])
        p_parts = root / "multipart_temp.glb"
        trimesh.util.concatenate([main, detail]).export(p_parts)
        assert check_3d(str(p_parts), max_pivot_offset_m=.1)["status"] == "WARN"
        assert check_3d(str(p_parts), max_pivot_offset_m=.1, island_policy="multipart")["status"] == "PASS"
        assert check_3d(str(p_parts), max_pivot_offset_m=.1, max_islands=1)["status"] == "FAIL"
        trimesh.util.concatenate([main, detail, distant]).export(p_parts)
        assert any(v["rule"] == "MESH_SUSPECTED_DEBRIS" and v["severity"] == "FAIL"
                   for v in check_3d(str(p_parts), max_pivot_offset_m=.1)["violations"])
        p_parts.unlink()

        # --- 6. Game Audio WAV (with --loop) ---
        sr = 44100
        # Defective: stereo (violates mono SFX policy), 150ms leading silence, clipped 0 dBFS, loop click
        silence = np.zeros((int(sr * 0.15), 2), dtype=np.float32)
        t_bad = np.arange(int(sr * 0.5), dtype=np.float32) / sr
        sig_bad = np.clip(1.5 * np.sin(2 * math.pi * 440.0 * t_bad + 0.7), -1.0, 1.0)
        # End at +0.9 while start is 0.0 -> massive loop boundary click
        sig_bad[-1] = 0.95
        bad_audio = np.vstack([silence, np.stack([sig_bad, sig_bad], axis=-1)])
        p_bad_wav = root / "defective_sfx_loop.wav"
        _write_wav_16bit(p_bad_wav, bad_audio, sr=sr)

        # Clean: mono, 0ms leading silence, -14 dBFS RMS (-11 dBFS peak), exact integer cycles (zero loop click)
        n_clean = sr  # 1.0 second -> 440 Hz has exact 440 cycles
        t_ok = np.arange(n_clean, dtype=np.float32) / sr
        # RMS of sine with amplitude A is A/sqrt(2); target RMS -14 dBFS -> A = 10^(-14/20)*sqrt(2) ~= 0.282
        amp = (10.0 ** (-14.0 / 20.0)) * math.sqrt(2.0)
        sig_ok = (amp * np.sin(2 * math.pi * 440.0 * t_ok)).reshape(-1, 1).astype(np.float32)
        p_ok_wav = root / "clean_sfx_loop.wav"
        _write_wav_16bit(p_ok_wav, sig_ok, sr=sr)

        r_bad_wav = check_audio(str(p_bad_wav), channel_policy="mono", loop=True)
        r_ok_wav = check_audio(str(p_ok_wav), channel_policy="mono", loop=True)
        assert r_bad_wav["status"] == "FAIL", f"Expected FAIL for bad audio: {r_bad_wav}"
        assert r_bad_wav["recommended_skill"] == "game-audio-sfx-pipeline"
        assert r_ok_wav["status"] == "PASS", f"Expected PASS for clean audio: {r_ok_wav}"
        checks_summary.extend([r_bad_wav, r_ok_wav])

        # --- 7. Audit Directory End-to-End ---
        audit_report = audit_dir(str(root))
        assert audit_report["summary"]["total"] == 13, f"Expected 13 assets, got {audit_report['summary']}"
        assert audit_report["summary"]["passed"] == 6, f"Expected 6 passed, got {audit_report['summary']}"
        assert audit_report["summary"]["failed"] == 6, f"Expected 6 failed, got {audit_report['summary']}"
        assert audit_report["summary"]["warned"] == 1
        assert abs(audit_report["summary"]["pass_rate"] - round(6 / 13, 4)) < 1e-6

        output = {
            "self_test_status": "SELF-TEST PASSED",
            "audit_summary": audit_report["summary"],
            "recommended_skills_triggered": audit_report["recommended_skills"],
            "cases": [
                {
                    "asset": Path(c["asset_path"]).name,
                    "domain": c["domain"],
                    "status": c["status"],
                    "violated_rules": [v["rule"] for v in c["violations"]],
                    "recommended_skill": c["recommended_skill"],
                    "metrics": c["metrics"],
                }
                for c in checks_summary
            ],
        }
        print(json.dumps(output, indent=2))
        print("SELF-TEST PASSED")
        return 0


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="asset_qa_gate.py",
        description="Cross-Domain Automated Game Asset QA Gate & Self-Healing Validator",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # check-2d
    p2d = sub.add_parser("check-2d", help="Validate 2D sprite, pixel art, seamless tile, or normal map")
    p2d.add_argument("input", help="Path to 2D image file")
    p2d.add_argument("--pixel-art", action="store_true", help="Enable FFT grid SNR pixel-art check")
    p2d.add_argument("--seamless", action="store_true", help="Enable periodic wrap seam ratio check")
    p2d.add_argument("--normal-map", action="store_true", help="Enable tangent-space normal map unit-length & Z>0 check")
    p2d.add_argument("--pot-policy", choices=["warn", "fail", "ignore"], default="warn")
    p2d.add_argument("--asset-hint", default=None, help="Hint: sprite, spritesheet, pixel_art, terrain, normal, pbr, ui, vfx")
    p2d.add_argument("--max-fringe-pct", type=float, default=5.0)
    p2d.add_argument("--min-fft-snr", type=float, default=5.0)
    p2d.add_argument("--max-wrap-ratio", type=float, default=2.2)

    repair = sub.add_parser("repair-alpha", help="Repair transparent border RGB without changing alpha or geometry")
    repair.add_argument("input")
    repair.add_argument("--output", "-o", required=True)

    # check-3d
    p3d = sub.add_parser("check-3d", help="Validate 3D GLB/GLTF/OBJ mesh topology, pivot, and metric scale")
    p3d.add_argument("input", help="Path to 3D mesh file")
    p3d.add_argument("--max-triangles", type=int, default=50000)
    p3d.add_argument("--min-scale-m", type=float, default=0.05)
    p3d.add_argument("--max-scale-m", type=float, default=20.0)
    p3d.add_argument("--max-pivot-offset-m", type=float, default=0.05)
    p3d.add_argument("--max-islands", type=int, default=None, help="Explicit strict component-count limit")
    p3d.add_argument("--island-policy", choices=["auto", "single", "multipart"], default="auto", help="Auto flags distant tiny parts, single requires one component, multipart accepts reviewed assemblies")
    p3d.add_argument("--require-watertight", action="store_true")

    # check-audio
    paud = sub.add_parser("check-audio", help="Validate game WAV audio silence, loudness, clipping, channels, and loop seams")
    paud.add_argument("input", help="Path to WAV audio file")
    paud.add_argument("--max-leading-silence-ms", type=float, default=20.0)
    paud.add_argument("--silence-threshold-dbfs", type=float, default=-50.0)
    paud.add_argument("--max-peak-dbfs", type=float, default=-0.1)
    paud.add_argument("--min-rms-dbfs", type=float, default=-30.0)
    paud.add_argument("--max-rms-dbfs", type=float, default=-6.0)
    paud.add_argument("--channel-policy", choices=["mono", "stereo", "any"], default="mono")
    paud.add_argument("--loop", action="store_true", help="Check loop boundary click/seam delta")
    paud.add_argument("--max-loop-click-delta", type=float, default=0.05)

    # audit-dir
    pdir = sub.add_parser("audit-dir", help="Recursively audit a directory of mixed game assets")
    pdir.add_argument("directory", help="Directory containing game assets")
    pdir.add_argument("--manifest", default=None, help="Optional JSON manifest with per-asset overrides")
    pdir.add_argument("--output", "-o", default=None, help="Optional JSON report output file")

    # self-test
    sub.add_parser("self-test", help="Run synthetic defective-vs-clean validation suite across 2D, 3D, and Audio")

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "self-test":
        return run_self_test()

    if args.command == "repair-alpha":
        pixels = repair_alpha_fringe(args.input, args.output)
        report = check_2d(args.output, pot_policy="ignore")
        print(json.dumps({"repaired_pixels": pixels, "qa_report": report}, indent=2))
        return 0 if report["status"] != "FAIL" else 1

    if args.command == "check-2d":
        report = check_2d(
            args.input,
            pixel_art=args.pixel_art,
            seamless=args.seamless,
            normal_map=args.normal_map,
            pot_policy=args.pot_policy,
            asset_hint=args.asset_hint,
            max_fringe_pct=args.max_fringe_pct,
            min_fft_snr=args.min_fft_snr,
            max_wrap_ratio=args.max_wrap_ratio,
        )
        print(json.dumps(report, indent=2))
        return 0 if report["status"] != "FAIL" else 1

    if args.command == "check-3d":
        report = check_3d(
            args.input,
            max_triangles=args.max_triangles,
            min_scale_m=args.min_scale_m,
            max_scale_m=args.max_scale_m,
            max_pivot_offset_m=args.max_pivot_offset_m,
            max_islands=args.max_islands,
            island_policy=args.island_policy,
            require_watertight=args.require_watertight,
        )
        print(json.dumps(report, indent=2))
        return 0 if report["status"] != "FAIL" else 1

    if args.command == "check-audio":
        report = check_audio(
            args.input,
            max_leading_silence_ms=args.max_leading_silence_ms,
            silence_threshold_dbfs=args.silence_threshold_dbfs,
            max_peak_dbfs=args.max_peak_dbfs,
            min_rms_dbfs=args.min_rms_dbfs,
            max_rms_dbfs=args.max_rms_dbfs,
            channel_policy=args.channel_policy,
            loop=args.loop,
            max_loop_click_delta=args.max_loop_click_delta,
        )
        print(json.dumps(report, indent=2))
        return 0 if report["status"] != "FAIL" else 1

    if args.command == "audit-dir":
        report = audit_dir(args.directory, manifest_path=args.manifest)
        text = json.dumps(report, indent=2)
        if args.output:
            Path(args.output).write_text(text + "\n", encoding="utf-8")
        print(text)
        return 0 if report["summary"]["failed"] == 0 else 1

    return 2


if __name__ == "__main__":
    sys.exit(main())
