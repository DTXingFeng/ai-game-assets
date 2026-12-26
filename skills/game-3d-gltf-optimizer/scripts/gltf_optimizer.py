#!/usr/bin/env python3
"""
game-3d-gltf-optimizer: Pure-Python 3D glTF/GLB GPU-render & memory optimization pipeline.

Implements:
  1. Attribute-preserving vertex deduplication (welds identical pos+normal+uv vertices)
  2. Tom Forsyth's Linear-Speed Vertex Cache Optimization (2006) minimizing FIFO ACMR
  3. Pre-transform vertex fetch reordering (strictly monotonic first-use vertex indices)
  4. Multi-material diffuse texture atlas merging with 4x4 block-aligned POT packing,
     gutter padding, and nearest-interior RGB edge dilation (KTX2/BC7/ASTC-ready)
  5. Optional auto-delegation to external `gltfpack` / `toktx` if present on PATH,
     with 100% pure-Python fallback always guaranteed.

Dependencies: numpy, scipy, Pillow, trimesh (CPU-only, zero GPU/Blender required).
"""

from __future__ import annotations

import argparse
import base64
import io
import collections
import json
import math
import os
import shutil
import subprocess
import struct
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import unquote, unquote_to_bytes, urlsplit

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
import trimesh


# ---------------------------------------------------------------------------
# Tom Forsyth (2006) Linear-Speed Vertex Cache Optimisation Constants
# Reference: https://tomforsyth1000.github.io/papers/fast_vert_cache_opt.html
# ---------------------------------------------------------------------------
FORSYTH_MAX_CACHE_SIZE = 32
FORSYTH_CACHE_DECAY_POWER = 1.5
FORSYTH_LAST_TRI_SCORE = 0.75
FORSYTH_VALENCE_BOOST_SCALE = 2.0
FORSYTH_VALENCE_BOOST_POWER = 0.5


def is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def next_power_of_two(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def align_up(n: int, alignment: int = 4) -> int:
    return ((n + alignment - 1) // alignment) * alignment


def align_down(n: int, alignment: int = 4) -> int:
    return max(alignment, (n // alignment) * alignment)


# ---------------------------------------------------------------------------
# 1. Post-Transform FIFO Vertex Cache Simulation (ACMR & ATVR)
# ---------------------------------------------------------------------------
def compute_acmr(faces: np.ndarray, cache_size: int = 16) -> Tuple[float, float, int]:
    """
    Simulate an idealized hardware FIFO post-transform vertex cache.

    Args:
        faces: (T, 3) integer array of triangle vertex indices.
        cache_size: FIFO cache capacity (commonly 16 or 32).

    Returns:
        (acmr, atvr, total_misses)
        - acmr: Average Cache Miss Ratio = misses / num_triangles (ideal ~0.5, worst 3.0)
        - atvr: Average Transform to Vertex Ratio = misses / num_unique_vertices (ideal 1.0)
        - total_misses: Total vertex shader invocations
    """
    faces = np.asarray(faces, dtype=np.int64)
    num_tris = len(faces)
    if num_tris == 0:
        return 0.0, 0.0, 0

    fifo: collections.deque[int] = collections.deque()
    in_cache: set[int] = set()
    misses = 0
    used_verts: set[int] = set()

    for idx in faces.ravel().tolist():
        used_verts.add(idx)
        if idx not in in_cache:
            misses += 1
            if len(fifo) >= cache_size:
                evicted = fifo.popleft()
                in_cache.discard(evicted)
            fifo.append(idx)
            in_cache.add(idx)

    acmr = misses / float(num_tris)
    atvr = misses / float(max(1, len(used_verts)))
    return acmr, atvr, misses


# ---------------------------------------------------------------------------
# 2. Attribute-Preserving Vertex Deduplication
# ---------------------------------------------------------------------------
def deduplicate_vertices(
    vertices: np.ndarray,
    faces: np.ndarray,
    normals: Optional[np.ndarray] = None,
    uvs: Optional[np.ndarray] = None,
    pos_tol: float = 1e-6,
    attr_tol: float = 1e-5,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Weld identical vertices (matching position, normal, and UV within tolerance)
    while preserving UV seams and sharp-edge normal splits. Also removes
    degenerate triangles and unreferenced vertices.
    """
    vertices = np.asarray(vertices, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.int64)

    if len(faces) == 0 or len(vertices) == 0:
        return vertices, faces, normals, uvs

    # Quantize attributes into integer keys for exact fast hashing
    pos_q = np.round(vertices / pos_tol).astype(np.int64)
    cols = [pos_q]

    if normals is not None and len(normals) == len(vertices):
        norm_q = np.round(np.asarray(normals, dtype=np.float32) / attr_tol).astype(np.int64)
        cols.append(norm_q)
    else:
        normals = None

    if uvs is not None and len(uvs) == len(vertices):
        uv_q = np.round(np.asarray(uvs, dtype=np.float32) / attr_tol).astype(np.int64)
        cols.append(uv_q)
    else:
        uvs = None

    key_mat = np.ascontiguousarray(np.hstack(cols))
    row_view = key_mat.view(np.dtype((np.void, key_mat.dtype.itemsize * key_mat.shape[1]))).ravel()
    _, unique_idx, inverse = np.unique(row_view, return_index=True, return_inverse=True)

    # Sort unique_idx so initial ordering stays deterministic
    order = np.argsort(unique_idx)
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(len(order))

    kept = unique_idx[order]
    new_vertices = vertices[kept]
    new_normals = normals[kept] if normals is not None else None
    new_uvs = uvs[kept] if uvs is not None else None
    new_faces = inv_order[inverse[faces]]

    # Remove degenerate triangles (duplicate vertex index in a triangle)
    valid_tri = (
        (new_faces[:, 0] != new_faces[:, 1])
        & (new_faces[:, 1] != new_faces[:, 2])
        & (new_faces[:, 2] != new_faces[:, 0])
    )
    new_faces = new_faces[valid_tri]

    # Prune any unreferenced vertices
    if len(new_faces) > 0:
        used = np.unique(new_faces)
        if len(used) < len(new_vertices):
            remap = np.full(len(new_vertices), -1, dtype=np.int64)
            remap[used] = np.arange(len(used), dtype=np.int64)
            new_vertices = new_vertices[used]
            if new_normals is not None:
                new_normals = new_normals[used]
            if new_uvs is not None:
                new_uvs = new_uvs[used]
            new_faces = remap[new_faces]

    return new_vertices, new_faces.astype(np.int64), new_normals, new_uvs


# ---------------------------------------------------------------------------
# 3. Tom Forsyth Linear-Speed Vertex Cache Optimization
# ---------------------------------------------------------------------------
def _build_forsyth_luts(max_cache_size: int, max_valence: int) -> Tuple[List[float], List[float]]:
    """Precompute Forsyth vertex cache-position and valence-boost score tables."""
    cache_scores = [0.0] * max_cache_size
    scaler = 1.0 / float(max(1, max_cache_size - 3))
    for pos in range(max_cache_size):
        if pos < 3:
            cache_scores[pos] = FORSYTH_LAST_TRI_SCORE
        else:
            s = 1.0 - (pos - 3) * scaler
            cache_scores[pos] = (s ** FORSYTH_CACHE_DECAY_POWER) if s > 0.0 else 0.0

    valence_scores = [0.0] * (max_valence + 1)
    for v in range(1, max_valence + 1):
        valence_scores[v] = FORSYTH_VALENCE_BOOST_SCALE * (float(v) ** (-FORSYTH_VALENCE_BOOST_POWER))

    return cache_scores, valence_scores


def forsyth_optimize(
    faces: np.ndarray,
    num_vertices: int,
    model_cache_size: int = FORSYTH_MAX_CACHE_SIZE,
) -> np.ndarray:
    """
    Reorder triangle indices using Tom Forsyth's Linear-Speed Vertex Cache
    Optimisation algorithm (2006) with a modelled 32-entry LRU cache.

    Preserves exact triangle winding order and vertex set.
    """
    faces = np.asarray(faces, dtype=np.int64)
    num_tris = len(faces)
    if num_tris <= 1 or num_vertices == 0:
        return faces.copy()

    # Build vertex -> adjacent active triangles lists
    vert_tris: List[List[int]] = [[] for _ in range(num_vertices)]
    f0_list = faces[:, 0].tolist()
    f1_list = faces[:, 1].tolist()
    f2_list = faces[:, 2].tolist()

    for t in range(num_tris):
        vert_tris[f0_list[t]].append(t)
        vert_tris[f1_list[t]].append(t)
        vert_tris[f2_list[t]].append(t)

    num_active = [len(vt) for vt in vert_tris]
    max_valence = max(num_active) if num_active else 1
    cache_lut, valence_lut = _build_forsyth_luts(model_cache_size, max(1, max_valence))

    # Initial vertex scores (none in cache yet)
    vert_score = [valence_lut[v] if v > 0 else -1.0 for v in num_active]
    tri_added = [False] * num_tris
    tri_score = [
        vert_score[f0_list[t]] + vert_score[f1_list[t]] + vert_score[f2_list[t]]
        for t in range(num_tris)
    ]

    # Pick initial best triangle
    best_tri = max(range(num_tris), key=tri_score.__getitem__)
    scan_cursor = 0

    lru_cache: List[int] = []
    out_order: List[int] = []
    out_order_append = out_order.append

    for _ in range(num_tris):
        if best_tri < 0 or tri_added[best_tri]:
            # Fallback scan for best remaining triangle across disconnected components
            best_score = -1.0
            best_tri = -1
            # Advance cursor past already-added triangles
            while scan_cursor < num_tris and tri_added[scan_cursor]:
                scan_cursor += 1
            for t in range(scan_cursor, num_tris):
                if not tri_added[t]:
                    sc = tri_score[t]
                    if sc > best_score:
                        best_score = sc
                        best_tri = t
            if best_tri < 0:
                break

        tri_added[best_tri] = True
        out_order_append(best_tri)

        v0 = f0_list[best_tri]
        v1 = f1_list[best_tri]
        v2 = f2_list[best_tri]
        tri_verts = (v0, v1, v2)

        # Decrement active valence and remove emitted triangle from vertex lists
        for v in tri_verts:
            num_active[v] -= 1
            vt = vert_tris[v]
            # Swap-pop for O(1) removal
            idx = vt.index(best_tri)
            vt[idx] = vt[-1]
            vt.pop()

        # Move/insert triangle's 3 vertices to the front of the modelled LRU cache
        # Preserve unique order [v0, v1, v2] followed by previous cache entries
        new_cache = [v0, v1, v2]
        tset = {v0, v1, v2}
        for cv in lru_cache:
            if cv not in tset:
                new_cache.append(cv)

        # Update scores for all vertices in new_cache (including up to 3 evicted ones)
        next_best_tri = -1
        next_best_score = -1.0

        for pos, v in enumerate(new_cache):
            na = num_active[v]
            if na == 0:
                new_s = -1.0
            elif pos < model_cache_size:
                new_s = cache_lut[pos] + valence_lut[na]
            else:
                # Evicted from modelled cache
                new_s = valence_lut[na]

            delta = new_s - vert_score[v]
            vert_score[v] = new_s

            # Update adjacent active triangles' scores and track best candidate
            for t in vert_tris[v]:
                ts = tri_score[t] + delta
                tri_score[t] = ts
                if ts > next_best_score:
                    next_best_score = ts
                    next_best_tri = t

        # Shrink cache back to model_cache_size
        lru_cache = new_cache[:model_cache_size]
        best_tri = next_best_tri

    return faces[np.asarray(out_order, dtype=np.int64)]


# ---------------------------------------------------------------------------
# 4. Pre-Transform Vertex Fetch Optimization
# ---------------------------------------------------------------------------
def optimize_vertex_fetch(
    faces: np.ndarray,
    vertices: np.ndarray,
    normals: Optional[np.ndarray] = None,
    uvs: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], bool]:
    """
    Reorder vertex buffers into strict first-use order as encountered in `faces`.
    Maximizes pre-transform GPU memory prefetch locality.

    Returns:
        (new_faces, new_vertices, new_normals, new_uvs, is_monotonic)
    """
    faces = np.asarray(faces, dtype=np.int64)
    n_verts = len(vertices)
    if len(faces) == 0 or n_verts == 0:
        return faces, vertices, normals, uvs, True

    remap = np.full(n_verts, -1, dtype=np.int64)
    order: List[int] = []
    next_id = 0

    flat = faces.ravel().tolist()
    for v in flat:
        if remap[v] == -1:
            remap[v] = next_id
            order.append(v)
            next_id += 1

    order_arr = np.asarray(order, dtype=np.int64)
    new_faces = remap[faces]
    new_vertices = vertices[order_arr]
    new_normals = normals[order_arr] if normals is not None else None
    new_uvs = uvs[order_arr] if uvs is not None else None

    # Verify strict monotonic first-use order: first appearances must be 0, 1, 2, ...
    seen_max = -1
    monotonic = True
    for v in new_faces.ravel().tolist():
        if v > seen_max:
            if v != seen_max + 1:
                monotonic = False
                break
            seen_max = v

    return new_faces, new_vertices, new_normals, new_uvs, monotonic


# ---------------------------------------------------------------------------
# 5. Multi-Material 4x4 Block-Aligned POT Texture Atlas Packing + RGB Dilation
# ---------------------------------------------------------------------------
@dataclass
class SubMeshData:
    name: str
    vertices: np.ndarray
    faces: np.ndarray
    normals: np.ndarray
    uvs: np.ndarray
    texture: Image.Image  # RGBA PIL Image
    base_color_factor: Tuple[int, int, int, int] = (255, 255, 255, 255)


def _extract_material_texture(mesh: trimesh.Trimesh) -> Tuple[Image.Image, Tuple[int, int, int, int]]:
    """Extract an RGBA PIL texture from a trimesh visual, or synthesize a 16x16 color swatch."""
    visual = mesh.visual
    color = (200, 200, 200, 255)

    if hasattr(visual, "material") and visual.material is not None:
        mat = visual.material
        tex = getattr(mat, "baseColorTexture", None)
        if tex is None:
            tex = getattr(mat, "image", None)
        if isinstance(tex, Image.Image):
            return tex.convert("RGBA"), (255, 255, 255, 255)

        bcf = getattr(mat, "baseColorFactor", None)
        if bcf is not None:
            arr = np.asarray(bcf, dtype=np.float64).ravel()
            if len(arr) >= 3:
                if arr.max() <= 1.0:
                    arr = np.clip(np.round(arr * 255.0), 0, 255)
                r, g, b = int(arr[0]), int(arr[1]), int(arr[2])
                a = int(arr[3]) if len(arr) >= 4 else 255
                color = (r, g, b, a)
        elif hasattr(mat, "diffuse") and mat.diffuse is not None:
            arr = np.asarray(mat.diffuse, dtype=np.float64).ravel()
            if len(arr) >= 3:
                if arr.max() <= 1.0:
                    arr = np.clip(np.round(arr * 255.0), 0, 255)
                color = (int(arr[0]), int(arr[1]), int(arr[2]), int(arr[3]) if len(arr) >= 4 else 255)

    swatch = Image.new("RGBA", (16, 16), color)
    return swatch, color


def _dilate_tile_into_gutter(tile_rgba: np.ndarray, gutter: int) -> np.ndarray:
    """
    Place `tile_rgba` (H, W, 4) centered inside a (H + 2*gutter, W + 2*gutter, 4)
    padded buffer and fill the gutter using exact nearest-interior RGB+A edge dilation
    via Euclidean Distance Transform (prevents bilinear/mipmap & 4x4 block bleed).
    """
    h, w, _ = tile_rgba.shape
    if gutter <= 0:
        return tile_rgba.copy()

    ph, pw = h + 2 * gutter, w + 2 * gutter
    padded = np.zeros((ph, pw, 4), dtype=np.uint8)
    padded[gutter : gutter + h, gutter : gutter + w] = tile_rgba

    # Valid interior mask: pixels inside tile with non-zero alpha (fallback to full tile rect)
    valid = np.zeros((ph, pw), dtype=bool)
    inner_alpha = tile_rgba[:, :, 3] > 0
    if np.any(inner_alpha):
        valid[gutter : gutter + h, gutter : gutter + w] = inner_alpha
    else:
        valid[gutter : gutter + h, gutter : gutter + w] = True

    # Nearest valid pixel lookup via EDT
    _, indices = distance_transform_edt(~valid, return_indices=True)
    nearest_y, nearest_x = indices[0], indices[1]

    # Dilate RGB everywhere outside valid mask; replicate edge alpha into gutter
    out = padded.copy()
    outside = ~valid
    out[outside, 0] = padded[nearest_y[outside], nearest_x[outside], 0]
    out[outside, 1] = padded[nearest_y[outside], nearest_x[outside], 1]
    out[outside, 2] = padded[nearest_y[outside], nearest_x[outside], 2]
    # For gutter pixels (outside the tile box), also replicate border alpha for seamless filtering
    in_tile_box = np.zeros((ph, pw), dtype=bool)
    in_tile_box[gutter : gutter + h, gutter : gutter + w] = True
    gutter_mask = ~in_tile_box
    out[gutter_mask, 3] = padded[nearest_y[gutter_mask], nearest_x[gutter_mask], 3]
    return out


def _shelf_pack_rects(
    rects: List[Tuple[int, int, int]],
    bin_w: int,
    bin_h: int,
) -> Optional[Dict[int, Tuple[int, int]]]:
    """
    Deterministic shelf bin-packer (height-descending).
    `rects`: list of (id, w, h). All dimensions are multiples of 4, so every placed
    (x, y) origin is automatically 4x4 block-aligned.
    """
    sorted_rects = sorted(rects, key=lambda r: (-r[2], -r[1], r[0]))
    placements: Dict[int, Tuple[int, int]] = {}
    cursor_x = 0
    cursor_y = 0
    shelf_h = 0

    for rid, rw, rh in sorted_rects:
        if rw > bin_w or rh > bin_h:
            return None
        if cursor_x + rw > bin_w:
            cursor_x = 0
            cursor_y += shelf_h
            shelf_h = 0
        if cursor_y + rh > bin_h:
            return None
        placements[rid] = (cursor_x, cursor_y)
        cursor_x += rw
        if rh > shelf_h:
            shelf_h = rh

    return placements


def pack_textures_to_pot_atlas(
    textures: List[Image.Image],
    max_tex_size: int = 1024,
    gutter_px: int = 4,
) -> Tuple[Image.Image, List[Tuple[int, int, int, int]], Dict[str, Any]]:
    """
    Pack multiple RGBA textures into a single Power-of-Two (POT), 4x4 block-aligned
    texture atlas with gutter padding and RGB edge dilation.

    Returns:
        (atlas_image, inner_boxes, atlas_meta)
        where inner_boxes[i] = (x0, y0, tw, th) in PIL pixel coordinates (top-left origin).
    """
    max_tex_size = max(64, next_power_of_two(max_tex_size))
    # Enforce 4x4 block-aligned gutter so inner origins AND outer strides are multiples of 4
    gutter = align_up(max(0, gutter_px), 4) if gutter_px > 0 else 0

    orig_sizes = [(img.width, img.height) for img in textures]

    # Candidate POT dimensions (up to max_tex_size), ordered by smallest area first
    pot_vals = []
    s = 64
    while s <= max_tex_size:
        pot_vals.append(s)
        s *= 2
    candidate_bins = sorted(
        [(w, h) for w in pot_vals for h in pot_vals if max(w, h) <= max_tex_size and max(w, h) <= 2 * min(w, h)],
        key=lambda wh: (wh[0] * wh[1], abs(wh[0] - wh[1]), wh[0]),
    )

    # Try packing at scale 1.0, then progressively shrink until it fits within max_tex_size
    chosen_scale = 1.0
    chosen_bin: Optional[Tuple[int, int]] = None
    chosen_placements: Optional[Dict[int, Tuple[int, int]]] = None
    chosen_inner_sizes: List[Tuple[int, int]] = []

    scale = 1.0
    for _ in range(16):
        inner_sizes = []
        padded_rects = []
        for i, (ow, oh) in enumerate(orig_sizes):
            tw = align_down(max(16, int(round(ow * scale))), 4)
            th = align_down(max(16, int(round(oh * scale))), 4)
            # Cap single tile so padded tile fits in max_tex_size
            max_tile = max(16, max_tex_size - 2 * gutter)
            if tw > max_tile:
                tw = align_down(max_tile, 4)
            if th > max_tile:
                th = align_down(max_tile, 4)
            inner_sizes.append((tw, th))
            padded_rects.append((i, tw + 2 * gutter, th + 2 * gutter))

        for bw, bh in candidate_bins:
            pl = _shelf_pack_rects(padded_rects, bw, bh)
            if pl is not None:
                chosen_scale = scale
                chosen_bin = (bw, bh)
                chosen_placements = pl
                chosen_inner_sizes = inner_sizes
                break
        if chosen_bin is not None:
            break
        scale *= 0.8

    if chosen_bin is None or chosen_placements is None:
        raise RuntimeError(
            f"Unable to pack {len(textures)} textures into max_tex_size={max_tex_size} "
            f"with gutter_px={gutter}."
        )

    atlas_w, atlas_h = chosen_bin
    atlas_arr = np.zeros((atlas_h, atlas_w, 4), dtype=np.uint8)
    inner_boxes: List[Tuple[int, int, int, int]] = []

    for i, img in enumerate(textures):
        tw, th = chosen_inner_sizes[i]
        slot_x, slot_y = chosen_placements[i]
        resized = img.resize((tw, th), Image.Resampling.LANCZOS) if (img.width, img.height) != (tw, th) else img
        tile_arr = np.asarray(resized.convert("RGBA"), dtype=np.uint8)
        dilated = _dilate_tile_into_gutter(tile_arr, gutter)
        ph, pw, _ = dilated.shape
        atlas_arr[slot_y : slot_y + ph, slot_x : slot_x + pw] = dilated
        inner_boxes.append((slot_x + gutter, slot_y + gutter, tw, th))

    atlas_img = Image.fromarray(atlas_arr, mode="RGBA")
    meta = {
        "merged": True,
        "width": atlas_w,
        "height": atlas_h,
        "is_pot": is_power_of_two(atlas_w) and is_power_of_two(atlas_h),
        "is_4x4_aligned": (atlas_w % 4 == 0) and (atlas_h % 4 == 0),
        "gutter_px": gutter,
        "scale_applied": round(chosen_scale, 4),
        "tiles_packed": len(textures),
        "tile_boxes_px": [
            {"tile_index": i, "x": x0, "y": y0, "w": tw, "h": th}
            for i, (x0, y0, tw, th) in enumerate(inner_boxes)
        ],
    }
    return atlas_img, inner_boxes, meta


def remap_uvs_to_atlas(
    uvs: np.ndarray,
    inner_box: Tuple[int, int, int, int],
    atlas_w: int,
    atlas_h: int,
) -> np.ndarray:
    """
    Remap normalized [0, 1] glTF UVs (bottom-left origin, v=0 bottom, v=1 top)
    into a tile's inner region (x0, y0, tw, th) in PIL coordinates (top-left origin).
    """
    x0, y0, tw, th = inner_box
    uv = np.asarray(uvs, dtype=np.float64).copy()

    # Handle slight out-of-range float noise vs tiled UVs
    u = uv[:, 0]
    v = uv[:, 1]
    u = np.where((u < -1e-4) | (u > 1.0 + 1e-4), np.mod(u, 1.0), np.clip(u, 0.0, 1.0))
    v = np.where((v < -1e-4) | (v > 1.0 + 1e-4), np.mod(v, 1.0), np.clip(v, 0.0, 1.0))

    # Inset by 0.5 texel? No—with 4px RGB edge dilation, exact [x0, x0+tw] mapping
    # stays strictly inside the dilated cell even under bilinear filtering.
    u_new = (x0 + u * tw) / float(atlas_w)
    v_bottom = (atlas_h - (y0 + th)) / float(atlas_h)
    v_new = v_bottom + v * (th / float(atlas_h))
    return np.column_stack([u_new, v_new]).astype(np.float32)


# ---------------------------------------------------------------------------
# 6. Scene Extraction, Full Optimization Pipeline & External Tool Delegation
# ---------------------------------------------------------------------------
def extract_submeshes_from_glb(input_path: Path) -> List[SubMeshData]:
    """Load a GLB/glTF via trimesh and extract world-transformed textured submeshes."""
    loaded = trimesh.load(str(input_path), force="scene")
    submeshes: List[SubMeshData] = []

    if isinstance(loaded, trimesh.Trimesh):
        scene = trimesh.Scene({"mesh_0": loaded})
    else:
        scene = loaded

    for node_name in scene.graph.nodes_geometry:
        transform, geom_name = scene.graph[node_name]
        geom = scene.geometry.get(geom_name)
        if not isinstance(geom, trimesh.Trimesh) or len(geom.faces) == 0:
            continue

        mesh = geom.copy()
        if transform is not None and not np.allclose(transform, np.eye(4)):
            mesh.apply_transform(transform)

        verts = np.asarray(mesh.vertices, dtype=np.float32)
        faces = np.asarray(mesh.faces, dtype=np.int64)
        norms = np.asarray(mesh.vertex_normals, dtype=np.float32)

        if hasattr(mesh.visual, "uv") and mesh.visual.uv is not None and len(mesh.visual.uv) == len(verts):
            uvs = np.asarray(mesh.visual.uv, dtype=np.float32)
        else:
            # Synthesize deterministic planar UVs if missing
            bounds = verts.max(axis=0) - verts.min(axis=0)
            span = np.where(bounds > 1e-6, bounds, 1.0)
            uvs = np.column_stack([
                (verts[:, 0] - verts[:, 0].min()) / span[0],
                (verts[:, 1] - verts[:, 1].min()) / span[1],
            ]).astype(np.float32)

        tex, bcf = _extract_material_texture(mesh)
        submeshes.append(
            SubMeshData(
                name=str(node_name),
                vertices=verts,
                faces=faces,
                normals=norms,
                uvs=uvs,
                texture=tex,
                base_color_factor=bcf,
            )
        )

    return submeshes


def _maybe_run_external_tools(
    optimized_glb: Path,
    atlas_png: Optional[Path],
    output_dir: Path,
    enable_external: bool,
) -> Dict[str, Any]:
    """
    Detect optional `gltfpack` and `toktx` on PATH. If present and enabled,
    produce companion compressed outputs while keeping pure-Python `optimized.glb` intact.
    """
    gltfpack_bin = shutil.which("gltfpack")
    toktx_bin = shutil.which("toktx")
    info: Dict[str, Any] = {
        "gltfpack_available": gltfpack_bin is not None,
        "toktx_available": toktx_bin is not None,
        "used_gltfpack": False,
        "used_toktx": False,
        "gltfpack_output": None,
        "toktx_output": None,
    }

    if not enable_external:
        return info

    if gltfpack_bin is not None:
        meshopt_glb = output_dir / "optimized_meshopt.glb"
        res = subprocess.run(
            [gltfpack_bin, "-i", str(optimized_glb), "-o", str(meshopt_glb), "-cc"],
            capture_output=True,
            text=True,
        )
        if res.returncode == 0 and meshopt_glb.exists():
            info["used_gltfpack"] = True
            info["gltfpack_output"] = str(meshopt_glb)

    if toktx_bin is not None and atlas_png is not None and atlas_png.exists():
        atlas_ktx2 = output_dir / "atlas_albedo.ktx2"
        res = subprocess.run(
            [
                toktx_bin,
                "--t2",
                "--bcmp",
                "--genmipmap",
                "--assign_oetf",
                "srgb",
                str(atlas_ktx2),
                str(atlas_png),
            ],
            capture_output=True,
            text=True,
        )
        if res.returncode == 0 and atlas_ktx2.exists():
            info["used_toktx"] = True
            info["toktx_output"] = str(atlas_ktx2)

    return info


# Material-preserving direct glTF path. Keep glTF JSON and all referenced
# attributes (including tangents), rather than reconstructing diffuse-only
# materials from trimesh visual objects.
_COMPONENT = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
_COMPONENTS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def _local_resource(uri: str, parent: Path) -> bytes:
    if uri.startswith("data:"):
        head, body = uri.split(",", 1)
        return base64.b64decode(body) if ";base64" in head else unquote_to_bytes(body)
    if urlsplit(uri).scheme or urlsplit(uri).netloc:
        raise ValueError("Remote resource URI is not supported; supply local glTF resources.")
    return (parent / unquote(uri)).read_bytes()


def _load_gltf_document(path: Path):
    """Read GLB or local glTF; capture a byte-exact payload for each view."""
    bin_chunk = b""
    if path.suffix.lower() == ".glb":
        raw = path.read_bytes()
        magic, version, size = struct.unpack_from("<4sII", raw)
        if magic != b"glTF" or version != 2 or size != len(raw):
            raise ValueError("Expected valid glTF 2.0 GLB")
        doc = None
        pos = 12
        while pos < size:
            length, kind = struct.unpack_from("<I4s", raw, pos)
            pos += 8
            if pos + length > size:
                raise ValueError("Invalid GLB chunk size")
            payload = raw[pos:pos + length]
            pos += length
            if kind == b"JSON":
                doc = json.loads(payload)
            elif kind == b"BIN\0":
                bin_chunk = payload
            else:
                raise ValueError("Unknown GLB chunk; refusing a potentially lossy rewrite")
        if doc is None:
            raise ValueError("Missing glTF JSON chunk")
    else:
        doc = json.loads(path.read_text(encoding="utf-8"))
    # Material extensions and texture transforms reference textures, not raw
    # byte offsets. Reject other extensions rather than rewriting unknown
    # compressed/packed geometry or external references.
    unsupported = [x for x in set(doc.get("extensionsUsed", [])) | set(doc.get("extensionsRequired", []))
                   if not x.startswith("KHR_materials_") and x != "KHR_texture_transform"]
    if unsupported:
        raise ValueError(f"Unsupported glTF extensions for safe optimization: {sorted(unsupported)}")
    buffers = []
    for i, buf in enumerate(doc.get("buffers", [])):
        data = _local_resource(buf["uri"], path.parent) if "uri" in buf else bin_chunk
        if len(data) < buf["byteLength"]:
            raise ValueError(f"Truncated glTF buffer {i}")
        buffers.append(data)
    views = []
    for view in doc.setdefault("bufferViews", []):
        start = view.get("byteOffset", 0)
        payload = buffers[view["buffer"]][start:start + view["byteLength"]]
        if len(payload) != view["byteLength"] or view.get("extensions"):
            raise ValueError("Invalid or extension-specific bufferView; refusing lossy rewrite")
        views.append(payload)
    # Embed local external images, retaining their exact bytes and MIME type.
    for img in doc.get("images", []):
        if "uri" in img:
            uri = img.pop("uri")
            data = _local_resource(uri, path.parent)
            with Image.open(io.BytesIO(data)) as im:
                mime = Image.MIME.get(im.format)
            if not mime:
                raise ValueError(f"Unsupported image format: {uri}")
            img["mimeType"] = mime
            img["bufferView"] = len(views)
            views.append(data)
            doc["bufferViews"].append({"buffer": 0, "byteLength": len(data)})
    return doc, views


def _write_gltf_document(path: Path, doc: dict, views: list[bytes]) -> None:
    blob = bytearray()
    for view, payload in zip(doc["bufferViews"], views):
        blob.extend(b"\0" * (-len(blob) % 4))
        view.update(buffer=0, byteOffset=len(blob), byteLength=len(payload))
        blob.extend(payload)
    doc["buffers"] = [{"byteLength": len(blob)}]
    blob.extend(b"\0" * (-len(blob) % 4))
    js = json.dumps(doc, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    js += b" " * (-len(js) % 4)
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(js) + 8 + len(blob))
                     + struct.pack("<I4s", len(js), b"JSON") + js
                     + struct.pack("<I4s", len(blob), b"BIN\0") + blob)


def _optimize_preserving_materials(input_path: Path, output_dir: Path, cache_size: int,
                                   max_tex_size: int, use_external_tools: bool) -> dict:
    doc, views = _load_gltf_document(input_path)
    accessors = doc.setdefault("accessors", [])
    primitives = [p for m in doc.get("meshes", []) for p in m.get("primitives", [])]
    if not primitives:
        raise ValueError(f"No meshes found in {input_path}")
    use_counts = collections.Counter()
    for p in primitives:
        use_counts.update(p.get("attributes", {}).values())
        if "indices" in p:
            use_counts.update([p["indices"]])
        for target in p.get("targets", []):
            use_counts.update(target.values())
    for skin in doc.get("skins", []):
        if "inverseBindMatrices" in skin:
            use_counts.update([skin["inverseBindMatrices"]])
    for anim in doc.get("animations", []):
        for sampler in anim.get("samplers", []):
            use_counts.update([sampler["input"], sampler["output"]])
    view_count = collections.Counter(a["bufferView"] for a in accessors if "bufferView" in a)
    for a in accessors:
        for sub in a.get("sparse", {}).values():
            if isinstance(sub, dict) and "bufferView" in sub:
                view_count.update([sub["bufferView"]])
    view_count.update(img["bufferView"] for img in doc.get("images", []) if "bufferView" in img)

    def read_accessor(idx):
        acc = accessors[idx]
        if "sparse" in acc or "bufferView" not in acc or acc["type"] not in _COMPONENTS:
            raise ValueError("Sparse or unsupported accessor")
        dtype = np.dtype(_COMPONENT[acc["componentType"]])
        n = _COMPONENTS[acc["type"]]
        view = doc["bufferViews"][acc["bufferView"]]
        stride = view.get("byteStride", n * dtype.itemsize)
        return np.ndarray((acc["count"], n), dtype=dtype, buffer=views[acc["bufferView"]],
                          offset=acc.get("byteOffset", 0), strides=(stride, dtype.itemsize)).copy()

    def write_accessor(idx, array, vertex):
        old = accessors[idx]
        acc = dict(old)
        raw = np.ascontiguousarray(array)
        step = raw.dtype.itemsize * raw.shape[1]
        stride = align_up(step, 4) if vertex else step
        if stride != step:
            packed = np.zeros((len(raw), stride), dtype=np.uint8)
            packed[:, :step] = raw.view(np.uint8).reshape(len(raw), step)
            payload = packed.tobytes()
        else:
            payload = raw.tobytes()
        view_idx = old["bufferView"]
        view = {"buffer": 0, "byteLength": len(payload), "target": 34962 if vertex else 34963}
        if vertex and stride != step:
            view["byteStride"] = stride
        # Update independent storage in place. Shared/interleaved storage
        # receives a fresh accessor, so other primitives/animations stay valid.
        if use_counts[idx] == 1 and view_count[view_idx] == 1:
            views[view_idx] = payload
            doc["bufferViews"][view_idx] = view
        else:
            view_idx = len(views)
            views.append(payload)
            doc["bufferViews"].append(view)
            idx = len(accessors)
            accessors.append(acc)
        acc.update(bufferView=view_idx, byteOffset=0, count=len(raw))
        if "min" in acc:
            acc["min"] = raw.min(axis=0).tolist()
        if "max" in acc:
            acc["max"] = raw.max(axis=0).tolist()
        accessors[idx] = acc
        return idx

    totals = dict(vertices_before=0, vertices_after=0, triangles_before=0, triangles_after=0)
    moves = []
    skipped = []
    misses0 = misses1 = used0 = used1 = measured_tris = 0
    for number, p in enumerate(primitives):
        attrs = p.get("attributes", {})
        if "POSITION" not in attrs:
            skipped.append({"primitive": number, "reason": "missing POSITION"})
            continue
        nv = accessors[attrs["POSITION"]]["count"]
        ni = accessors[p["indices"]]["count"] if "indices" in p else nv
        nt = ni // 3 if p.get("mode", 4) == 4 else 0
        totals["vertices_before"] += nv
        totals["triangles_before"] += nt
        totals["triangles_after"] += nt
        mat = doc.get("materials", [])[p["material"]] if "material" in p else {}
        reason = None
        if p.get("mode", 4) != 4 or "indices" not in p or p.get("targets"):
            reason = "non-indexed/non-triangle or morph target (preserved)"
        elif mat.get("alphaMode") == "BLEND":
            reason = "alpha-blended triangle order is significant (preserved)"
        if reason:
            totals["vertices_after"] += nv
            skipped.append({"primitive": number, "reason": reason})
            continue
        try:
            arrays = {name: read_accessor(idx) for name, idx in attrs.items()}
            old_index = read_accessor(p["indices"])
            faces0 = old_index.astype(np.int64).reshape(-1, 3)
            if any(len(a) != nv for a in arrays.values()) or not len(faces0) or np.any(faces0 < 0) or np.any(faces0 >= nv):
                raise ValueError("invalid primitive attribute or index bounds")
            if len({*attrs.values(), p["indices"]}) != len(attrs) + 1:
                raise ValueError("aliased vertex accessors")
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            totals["vertices_after"] += nv
            skipped.append({"primitive": number, "reason": str(exc)})
            continue
        # Exact attribute-wise dedup, including TANGENT, COLOR, JOINTS,
        # WEIGHTS and every UV set. No tolerance welding or triangle removal.
        keys = np.ascontiguousarray(np.hstack([np.ascontiguousarray(a).view(np.uint8).reshape(nv, -1) for a in arrays.values()]))
        _, kept, inv = np.unique(keys.view(np.dtype((np.void, keys.shape[1]))).ravel(), return_index=True, return_inverse=True)
        faces = inv[faces0]
        # Forsyth assumes nondegenerate triangle topology; protect an input
        # with degenerate faces or one newly welded to a degenerate face.
        if np.any((faces[:,0] == faces[:,1]) | (faces[:,1] == faces[:,2]) | (faces[:,2] == faces[:,0])):
            totals["vertices_after"] += nv
            skipped.append({"primitive": number, "reason": "degenerate faces (preserved)"})
            continue
        optimized = forsyth_optimize(faces, len(kept))
        # Never make the configured cache metric worse.
        if compute_acmr(optimized, cache_size)[2] > compute_acmr(faces0, cache_size)[2]:
            optimized = faces
        flat = optimized.ravel()
        _, order_pos = np.unique(flat, return_index=True)
        order = flat[np.sort(order_pos)]
        remap = np.full(len(kept), -1, dtype=np.int64)
        remap[order] = np.arange(len(order))
        out_faces = remap[optimized]
        vertex_rows = kept[order]
        for name, idx in list(attrs.items()):
            attrs[name] = write_accessor(idx, arrays[name][vertex_rows], True)
        p["indices"] = write_accessor(p["indices"], out_faces.astype(old_index.dtype).reshape(-1, 1), False)
        misses0 += compute_acmr(faces0, cache_size)[2]
        misses1 += compute_acmr(out_faces, cache_size)[2]
        used0 += len(np.unique(faces0))
        used1 += len(vertex_rows)
        measured_tris += len(faces0)
        totals["vertices_after"] += len(vertex_rows)
        moves.append(number)

    images = []
    for image_id, img in enumerate(doc.get("images", [])):
        vi = img["bufferView"]
        with Image.open(io.BytesIO(views[vi])) as im:
            before = im.size
            after = before
            if max(before) > max_tex_size:
                factor = max_tex_size / max(before)
                after = tuple(max(1, round(d * factor)) for d in before)
                # Preserve color/data channels; don't mix maps or replace
                # scalar factors. Only explicitly size-limited images change.
                scaled = im.convert("RGBA") if im.mode == "P" else im
                scaled = scaled.resize(after, Image.Resampling.LANCZOS)
                stream = io.BytesIO()
                scaled.save(stream, format="PNG")
                payload = stream.getvalue()
                if view_count[vi] > 1:
                    vi = len(views)
                    views.append(payload)
                    doc["bufferViews"].append({"buffer": 0, "byteLength": len(payload)})
                    img["bufferView"] = vi
                else:
                    views[vi] = payload
                img["mimeType"] = "image/png"
            images.append({"image": image_id, "before": list(before), "after": list(after), "resized": before != after})
    output = output_dir / "optimized.glb"
    _write_gltf_document(output, doc, views)
    a0 = misses0 / max(1, measured_tris)
    a1 = misses1 / max(1, measured_tris)
    manifest = dict(input_path=str(input_path), output_glb=str(output), cache_size=cache_size,
                    acmr_before=round(a0,4), acmr_after=round(a1,4),
                    acmr_improvement_pct=round(100*(a0-a1)/a0,2) if a0 else 0,
                    atvr_before=round(misses0/max(1,used0),4), atvr_after=round(misses1/max(1,used1),4),
                    vertex_fetch_monotonic=not skipped, **totals,
                    draw_calls_before=len(primitives), draw_calls_after=len(primitives),
                    bytes_before=input_path.stat().st_size, bytes_after=output.stat().st_size,
                    atlas={"merged":False}, material_preservation={"mode":"direct_gltf", "materials":len(doc.get("materials", [])),
                    "textures":len(doc.get("textures", [])), "images":images},
                    optimized_primitives=len(moves), skipped_primitives=skipped, measured_triangles=measured_tris)
    ext = _maybe_run_external_tools(output, None, output_dir, use_external_tools)
    manifest["external_tools"] = ext
    (output_dir / "opt_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    return manifest


def _validate_diffuse_merge(input_path: Path) -> dict:
    """Only merge equivalent opaque diffuse materials; otherwise refuse."""
    doc, _ = _load_gltf_document(input_path)
    if doc.get("skins") or doc.get("animations") or doc.get("extensionsUsed") or doc.get("samplers"):
        raise ValueError("Diffuse atlas merge cannot preserve skins, animation, extensions or custom samplers. Omit --merge-materials.")
    if any(set(p.get("attributes", {})) - {"POSITION", "NORMAL", "TEXCOORD_0"} or p.get("targets") or p.get("mode",4)!=4
           for m in doc.get("meshes",[]) for p in m.get("primitives",[])):
        raise ValueError("Diffuse atlas merge cannot preserve extra attributes or morph targets. Omit --merge-materials.")
    common = None
    for mat in doc.get("materials", []):
        pbr = mat.get("pbrMetallicRoughness", {})
        tex = pbr.get("baseColorTexture", {})
        if (set(mat) - {"name", "pbrMetallicRoughness", "doubleSided", "alphaMode", "extras"} or
            set(pbr) - {"baseColorTexture","baseColorFactor","metallicFactor","roughnessFactor"} or
            set(tex) - {"index"} or mat.get("alphaMode","OPAQUE") != "OPAQUE"):
            raise ValueError("Diffuse atlas merge would discard material channels or render settings. Omit --merge-materials.")
        settings = dict(metallicFactor=pbr.get("metallicFactor",1.0), roughnessFactor=pbr.get("roughnessFactor",1.0),
                        doubleSided=mat.get("doubleSided",False))
        if list(pbr.get("baseColorFactor",[1,1,1,1])) != [1,1,1,1] or not tex or (common is not None and common != settings):
            raise ValueError("Diffuse atlas merge requires equivalent opaque textured materials. Omit --merge-materials.")
        common = settings
    if not common or any("material" not in p for m in doc.get("meshes",[]) for p in m.get("primitives",[])):
        raise ValueError("Diffuse atlas merge requires explicit equivalent materials. Omit --merge-materials.")
    return common


def optimize_glb(
    input_path: Path,
    output_dir: Path,
    cache_size: int = 16,
    max_tex_size: int = 1024,
    merge_materials: bool = False,
    gutter_px: int = 4,
    use_external_tools: bool = True,
) -> Dict[str, Any]:
    """Run the full 3D glTF/GLB optimization pipeline and write outputs + manifest."""
    output_dir.mkdir(parents=True, exist_ok=True)
    if max_tex_size < 1:
        raise ValueError("max_tex_size must be positive")
    if not merge_materials:
        return _optimize_preserving_materials(input_path, output_dir, cache_size, max_tex_size, use_external_tools)
    merge_settings = _validate_diffuse_merge(input_path)
    bytes_before = input_path.stat().st_size

    submeshes = extract_submeshes_from_glb(input_path)
    if not submeshes:
        raise ValueError(f"No triangle meshes found in {input_path}")
    if any(np.any(sm.uvs < -1e-6) or np.any(sm.uvs > 1.0 + 1e-6) for sm in submeshes):
        raise ValueError("Diffuse atlas merge cannot preserve repeating UVs. Omit --merge-materials.")


    draw_calls_before = len(submeshes)
    verts_before = sum(len(sm.vertices) for sm in submeshes)
    tris_before = sum(len(sm.faces) for sm in submeshes)

    # Measure exact weighted ACMR & ATVR before optimization across all submeshes
    total_misses_before = 0
    total_used_verts_before = 0
    for sm in submeshes:
        _, _, misses = compute_acmr(sm.faces, cache_size=cache_size)
        total_misses_before += misses
        total_used_verts_before += len(np.unique(sm.faces))
    acmr_before = total_misses_before / float(max(1, tris_before))
    atvr_before = total_misses_before / float(max(1, total_used_verts_before))

    atlas_meta: Dict[str, Any] = {"merged": False}
    atlas_png_path: Optional[Path] = None
    out_scene = trimesh.Scene()

    total_misses_after = 0
    total_used_verts_after = 0
    verts_after = 0
    tris_after = 0
    all_monotonic = True

    if merge_materials and len(submeshes) >= 1:
        textures = [sm.texture for sm in submeshes]
        atlas_img, inner_boxes, atlas_meta = pack_textures_to_pot_atlas(
            textures,
            max_tex_size=max_tex_size,
            gutter_px=gutter_px,
        )
        atlas_png_path = output_dir / "atlas_albedo.png"
        atlas_img.save(atlas_png_path, format="PNG")
        atlas_meta["atlas_path"] = str(atlas_png_path)

        # Combine geometry into one merged mesh with remapped UVs
        all_v: List[np.ndarray] = []
        all_n: List[np.ndarray] = []
        all_uv: List[np.ndarray] = []
        all_f: List[np.ndarray] = []
        v_offset = 0

        for sm, box in zip(submeshes, inner_boxes):
            remapped_uv = remap_uvs_to_atlas(sm.uvs, box, atlas_img.width, atlas_img.height)
            all_v.append(sm.vertices)
            all_n.append(sm.normals)
            all_uv.append(remapped_uv)
            all_f.append(sm.faces + v_offset)
            v_offset += len(sm.vertices)

        merged_v = np.vstack(all_v)
        merged_n = np.vstack(all_n)
        merged_uv = np.vstack(all_uv)
        merged_f = np.vstack(all_f)

        # Deduplicate -> Forsyth vertex cache opt -> Vertex fetch opt
        merged_v, merged_f, merged_n, merged_uv = deduplicate_vertices(
            merged_v, merged_f, merged_n, merged_uv
        )
        merged_f = forsyth_optimize(merged_f, len(merged_v))
        merged_f, merged_v, merged_n, merged_uv, is_mono = optimize_vertex_fetch(
            merged_f, merged_v, merged_n, merged_uv
        )
        all_monotonic = all_monotonic and is_mono

        _, _, misses = compute_acmr(merged_f, cache_size=cache_size)
        total_misses_after = misses
        total_used_verts_after = len(np.unique(merged_f))
        verts_after = len(merged_v)
        tris_after = len(merged_f)

        material = trimesh.visual.material.PBRMaterial(
            name="merged_atlas_material",
            baseColorTexture=atlas_img,
            baseColorFactor=[1.0, 1.0, 1.0, 1.0],
            **merge_settings,
        )
        visual = trimesh.visual.TextureVisuals(uv=merged_uv, material=material)
        merged_mesh = trimesh.Trimesh(
            vertices=merged_v,
            faces=merged_f,
            vertex_normals=merged_n,
            visual=visual,
            process=False,
        )
        out_scene.add_geometry(merged_mesh, node_name="optimized_merged_mesh", geom_name="optimized_merged_mesh")
        draw_calls_after = 1
    acmr_after = total_misses_after / float(max(1, tris_after))
    atvr_after = total_misses_after / float(max(1, total_used_verts_after))
    acmr_improvement_pct = (
        ((acmr_before - acmr_after) / acmr_before) * 100.0 if acmr_before > 0 else 0.0
    )

    output_glb = output_dir / "optimized.glb"
    glb_bytes = out_scene.export(file_type="glb")
    output_glb.write_bytes(glb_bytes)
    bytes_after = output_glb.stat().st_size

    ext_info = _maybe_run_external_tools(
        optimized_glb=output_glb,
        atlas_png=atlas_png_path,
        output_dir=output_dir,
        enable_external=use_external_tools,
    )

    manifest: Dict[str, Any] = {
        "input_path": str(input_path),
        "output_glb": str(output_glb),
        "cache_size": cache_size,
        "acmr_before": round(acmr_before, 4),
        "acmr_after": round(acmr_after, 4),
        "acmr_improvement_pct": round(acmr_improvement_pct, 2),
        "atvr_before": round(atvr_before, 4),
        "atvr_after": round(atvr_after, 4),
        "vertex_fetch_monotonic": all_monotonic,
        "vertices_before": int(verts_before),
        "vertices_after": int(verts_after),
        "triangles_before": int(tris_before),
        "triangles_after": int(tris_after),
        "draw_calls_before": int(draw_calls_before),
        "draw_calls_after": int(draw_calls_after),
        "bytes_before": int(bytes_before),
        "bytes_after": int(bytes_after),
        "atlas": atlas_meta,
        "external_tools": ext_info,
    }

    manifest_path = output_dir / "opt_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


# ---------------------------------------------------------------------------
# 7. Self-Test: Synthesize Multi-Material Scrambled GLB & Verify All Invariants
# ---------------------------------------------------------------------------
def _make_procedural_texture(width: int, height: int, pattern: str) -> Image.Image:
    """Create distinct colorful procedural RGBA textures for self-test verification."""
    yy, xx = np.mgrid[0:height, 0:width]
    u = xx / float(max(1, width - 1))
    v = yy / float(max(1, height - 1))
    img = np.zeros((height, width, 4), dtype=np.uint8)
    if pattern == "checker":
        chk = ((xx // 16 + yy // 16) % 2 == 0)
        img[:, :, 0] = np.where(chk, 220, 45)
        img[:, :, 1] = np.where(chk, 70, 150)
        img[:, :, 2] = np.where(chk, 50, 210)
    elif pattern == "stripes":
        wave = (0.5 + 0.5 * np.sin(u * math.pi * 12.0 + v * math.pi * 4.0))
        img[:, :, 0] = (40 + 180 * wave).astype(np.uint8)
        img[:, :, 1] = (180 - 90 * v).astype(np.uint8)
        img[:, :, 2] = (70 + 140 * (1.0 - wave)).astype(np.uint8)
    else:
        radial = np.sqrt((u - 0.5) ** 2 + (v - 0.5) ** 2)
        rings = 0.5 + 0.5 * np.cos(radial * math.pi * 14.0)
        img[:, :, 0] = (60 + 170 * rings).astype(np.uint8)
        img[:, :, 1] = (50 + 180 * u).astype(np.uint8)
        img[:, :, 2] = (190 - 110 * rings).astype(np.uint8)
    img[:, :, 3] = 255
    return Image.fromarray(img, mode="RGBA")


def _make_uv_sphere(radius: float, lat_steps: int, lon_steps: int, center: Tuple[float, float, float]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate an indexed UV sphere with explicit UV coordinates."""
    verts = []
    uvs = []
    for i in range(lat_steps + 1):
        v = i / float(lat_steps)
        theta = v * math.pi
        sin_t = math.sin(theta)
        cos_t = math.cos(theta)
        for j in range(lon_steps + 1):
            u = j / float(lon_steps)
            phi = u * 2.0 * math.pi
            x = center[0] + radius * sin_t * math.cos(phi)
            y = center[1] + radius * cos_t
            z = center[2] + radius * sin_t * math.sin(phi)
            verts.append([x, y, z])
            uvs.append([u, 1.0 - v])

    faces = []
    stride = lon_steps + 1
    for i in range(lat_steps):
        for j in range(lon_steps):
            a = i * stride + j
            b = (i + 1) * stride + j
            c = (i + 1) * stride + (j + 1)
            d = i * stride + (j + 1)
            if i != 0:
                faces.append([a, b, d])
            if i != lat_steps - 1:
                faces.append([b, c, d])
    return np.asarray(verts, dtype=np.float32), np.asarray(faces, dtype=np.int64), np.asarray(uvs, dtype=np.float32)


def _make_uv_grid(size: float, segs: int, center: Tuple[float, float, float]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a tessellated 3D wave surface grid with UVs."""
    verts = []
    uvs = []
    for i in range(segs + 1):
        v = i / float(segs)
        for j in range(segs + 1):
            u = j / float(segs)
            x = center[0] + (u - 0.5) * size
            z = center[2] + (v - 0.5) * size
            y = center[1] + 0.15 * math.sin(u * math.pi * 2.0) * math.cos(v * math.pi * 2.0)
            verts.append([x, y, z])
            uvs.append([u, v])
    faces = []
    stride = segs + 1
    for i in range(segs):
        for j in range(segs):
            a = i * stride + j
            b = (i + 1) * stride + j
            c = (i + 1) * stride + (j + 1)
            d = i * stride + (j + 1)
            faces.append([a, b, d])
            faces.append([b, c, d])
    return np.asarray(verts, dtype=np.float32), np.asarray(faces, dtype=np.int64), np.asarray(uvs, dtype=np.float32)


def _make_uv_cylinder(radius: float, height: float, rad_segs: int, h_segs: int, center: Tuple[float, float, float]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate an open tessellated UV cylinder."""
    verts = []
    uvs = []
    for i in range(h_segs + 1):
        v = i / float(h_segs)
        y = center[1] + (v - 0.5) * height
        for j in range(rad_segs + 1):
            u = j / float(rad_segs)
            phi = u * 2.0 * math.pi
            x = center[0] + radius * math.cos(phi)
            z = center[2] + radius * math.sin(phi)
            verts.append([x, y, z])
            uvs.append([u, v])
    faces = []
    stride = rad_segs + 1
    for i in range(h_segs):
        for j in range(rad_segs):
            a = i * stride + j
            b = (i + 1) * stride + j
            c = (i + 1) * stride + (j + 1)
            d = i * stride + (j + 1)
            faces.append([a, d, b])
            faces.append([b, d, c])
    return np.asarray(verts, dtype=np.float32), np.asarray(faces, dtype=np.int64), np.asarray(uvs, dtype=np.float32)


def run_self_test() -> int:
    """
    Synthesize a 3-material GLB with scrambled triangle indices (poor initial ACMR),
    run `optimize --merge-materials`, and verify all optimization invariants.
    """
    rng = np.random.default_rng(42)

    with tempfile.TemporaryDirectory(prefix="gltf_opt_selftest_") as tmp:
        tmp_dir = Path(tmp)
        input_glb = tmp_dir / "synthetic_multi_mat.glb"
        out_dir = tmp_dir / "optimized_out"

        specs = [
            ("sphere_part", _make_uv_sphere(0.8, 20, 24, (-1.8, 0.8, 0.0)), _make_procedural_texture(256, 256, "checker")),
            ("terrain_part", _make_uv_grid(1.8, 16, (0.0, 0.0, 0.0)), _make_procedural_texture(300, 200, "stripes")),
            ("pillar_part", _make_uv_cylinder(0.6, 1.6, 24, 14, (1.8, 0.8, 0.0)), _make_procedural_texture(192, 192, "rings")),
        ]

        scene = trimesh.Scene()
        for name, (v, f, uv), tex in specs:
            # Intentionally scramble triangle order AND vertex order so initial ACMR is poor
            scrambled_f = f[rng.permutation(len(f))]
            v_perm = rng.permutation(len(v))
            inv_perm = np.empty_like(v_perm)
            inv_perm[v_perm] = np.arange(len(v_perm))
            v_s = v[v_perm]
            uv_s = uv[v_perm]
            f_s = inv_perm[scrambled_f]

            mat = trimesh.visual.material.PBRMaterial(
                name=f"{name}_mat",
                baseColorTexture=tex,
                baseColorFactor=[1.0, 1.0, 1.0, 1.0],
                metallicFactor=0.0,
                roughnessFactor=0.8,
            )
            mesh = trimesh.Trimesh(
                vertices=v_s,
                faces=f_s,
                visual=trimesh.visual.TextureVisuals(uv=uv_s, material=mat),
                process=False,
            )
            scene.add_geometry(mesh, node_name=name, geom_name=name)

        input_glb.write_bytes(scene.export(file_type="glb"))

        # Run full pipeline with --merge-materials
        manifest = optimize_glb(
            input_path=input_glb,
            output_dir=out_dir,
            cache_size=16,
            max_tex_size=1024,
            merge_materials=True,
            gutter_px=4,
            use_external_tools=False,
        )

        # Reload optimized.glb via trimesh and validate
        opt_glb_path = Path(manifest["output_glb"])
        assert opt_glb_path.exists(), "optimized.glb was not created"
        reloaded = trimesh.load(str(opt_glb_path), force="scene")
        reloaded_geoms = [g for g in reloaded.geometry.values() if isinstance(g, trimesh.Trimesh)]

        assert len(reloaded_geoms) == 1, f"Expected 1 merged geometry, got {len(reloaded_geoms)}"
        reloaded_mesh = reloaded_geoms[0]
        assert len(reloaded_mesh.faces) == manifest["triangles_after"], "Reloaded triangle count mismatch"
        assert hasattr(reloaded_mesh.visual, "uv") and reloaded_mesh.visual.uv is not None, "Missing UVs on reloaded GLB"
        uv_arr = np.asarray(reloaded_mesh.visual.uv)
        assert uv_arr.min() >= -1e-4 and uv_arr.max() <= 1.0 + 1e-4, f"UVs out of [0,1]: {uv_arr.min()}..{uv_arr.max()}"

        # Verify reloaded ACMR directly from the exported GLB
        reloaded_acmr, _, _ = compute_acmr(reloaded_mesh.faces, cache_size=16)

        assert manifest["draw_calls_before"] == 3, f"Expected 3 draw calls before, got {manifest['draw_calls_before']}"
        assert manifest["draw_calls_after"] == 1, f"Expected 1 draw call after, got {manifest['draw_calls_after']}"
        assert manifest["acmr_after"] < manifest["acmr_before"], (
            f"ACMR did not improve: before={manifest['acmr_before']} after={manifest['acmr_after']}"
        )
        assert abs(reloaded_acmr - manifest["acmr_after"]) < 1e-3, (
            f"Reloaded GLB ACMR ({reloaded_acmr:.4f}) differs from manifest ({manifest['acmr_after']:.4f})"
        )
        assert manifest["vertex_fetch_monotonic"] is True, "Vertex fetch order is not strictly monotonic"

        atlas = manifest["atlas"]
        assert atlas["merged"] is True, "Atlas was not merged"
        assert atlas["is_pot"] is True, f"Atlas dimensions not POT: {atlas['width']}x{atlas['height']}"
        assert atlas["is_4x4_aligned"] is True, f"Atlas not 4x4 aligned: {atlas['width']}x{atlas['height']}"
        assert atlas["tiles_packed"] == 3, f"Expected 3 packed tiles, got {atlas['tiles_packed']}"

        # Non-merging optimization must preserve the complete glTF
        # material and image relationships, not synthesize a diffuse PBR
        # material. Include non-default factors, samplers, texture infos,
        # tangent attributes, alpha mode and an occlusion channel.
        pbr_source = tmp_dir / "pbr_material_channels.glb"
        doc, views = _load_gltf_document(input_glb)
        m = doc["materials"][0]
        t = dict(m["pbrMetallicRoughness"]["baseColorTexture"])
        m["pbrMetallicRoughness"].update(baseColorFactor=[.8,.6,.4,.7],
            metallicFactor=.65, roughnessFactor=.25, metallicRoughnessTexture=dict(t))
        m.update(emissiveFactor=[.4,.2,.1], emissiveTexture=dict(t),
                 normalTexture={**t, "scale": .65}, occlusionTexture={**t, "strength": .3},
                 alphaMode="MASK", alphaCutoff=.4, doubleSided=True)
        doc["samplers"] = [{"wrapS":33071,"wrapT":33071}]
        doc["textures"][t["index"]]["sampler"] = 0
        prim = doc["meshes"][0]["primitives"][0]
        n = doc["accessors"][prim["attributes"]["POSITION"]]["count"]
        tangent = np.tile(np.array([1,0,0,1],dtype="<f4"),(n,1))
        tangent[:,3] = np.where(np.arange(n)%2==0,1,-1)
        view_id = len(views)
        views.append(tangent.tobytes())
        doc["bufferViews"].append({"buffer":0,"byteLength":tangent.nbytes,"target":34962})
        prim["attributes"]["TANGENT"] = len(doc["accessors"])
        doc["accessors"].append({"bufferView":view_id,"componentType":5126,"count":n,"type":"VEC4"})
        _write_gltf_document(pbr_source, doc, views)
        safe = optimize_glb(pbr_source, tmp_dir/"safe", max_tex_size=1024, use_external_tools=False)
        a,av = _load_gltf_document(pbr_source)
        b,bv = _load_gltf_document(Path(safe["output_glb"]))
        assert all(a[k] == b[k] for k in ("materials","textures","samplers")), "PBR material semantics changed"
        for x,y in zip(a["images"],b["images"]):
            assert av[x["bufferView"]] == bv[y["bufferView"]], "Unresized texture payload changed"
        assert "TANGENT" in b["meshes"][0]["primitives"][0]["attributes"]
        assert safe["triangles_before"] == safe["triangles_after"] and safe["optimized_primitives"] == 3
        assert safe["acmr_after"] <= safe["acmr_before"]
        try:
            optimize_glb(pbr_source, tmp_dir/"unsafe_merge", merge_materials=True, use_external_tools=False)
        except ValueError as exc:
            assert "Omit --merge-materials" in str(exc)
        else:
            raise AssertionError("PBR diffuse atlas merge should have been rejected")

        manifest["reloaded_glb_verified"] = True
        manifest["reloaded_acmr_16"] = round(reloaded_acmr, 4)

        print("SELF-TEST PASSED")
        print(json.dumps(manifest, indent=2))
        return 0


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gltf_optimizer.py",
        description="Pure-Python 3D glTF/GLB GPU vertex-cache, vertex-fetch & 4x4 POT atlas optimizer.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    opt_p = sub.add_parser("optimize", help="Optimize a glTF/GLB file for GPU rendering & memory.")
    opt_p.add_argument("input", type=Path, help="Path to input .glb or .gltf file")
    opt_p.add_argument("--output-dir", type=Path, required=True, help="Directory for optimized.glb & opt_manifest.json")
    opt_p.add_argument("--cache-size", type=int, default=16, help="Hardware FIFO cache size for ACMR evaluation (default: 16)")
    opt_p.add_argument("--max-tex-size", type=int, default=1024, help="Maximum image/atlas dimension; default path preserves source aspect and all channels (default: 1024)")
    opt_p.add_argument("--merge-materials", action="store_true", help="Pack multi-material diffuse textures into 1 POT atlas (1 draw call)")
    opt_p.add_argument("--gutter-px", type=int, default=4, help="4x4-aligned gutter padding around each atlas tile in pixels (default: 4)")
    opt_p.add_argument("--pure-python", action="store_true", help="Skip optional external gltfpack/toktx delegation even if installed")

    sub.add_parser("self-test", help="Run synthetic 3-material GLB optimization verification suite.")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "self-test":
        return run_self_test()

    if args.command == "optimize":
        manifest = optimize_glb(
            input_path=args.input,
            output_dir=args.output_dir,
            cache_size=args.cache_size,
            max_tex_size=args.max_tex_size,
            merge_materials=args.merge_materials,
            gutter_px=args.gutter_px,
            use_external_tools=not args.pure_python,
        )
        print(json.dumps(manifest, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
