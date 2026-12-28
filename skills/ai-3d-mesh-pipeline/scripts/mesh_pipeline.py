#!/usr/bin/env python3
"""
AI 3D Mesh Post-Processing & Game-Ready Standardization Pipeline.

Cleans raw AI-generated 3D meshes (Tripo, Meshy, Hunyuan3D, Rodin) into
engine-ready assets for Godot 4, Unity, and Unreal Engine:
  - Inspects mesh topology, manifoldness, islands, pivot, scale, and UVs
  - Removes duplicate/degenerate faces and floating debris islands
  - Fills small holes and fixes outward face winding/normals (pure NumPy/SciPy, no networkx needed)
  - Converts coordinate axes (+Y up / -Z forward for Godot, Unity, Unreal)
  - Normalizes real-world metric scale and grounds bottom-center pivot to (0, 0, 0)
  - Decimates meshes via Quadric Error Metric (QEM) with a pure-NumPy/SciPy fallback
  - Exports clean glTF/GLB/OBJ/STL/PLY and LOD0/LOD1/LOD2 chains
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import sys
import struct
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

try:
    import trimesh
except ImportError as exc:
    sys.stderr.write(
        "ERROR: 'trimesh' is required. Install with: pip install --user trimesh fast-simplification\n"
    )
    raise SystemExit(1) from exc

try:
    import fast_simplification  # noqa: F401

    HAS_FAST_SIMPLIFICATION = True
except ImportError:
    HAS_FAST_SIMPLIFICATION = False


SUPPORTED_EXTS = {".glb", ".gltf", ".obj", ".stl", ".ply", ".off"}


# ---------------------------------------------------------------------------
# Loading & Exporting Helpers
# ---------------------------------------------------------------------------


def load_as_trimesh(path: Path) -> trimesh.Trimesh:
    """Load any supported 3D file, flattening Scenes with baked node transforms."""
    loaded = trimesh.load(str(path), force=None, process=False)
    if isinstance(loaded, trimesh.Trimesh):
        return loaded
    if isinstance(loaded, trimesh.Scene):
        geoms = loaded.dump(concatenate=False)
        meshes = [g for g in geoms if isinstance(g, trimesh.Trimesh) and len(g.faces) > 0]
        if not meshes:
            raise ValueError(f"No triangle geometry found in scene: {path}")
        if len(meshes) == 1:
            return meshes[0]
        return trimesh.util.concatenate(meshes)
    raise ValueError(f"Unsupported geometry type {type(loaded).__name__} in {path}")


def read_gltf_document(path: Path) -> Dict[str, Any]:
    """Read the JSON declarations without decoding mesh data or fetching image URIs."""
    if path.suffix.lower() == ".gltf":
        return json.loads(path.read_text(encoding="utf-8"))
    with path.open("rb") as stream:
        header = stream.read(12)
        if len(header) != 12:
            raise ValueError("Truncated GLB header")
        magic, version, length = struct.unpack("<4sII", header)
        if magic != b"glTF" or version != 2 or length != path.stat().st_size:
            raise ValueError("Invalid glTF 2.0 GLB header")
        chunk_header = stream.read(8)
        if len(chunk_header) != 8:
            raise ValueError("Missing GLB JSON chunk")
        size, kind = struct.unpack("<II", chunk_header)
        if kind != 0x4E4F534A or size > length - 20:
            raise ValueError("Invalid GLB JSON chunk")
        return json.loads(stream.read(size))


def gltf_inventory(path: Path) -> Dict[str, Any]:
    """Inventory declared primitives and their material bindings, not flattened loader visuals."""
    doc = read_gltf_document(path)
    materials = doc.get("materials", [])
    textures = doc.get("textures", [])
    images = doc.get("images", [])
    meshes = doc.get("meshes", [])
    nodes = doc.get("nodes", [])
    accessors = doc.get("accessors", [])
    warnings: List[str] = []
    used_materials, used_textures, used_images = set(), set(), set()
    uv_count = color_count = textured_count = primitive_count = morph_count = 0

    def valid_index(index: Any, values: list) -> bool:
        return type(index) is int and 0 <= index < len(values)

    def texture_infos(obj: Dict[str, Any], prefix: str = ""):
        # Core PBR slots and extension texture slots; extras are not bindings.
        for key, value in obj.items():
            if not isinstance(value, dict) or key == "extras":
                continue
            name = f"{prefix}.{key}" if prefix else key
            if key.endswith("Texture") and "index" in value:
                yield name, value
            elif key in ("pbrMetallicRoughness", "extensions") or prefix.startswith("extensions"):
                yield from texture_infos(value, name)

    for mi, mesh in enumerate(meshes):
        for pi, primitive in enumerate(mesh.get("primitives", [])):
            primitive_count += 1
            label = f"mesh[{mi}].primitive[{pi}]"
            attrs = primitive.get("attributes", {})
            uv_count += int(any(k.startswith("TEXCOORD_") for k in attrs))
            color_count += int("COLOR_0" in attrs)
            morph_count += int(bool(primitive.get("targets")))
            index = primitive.get("material")
            if index is None:
                continue
            if not valid_index(index, materials):
                warnings.append(f"{label}: invalid material index")
                continue
            used_materials.add(index)
            infos = list(texture_infos(materials[index]))
            textured_count += int(bool(infos))
            for slot, info in infos:
                coord = info.get("extensions", {}).get("KHR_texture_transform", {}).get(
                    "texCoord", info.get("texCoord", 0)
                )
                semantic = f"TEXCOORD_{coord}"
                if semantic not in attrs or not valid_index(attrs[semantic], accessors):
                    warnings.append(f"{label}: {slot} requires {semantic}")
                tid = info["index"]
                if not valid_index(tid, textures):
                    warnings.append(f"{label}: {slot} invalid texture index")
                    continue
                used_textures.add(tid)
                texture = textures[tid]
                sources = [texture.get("source")]
                sources.extend(v.get("source") for k, v in texture.get("extensions", {}).items()
                               if isinstance(v, dict) and k in ("KHR_texture_basisu", "EXT_texture_webp", "MSFT_texture_dds"))
                valid_sources = [v for v in sources if valid_index(v, images)]
                if not valid_sources:
                    warnings.append(f"{label}: {slot} has no valid image source")
                used_images.update(valid_sources)

    skin_count = len(doc.get("skins", []))
    animation_count = len(doc.get("animations", []))
    mesh_node_count = sum("mesh" in n for n in nodes)
    risks = []
    if len(meshes) > 1 or mesh_node_count > 1 or primitive_count > 1:
        risks.append("scene_flattening_can_destroy_authored_parts_or_material_assignments")
    if skin_count or any("skin" in n for n in nodes) or animation_count or morph_count:
        risks.append("static_mesh_processing_can_destroy_skin_animation_or_morph_targets")
    return {
        "scope": "all_declared_mesh_primitives_not_scene_instances",
        "mesh_count": len(meshes),
        "node_count": len(nodes),
        "mesh_node_count": mesh_node_count,
        "primitive_count": primitive_count,
        "material_count": len(materials),
        "used_material_count": len(used_materials),
        "texture_count": len(textures),
        "used_texture_count": len(used_textures),
        "image_count": len(images),
        "used_image_count": len(used_images),
        "uv_primitive_count": uv_count,
        "vertex_color_primitive_count": color_count,
        "textured_primitive_count": textured_count,
        "skin_count": skin_count,
        "animation_count": animation_count,
        "morph_primitive_count": morph_count,
        "binding_warnings": sorted(set(warnings)),
        "static_processing_risks": risks,
    }


def inspect_file(path: Path, up_axis: str = "y", mesh: Optional[trimesh.Trimesh] = None) -> Dict[str, Any]:
    """Report source-file appearance independently from geometry flattened for topology checks."""
    if mesh is None:
        mesh = load_as_trimesh(path)
    report = inspect_mesh(mesh, up_axis=up_axis)
    if path.suffix.lower() in (".gltf", ".glb"):
        inventory = gltf_inventory(path)
        report.update({
            "has_uvs": inventory["uv_primitive_count"] > 0,
            "has_vertex_colors": inventory["vertex_color_primitive_count"] > 0,
            "has_textures": inventory["textured_primitive_count"] > 0,
            "gltf_inventory": inventory,
        })
        report["game_readiness_issues"].extend(inventory["binding_warnings"])
        report["game_readiness_issues"].extend(inventory["static_processing_risks"])
    return report


def export_mesh(mesh: trimesh.Trimesh, out_path: Path) -> Path:
    """Export Trimesh to GLB/glTF/OBJ/STL/PLY, ensuring parent directories exist."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ext = out_path.suffix.lower().lstrip(".")
    if not ext:
        ext = "glb"
        out_path = out_path.with_suffix(".glb")
    mesh.export(str(out_path), file_type=ext)
    return out_path


# ---------------------------------------------------------------------------
# Pure-NumPy/SciPy Topology Diagnostics, Connected Components & Winding Repair
# ---------------------------------------------------------------------------


def compute_edge_stats(mesh: trimesh.Trimesh) -> Dict[str, int]:
    """Count boundary edges (1 adjacent face) and non-manifold edges (>2 adjacent faces)."""
    if len(mesh.faces) == 0:
        return {"unique_edges": 0, "boundary_edges": 0, "non_manifold_edges": 0}
    edges = np.sort(mesh.edges, axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return {
        "unique_edges": int(len(counts)),
        "boundary_edges": int(np.sum(counts == 1)),
        "non_manifold_edges": int(np.sum(counts > 2)),
    }


def split_connected_components_scipy(mesh: trimesh.Trimesh) -> List[trimesh.Trimesh]:
    """
    Split a mesh into vertex-connected components using scipy.sparse.csgraph.
    Works without networkx and preserves per-component geometry reliably.
    """
    n_verts = len(mesh.vertices)
    n_faces = len(mesh.faces)
    if n_verts == 0 or n_faces == 0:
        return []

    # Quantize 3D positions so UV/normal seam splits do not fragment one solid shell into false islands
    bounds = mesh.bounds
    diag = float(np.linalg.norm(bounds[1] - bounds[0]))
    eps = max(1e-6, diag * 1e-5)
    q = np.round(np.asarray(mesh.vertices, dtype=np.float64) / eps).astype(np.int64)
    _, inv = np.unique(q, axis=0, return_inverse=True)
    qf = inv[mesh.faces]
    n_unique = int(inv.max()) + 1
    rows = np.concatenate([qf[:, 0], qf[:, 1], qf[:, 2], qf[:, 1], qf[:, 2], qf[:, 0]])
    cols = np.concatenate([qf[:, 1], qf[:, 2], qf[:, 0], qf[:, 0], qf[:, 1], qf[:, 2]])
    data = np.ones(len(rows), dtype=np.int8)
    adj = csr_matrix((data, (rows, cols)), shape=(n_unique, n_unique))
    n_comp, vert_labels = connected_components(adj, directed=False)

    if n_comp <= 1:
        return [mesh.copy()]

    face_labels = vert_labels[qf[:, 0]]
    components: List[trimesh.Trimesh] = []
    for comp_id in range(n_comp):
        face_idx = np.nonzero(face_labels == comp_id)[0]
        if len(face_idx) == 0:
            continue
        sub = mesh.submesh([face_idx], append=True, repair=False)
        if isinstance(sub, trimesh.Trimesh) and len(sub.faces) > 0:
            components.append(sub)
    # Sort descending by face count, then surface area
    components.sort(key=lambda m: (len(m.faces), float(m.area)), reverse=True)
    return components


def repair_winding_and_normals(mesh: trimesh.Trimesh) -> None:
    """
    Pure-NumPy/Python BFS face-winding consistency and outward orientation repair.
    Avoids trimesh's optional networkx dependency while fixing flipped triangles
    across one or more connected components.
    """
    faces = np.asarray(mesh.faces, dtype=np.int64).copy()
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    n_faces = len(faces)
    if n_faces == 0:
        return

    # Map each undirected edge (min_v, max_v) -> list of (face_idx, is_forward_dir)
    edge_map: Dict[Tuple[int, int], List[Tuple[int, bool]]] = {}
    for fi in range(n_faces):
        a, b, c = int(faces[fi, 0]), int(faces[fi, 1]), int(faces[fi, 2])
        for u, v in ((a, b), (b, c), (c, a)):
            if u < v:
                key = (u, v)
                fwd = True
            else:
                key = (v, u)
                fwd = False
            lst = edge_map.get(key)
            if lst is None:
                edge_map[key] = [(fi, fwd)]
            else:
                lst.append((fi, fwd))

    # Build manifold face adjacency: adj[fi] = list of (neighbor_fi, same_direction_bool)
    adj: List[List[Tuple[int, bool]]] = [[] for _ in range(n_faces)]
    for incident in edge_map.values():
        if len(incident) == 2:
            (f1, d1), (f2, d2) = incident
            same_dir = d1 == d2  # Consistent winding requires opposite directions (d1 != d2)
            adj[f1].append((f2, same_dir))
            adj[f2].append((f1, same_dir))

    visited = np.zeros(n_faces, dtype=bool)
    flip = np.zeros(n_faces, dtype=bool)
    comp_faces_list: List[List[int]] = []

    for start in range(n_faces):
        if visited[start]:
            continue
        visited[start] = True
        flip[start] = False
        queue = collections.deque([start])
        comp_faces = [start]
        while queue:
            cur = queue.popleft()
            cur_flip = bool(flip[cur])
            for nb, same_dir in adj[cur]:
                if not visited[nb]:
                    visited[nb] = True
                    flip[nb] = cur_flip ^ same_dir
                    queue.append(nb)
                    comp_faces.append(nb)
        comp_faces_list.append(comp_faces)

    if np.any(flip):
        faces[flip] = faces[flip][:, ::-1]

    # Ensure each component's signed volume is positive (outward-facing normals)
    for comp_faces in comp_faces_list:
        cf = faces[comp_faces]
        v0 = verts[cf[:, 0]]
        v1 = verts[cf[:, 1]]
        v2 = verts[cf[:, 2]]
        signed_vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
        if signed_vol < 0.0:
            faces[comp_faces] = cf[:, ::-1]

    mesh.faces = faces
    mesh._cache.clear()


def inspect_mesh(mesh: trimesh.Trimesh, up_axis: str = "y") -> Dict[str, Any]:
    """Compute comprehensive game-readiness metrics for a mesh."""
    n_verts = int(len(mesh.vertices))
    n_faces = int(len(mesh.faces))
    edge_stats = compute_edge_stats(mesh)

    # Degenerate and duplicate face checks
    nondeg_mask = mesh.nondegenerate_faces(height=1e-8) if n_faces > 0 else np.array([], dtype=bool)
    degenerate_faces = int(n_faces - int(np.sum(nondeg_mask)))

    if n_faces > 0:
        sorted_faces = np.sort(mesh.faces, axis=1)
        _, unique_idx = np.unique(sorted_faces, axis=0, return_index=True)
        duplicate_faces = int(n_faces - len(unique_idx))
    else:
        duplicate_faces = 0

    comps = split_connected_components_scipy(mesh)
    comp_face_counts = [len(c.faces) for c in comps]

    bounds = mesh.bounds if n_verts > 0 else np.zeros((2, 3))
    extents = bounds[1] - bounds[0]
    center = 0.5 * (bounds[0] + bounds[1])

    if up_axis.lower() == "z":
        pivot = np.array([center[0], center[1], bounds[0][2]], dtype=float)
        height = float(extents[2])
    else:
        pivot = np.array([center[0], bounds[0][1], center[2]], dtype=float)
        height = float(extents[1])

    pivot_offset = float(np.linalg.norm(pivot))

    visual_kind = getattr(mesh.visual, "kind", None)
    has_uvs = bool(
        hasattr(mesh.visual, "uv")
        and mesh.visual.uv is not None
        and len(mesh.visual.uv) > 0
    )
    has_vertex_colors = visual_kind == "vertex"
    material = getattr(mesh.visual, "material", None)
    has_textures = bool(material is not None and any(
        getattr(material, attr, None) is not None for attr in (
            "image", "baseColorTexture", "metallicRoughnessTexture",
            "normalTexture", "occlusionTexture", "emissiveTexture",
        )
    ))

    issues: List[str] = []
    if len(comps) > 1:
        issues.append(f"multiple_connected_components ({len(comps)} islands; potential floating debris)")
    if degenerate_faces > 0:
        issues.append(f"degenerate_faces ({degenerate_faces})")
    if duplicate_faces > 0:
        issues.append(f"duplicate_faces ({duplicate_faces})")
    if edge_stats["non_manifold_edges"] > 0:
        issues.append(f"non_manifold_edges ({edge_stats['non_manifold_edges']})")
    if not mesh.is_watertight:
        issues.append(f"not_watertight (boundary_edges={edge_stats['boundary_edges']})")
    if not mesh.is_winding_consistent:
        issues.append("inconsistent_face_winding")
    if pivot_offset > 1e-3:
        issues.append(f"pivot_not_grounded_at_origin (offset={pivot_offset:.4f}m)")
    max_dim = float(np.max(extents)) if n_verts > 0 else 0.0
    if max_dim > 25.0 or (0.0 < max_dim < 0.05):
        issues.append(f"suspicious_metric_scale (max_extent={max_dim:.4f})")
    if n_faces > 50000:
        issues.append(f"high_polycount_for_realtime ({n_faces} tris)")

    return {
        "vertices": n_verts,
        "faces": n_faces,
        "unique_edges": edge_stats["unique_edges"],
        "boundary_edges": edge_stats["boundary_edges"],
        "non_manifold_edges": edge_stats["non_manifold_edges"],
        "degenerate_faces": degenerate_faces,
        "duplicate_faces": duplicate_faces,
        "connected_components": len(comps),
        "component_face_counts": comp_face_counts[:10],
        "is_watertight": bool(mesh.is_watertight),
        "is_winding_consistent": bool(mesh.is_winding_consistent),
        "is_volume": bool(mesh.is_volume),
        "euler_number": int(mesh.euler_number) if n_faces > 0 else 0,
        "surface_area": round(float(mesh.area), 6),
        "bounds_min": [round(float(x), 6) for x in bounds[0]],
        "bounds_max": [round(float(x), 6) for x in bounds[1]],
        "extents": [round(float(x), 6) for x in extents],
        "height": round(height, 6),
        "max_dimension": round(max_dim, 6),
        "bottom_center_pivot": [round(float(x), 6) for x in pivot],
        "pivot_offset_from_origin": round(pivot_offset, 6),
        "has_uvs": has_uvs,
        "has_vertex_colors": has_vertex_colors,
        "has_textures": has_textures,
        "game_readiness_issues": issues,
    }


# ---------------------------------------------------------------------------
# Coordinate Axis Conversion
# ---------------------------------------------------------------------------


def apply_axis_conversion(
    mesh: trimesh.Trimesh,
    from_axis: str = "none",
    rotate_y_deg: float = 0.0,
) -> trimesh.Trimesh:
    """
    Convert coordinate axes into target engine space.
      - 'z_up_to_y_up': -90 deg around X (Blender/Unreal +Z up -> Godot/glTF +Y up)
      - 'y_up_to_z_up': +90 deg around X (glTF +Y up -> Unreal +Z up)
      - 'flip_forward': 180 deg around Y (+Z forward <-> -Z forward)
      - 'z_up_to_y_up_minus_z': -90 deg X then 180 deg Y
      - 'none': no axis rotation
    """
    out = mesh.copy()
    mode = from_axis.lower().strip()
    if mode == "z_up_to_y_up":
        rot = trimesh.transformations.rotation_matrix(-math.pi / 2.0, [1, 0, 0])
        out.apply_transform(rot)
    elif mode == "y_up_to_z_up":
        rot = trimesh.transformations.rotation_matrix(math.pi / 2.0, [1, 0, 0])
        out.apply_transform(rot)
    elif mode == "flip_forward":
        rot = trimesh.transformations.rotation_matrix(math.pi, [0, 1, 0])
        out.apply_transform(rot)
    elif mode == "z_up_to_y_up_minus_z":
        rot_x = trimesh.transformations.rotation_matrix(-math.pi / 2.0, [1, 0, 0])
        rot_y = trimesh.transformations.rotation_matrix(math.pi, [0, 1, 0])
        out.apply_transform(rot_y @ rot_x)
    elif mode not in ("none", ""):
        raise ValueError(f"Unknown axis conversion mode: {from_axis}")

    if abs(rotate_y_deg) > 1e-6:
        rot_y = trimesh.transformations.rotation_matrix(math.radians(rotate_y_deg), [0, 1, 0])
        out.apply_transform(rot_y)
    return out


# ---------------------------------------------------------------------------
# Cleanup, Island Removal, Hole Filling, Scale & Pivot Standardization
# ---------------------------------------------------------------------------


def clean_mesh(
    mesh: trimesh.Trimesh,
    *,
    from_axis: str = "none",
    rotate_y_deg: float = 0.0,
    up_axis: str = "y",
    merge_vertices: bool = True,
    merge_uv: bool = False,
    min_island_ratio: float = 0.02,
    largest_only: bool = False,
    fill_holes: bool = True,
    fix_normals: bool = True,
    target_height: Optional[float] = None,
    target_max_dim: Optional[float] = None,
    unit_scale: float = 1.0,
    pivot_mode: str = "bottom-center",
    target_faces: Optional[int] = None,
) -> Tuple[trimesh.Trimesh, Dict[str, Any]]:
    """Run the full AI 3D mesh cleanup and game-ready standardization pipeline."""
    m = mesh.copy()
    log: Dict[str, Any] = {
        "input_faces": int(len(m.faces)),
        "input_vertices": int(len(m.vertices)),
        "steps": [],
    }

    # 1. Axis conversion
    if from_axis not in ("none", "") or abs(rotate_y_deg) > 1e-6:
        m = apply_axis_conversion(m, from_axis=from_axis, rotate_y_deg=rotate_y_deg)
        log["steps"].append(f"axis_conversion(from_axis={from_axis}, rotate_y_deg={rotate_y_deg})")

    # 2. Merge close vertices (protecting UV seams unless merge_uv=True)
    if merge_vertices:
        before_v = len(m.vertices)
        m.merge_vertices(merge_tex=merge_uv, merge_norm=True)
        log["steps"].append(f"merge_vertices({before_v}->{len(m.vertices)})")

    # 3. Remove duplicate & degenerate faces, unreferenced vertices
    before_f = len(m.faces)
    if len(m.faces) > 0:
        m.update_faces(m.unique_faces())
    if len(m.faces) > 0:
        m.update_faces(m.nondegenerate_faces(height=1e-8))
    m.remove_unreferenced_vertices()
    log["steps"].append(f"remove_bad_faces({before_f}->{len(m.faces)})")

    # 4. Floating island / debris removal
    comps = split_connected_components_scipy(m)
    if len(comps) > 1:
        max_faces = len(comps[0].faces)
        max_area = float(comps[0].area)
        if largest_only:
            kept = [comps[0]]
        else:
            # Area/triangle counts alone cannot distinguish a tiny legitimate
            # ornament, eye or bolt from detached debris. Keep small parts
            # whose bounding boxes touch/approach a retained component.
            substantial = [
                i for i, c in enumerate(comps)
                if (len(c.faces) >= max_faces * min_island_ratio)
                or (max_area > 0 and float(c.area) >= max_area * min_island_ratio)
            ]
            kept_ids = set(substantial or [0])
            bounds = np.array([c.bounds for c in comps])
            gap_limit = max(1e-6, float(np.linalg.norm(m.extents)) * 0.01)
            queue = list(kept_ids)
            while queue:
                i = queue.pop()
                gap = np.linalg.norm(np.maximum(0, np.maximum(
                    bounds[:, 0] - bounds[i, 1], bounds[i, 0] - bounds[:, 1])), axis=1)
                for j in np.flatnonzero(gap <= gap_limit):
                    if int(j) not in kept_ids:
                        kept_ids.add(int(j))
                        queue.append(int(j))
            kept = [c for i, c in enumerate(comps) if i in kept_ids]
        removed_count = len(comps) - len(kept)
        if removed_count > 0:
            m = kept[0] if len(kept) == 1 else trimesh.util.concatenate(kept)
            m.remove_unreferenced_vertices()
        log["steps"].append(
            f"remove_floating_islands(total={len(comps)}, kept={len(kept)}, removed={removed_count})"
        )
    else:
        log["steps"].append("remove_floating_islands(total=1, kept=1, removed=0)")

    # 5. Fill small pinholes & repair normals/winding. Do not silently
    # claim success if a dependency is missing or repair raises.
    log["hole_fill_status"] = "disabled" if not fill_holes else "already_watertight"
    if fill_holes and not m.is_watertight:
        # A UV seam or an intentionally open surface is not always a hole.
        # Try on a copy; reject a repair that introduces non-manifold edges
        # or degenerate/duplicate triangles instead of damaging the asset.
        candidate = m.copy()
        before_edges = compute_edge_stats(m)
        try:
            filled = trimesh.repair.fill_holes(candidate)
        except ModuleNotFoundError as exc:
            raise RuntimeError("Hole filling requires networkx; install requirements.txt or explicitly use --no-fill-holes.") from exc
        after_edges = compute_edge_stats(candidate)
        unsafe = (after_edges["non_manifold_edges"] > before_edges["non_manifold_edges"]
                  or not np.all(candidate.unique_faces())
                  or not np.all(candidate.nondegenerate_faces(height=1e-8)))
        if unsafe:
            log["hole_fill_status"] = "unsafe_repair_rejected"
            log["steps"].append("fill_holes(rejected=would_damage_topology)")
        else:
            m = candidate
            log["hole_fill_status"] = "watertight" if filled else "open_boundaries_remain"
            log["steps"].append(f"fill_holes(watertight={bool(filled)})")

    if fix_normals and len(m.faces) > 0:
        repair_winding_and_normals(m)
        log["steps"].append(
            f"fix_normals(winding_consistent={bool(m.is_winding_consistent)}, volume={bool(m.is_volume)})"
        )

    # 6. Metric scale normalization
    scale_factor = float(unit_scale)
    extents = m.bounds[1] - m.bounds[0]
    if target_height is not None and target_height > 0:
        cur_h = float(extents[2] if up_axis.lower() == "z" else extents[1])
        if cur_h > 1e-8:
            scale_factor *= float(target_height) / cur_h
    elif target_max_dim is not None and target_max_dim > 0:
        cur_max = float(np.max(extents))
        if cur_max > 1e-8:
            scale_factor *= float(target_max_dim) / cur_max

    if abs(scale_factor - 1.0) > 1e-9:
        m.apply_scale(scale_factor)
        log["steps"].append(f"scale(factor={scale_factor:.6f})")

    # 7. Pivot grounding
    pivot_mode = pivot_mode.lower().strip()
    if pivot_mode != "none":
        bounds = m.bounds
        center = 0.5 * (bounds[0] + bounds[1])
        if pivot_mode == "bottom-center":
            if up_axis.lower() == "z":
                offset = np.array([center[0], center[1], bounds[0][2]], dtype=float)
            else:
                offset = np.array([center[0], bounds[0][1], center[2]], dtype=float)
        elif pivot_mode == "center":
            offset = center
        else:
            raise ValueError(f"Unknown pivot mode: {pivot_mode}")
        m.apply_translation(-offset)
        log["steps"].append(f"pivot({pivot_mode}, translated_by={(-offset).round(5).tolist()})")

    # 8. Optional decimation
    if target_faces is not None and target_faces > 0 and len(m.faces) > target_faces:
        before_dec = len(m.faces)
        m, dec_method = decimate_mesh(m, target_faces=target_faces)
        log["steps"].append(f"decimate(method={dec_method}, {before_dec}->{len(m.faces)})")

    log["output_faces"] = int(len(m.faces))
    log["output_vertices"] = int(len(m.vertices))
    return m, log


# ---------------------------------------------------------------------------
# Decimation: QEM (fast_simplification) + Pure-NumPy/SciPy Vertex-Clustering Fallback
# ---------------------------------------------------------------------------


def _vertex_cluster_decimate_numpy(
    mesh: trimesh.Trimesh, target_faces: int
) -> trimesh.Trimesh:
    """
    Pure-NumPy/SciPy fallback decimator using adaptive 3D voxel vertex clustering.
    Guarantees decimation succeeds even in environments without C++ QEM wheels.
    """
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if len(faces) <= target_faces or len(verts) < 4:
        return mesh.copy()

    bmin = verts.min(axis=0)
    bmax = verts.max(axis=0)
    span = np.maximum(bmax - bmin, 1e-9)

    # Binary search grid resolution N so resulting triangle count is close to target_faces
    lo, hi = 4.0, max(16.0, float(np.cbrt(len(verts)) * 2.5))
    best_mesh = mesh.copy()
    best_diff = abs(len(faces) - target_faces)

    for _ in range(12):
        mid = 0.5 * (lo + hi)
        cell_size = span / mid
        grid_idx = np.floor((verts - bmin) / np.maximum(cell_size, 1e-12)).astype(np.int64)
        _, inv = np.unique(grid_idx, axis=0, return_inverse=True)
        n_new_v = int(inv.max()) + 1

        # Compute cluster centroids
        new_verts = np.zeros((n_new_v, 3), dtype=np.float64)
        counts = np.bincount(inv, minlength=n_new_v).astype(np.float64)
        for ax in range(3):
            new_verts[:, ax] = np.bincount(inv, weights=verts[:, ax], minlength=n_new_v) / counts

        new_faces = inv[faces]
        # Drop degenerate faces where any two vertices collapsed to the same cluster
        valid = (
            (new_faces[:, 0] != new_faces[:, 1])
            & (new_faces[:, 1] != new_faces[:, 2])
            & (new_faces[:, 0] != new_faces[:, 2])
        )
        new_faces = new_faces[valid]
        if len(new_faces) > 0:
            _, u_idx = np.unique(np.sort(new_faces, axis=1), axis=0, return_index=True)
            new_faces = new_faces[np.sort(u_idx)]

        n_f = len(new_faces)
        if n_f > 0:
            diff = abs(n_f - target_faces)
            if diff < best_diff:
                best_diff = diff
                cand = trimesh.Trimesh(vertices=new_verts, faces=new_faces, process=False)
                cand.remove_unreferenced_vertices()
                best_mesh = cand

        if n_f > target_faces:
            hi = mid
        else:
            lo = mid

    repair_winding_and_normals(best_mesh)
    return best_mesh


def decimate_mesh(
    mesh: trimesh.Trimesh,
    target_faces: int,
    aggressiveness: int = 7,
    force_fallback: bool = False,
) -> Tuple[trimesh.Trimesh, str]:
    """
    Decimate mesh toward `target_faces`.
    Uses Garland-Heckbert Quadric Error Metric (QEM) via fast-simplification/trimesh
    when available, falling back to pure-NumPy adaptive vertex clustering.
    """
    cur_faces = len(mesh.faces)
    target_faces = max(4, int(target_faces))
    if cur_faces <= target_faces:
        return mesh.copy(), "noop"

    if HAS_FAST_SIMPLIFICATION and not force_fallback:
        try:
            dec = mesh.simplify_quadric_decimation(
                face_count=target_faces, aggression=aggressiveness
            )
            if isinstance(dec, trimesh.Trimesh) and len(dec.faces) > 0:
                dec.remove_unreferenced_vertices()
                repair_winding_and_normals(dec)
                return dec, "qem_fast_simplification"
        except Exception:
            pass

    dec = _vertex_cluster_decimate_numpy(mesh, target_faces=target_faces)
    return dec, "numpy_vertex_clustering"


# ---------------------------------------------------------------------------
# LOD Chain Generation
# ---------------------------------------------------------------------------


def generate_lods(
    mesh: trimesh.Trimesh,
    out_dir: Path,
    base_name: str,
    *,
    ratios: Optional[Sequence[float]] = None,
    targets: Optional[Sequence[int]] = None,
    ext: str = "glb",
    engine: str = "godot",
    up_axis: str = "y",
    bundle_unity_scene: bool = False,
) -> Dict[str, Any]:
    """Generate LOD0, LOD1, LOD2... meshes and a JSON manifest."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ext = ext.lstrip(".").lower()
    base_faces = len(mesh.faces)

    if targets:
        face_targets = [max(4, int(t)) for t in targets]
    else:
        use_ratios = list(ratios) if ratios else [1.0, 0.5, 0.2]
        face_targets = [max(4, int(round(base_faces * r))) for r in use_ratios]

    lod_entries: List[Dict[str, Any]] = []
    lod_meshes: Dict[str, trimesh.Trimesh] = {}

    for idx, t_faces in enumerate(face_targets):
        lod_tag = f"LOD{idx}"
        if idx == 0 and t_faces >= base_faces:
            lod_mesh = mesh.copy()
            method = "source"
        else:
            lod_mesh, method = decimate_mesh(mesh, target_faces=t_faces)

        file_path = out_dir / f"{base_name}_{lod_tag}.{ext}"
        export_mesh(lod_mesh, file_path)
        stats = inspect_mesh(lod_mesh, up_axis=up_axis)
        lod_meshes[f"{base_name}_{lod_tag}"] = lod_mesh
        lod_entries.append(
            {
                "level": idx,
                "name": f"{base_name}_{lod_tag}",
                "file": str(file_path),
                "target_faces": t_faces,
                "actual_faces": stats["faces"],
                "actual_vertices": stats["vertices"],
                "reduction_ratio": round(stats["faces"] / max(1, base_faces), 4),
                "decimation_method": method,
                "is_watertight": stats["is_watertight"],
                "height": stats["height"],
                "pivot_offset_from_origin": stats["pivot_offset_from_origin"],
            }
        )

    bundle_path: Optional[str] = None
    if bundle_unity_scene and engine.lower() == "unity":
        # Unity LODGroup convention: _LOD0, _LOD1, _LOD2 nodes in one scene file
        scene = trimesh.Scene()
        for node_name, lm in lod_meshes.items():
            scene.add_geometry(lm, node_name=node_name, geom_name=node_name)
        b_out = out_dir / f"{base_name}_LODGroup.{ext}"
        scene.export(str(b_out), file_type=ext)
        bundle_path = str(b_out)

    manifest = {
        "base_name": base_name,
        "engine": engine.lower(),
        "source_faces": base_faces,
        "lods": lod_entries,
        "unity_lodgroup_bundle": bundle_path,
        "engine_notes": (
            "Godot 4 auto-generates mesh LODs on import from LOD0 via meshoptimizer; "
            "do NOT bundle _LOD1/_LOD2 inside a single GLB for Godot (use separate files "
            "only if setting manual VisibilityRange/HLOD)."
            if engine.lower() == "godot"
            else (
                "Unity auto-creates a LODGroup from _LOD0/_LOD1/_LOD2 meshes, or use Unity 6.2+ "
                "Mesh LOD on LOD0 alone (do not combine both)."
                if engine.lower() == "unity"
                else "Import LOD0 as base Static Mesh and import LOD1/LOD2 in Unreal Static Mesh Editor."
            )
        ),
    }
    manifest_path = out_dir / f"{base_name}_lod_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    manifest["manifest_file"] = str(manifest_path)
    return manifest


# ---------------------------------------------------------------------------
# Subcommand Handlers
# ---------------------------------------------------------------------------


def cmd_inspect(args: argparse.Namespace) -> int:
    report = inspect_file(Path(args.input), up_axis=args.up_axis)
    report["input_file"] = str(Path(args.input).resolve())
    print(json.dumps(report, indent=2))
    return 0


def _resolve_preset(args: argparse.Namespace) -> Tuple[str, str, float]:
    """Return (from_axis, up_axis, unit_scale) adjusted by optional --preset."""
    from_axis = args.from_axis
    up_axis = args.up_axis
    unit_scale = args.unit_scale
    preset = (args.preset or "none").lower()
    if preset == "godot":
        up_axis = "y"
    elif preset == "unity":
        up_axis = "y"
    elif preset == "unreal":
        up_axis = "z"
        if from_axis == "none":
            from_axis = "y_up_to_z_up"
        if abs(unit_scale - 1.0) < 1e-9 and args.target_height is None and args.target_max_dim is None:
            unit_scale = 100.0  # meters -> Unreal centimeters
    return from_axis, up_axis, unit_scale


def cmd_clean(args: argparse.Namespace) -> int:
    in_path = Path(args.input)
    out_path = Path(args.output)
    from_axis, up_axis, unit_scale = _resolve_preset(args)

    raw = load_as_trimesh(in_path)
    before = inspect_file(in_path, up_axis=up_axis, mesh=raw)

    cleaned, log = clean_mesh(
        raw,
        from_axis=from_axis,
        rotate_y_deg=args.rotate_y,
        up_axis=up_axis,
        merge_vertices=not args.no_merge,
        merge_uv=args.merge_uv,
        min_island_ratio=args.min_island_ratio,
        largest_only=args.largest_only,
        fill_holes=not args.no_fill_holes,
        fix_normals=not args.no_fix_normals,
        target_height=args.target_height,
        target_max_dim=args.target_max_dim,
        unit_scale=unit_scale,
        pivot_mode=args.pivot,
        target_faces=args.target_faces,
    )
    saved = export_mesh(cleaned, out_path)
    after = inspect_file(saved, up_axis=up_axis)

    result = {
        "input_file": str(in_path),
        "output_file": str(saved),
        "pipeline_log": log,
        "status": "WARN" if (
            log["hole_fill_status"] in ("open_boundaries_remain", "unsafe_repair_rejected")
            or before.get("gltf_inventory", {}).get("static_processing_risks")
            or after.get("gltf_inventory", {}).get("binding_warnings")
            or any(before[k] and not after[k] for k in ("has_uvs", "has_vertex_colors", "has_textures"))
        ) else "PASS",
        "before": before,
        "after": after,
    }
    print(json.dumps(result, indent=2))
    return 0


def cmd_lod(args: argparse.Namespace) -> int:
    in_path = Path(args.input)
    out_dir = Path(args.out_dir)
    base_name = args.name or in_path.stem

    mesh = load_as_trimesh(in_path)
    ratios = [float(x) for x in args.ratios.split(",")] if args.ratios else None
    targets = [int(x) for x in args.targets.split(",")] if args.targets else None

    manifest = generate_lods(
        mesh,
        out_dir=out_dir,
        base_name=base_name,
        ratios=ratios,
        targets=targets,
        ext=args.format,
        engine=args.engine,
        up_axis=args.up_axis,
        bundle_unity_scene=args.bundle_unity_scene,
    )
    print(json.dumps(manifest, indent=2))
    return 0


def cmd_batch(args: argparse.Namespace) -> int:
    in_dir = Path(args.input_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    from_axis, up_axis, unit_scale = _resolve_preset(args)

    files = sorted(
        p for p in in_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS
    )
    if not files:
        print(json.dumps({"processed": 0, "error": f"No supported 3D files in {in_dir}"}, indent=2))
        return 1

    ratios = [float(x) for x in args.lod_ratios.split(",")] if args.lod_ratios else None
    results: List[Dict[str, Any]] = []
    for f in files:
        try:
            raw = load_as_trimesh(f)
            cleaned, log = clean_mesh(
                raw,
                from_axis=from_axis,
                rotate_y_deg=args.rotate_y,
                up_axis=up_axis,
                min_island_ratio=args.min_island_ratio,
                largest_only=args.largest_only,
                target_height=args.target_height,
                target_max_dim=args.target_max_dim,
                unit_scale=unit_scale,
                pivot_mode=args.pivot,
                target_faces=args.target_faces,
            )
            out_file = export_mesh(cleaned, out_dir / f"{f.stem}.{args.format.lstrip('.')}")
            entry: Dict[str, Any] = {
                "file": f.name,
                "status": "ok",
                "output_file": str(out_file),
                "input_faces": log["input_faces"],
                "output_faces": log["output_faces"],
                "hole_fill_status": log["hole_fill_status"],
                "after": inspect_file(out_file, up_axis=up_axis),
            }
            if ratios:
                lod_dir = out_dir / f"{f.stem}_lods"
                entry["lods"] = generate_lods(
                    cleaned,
                    out_dir=lod_dir,
                    base_name=f.stem,
                    ratios=ratios,
                    ext=args.format,
                    engine=args.engine,
                    up_axis=up_axis,
                )
            results.append(entry)
        except Exception as exc:
            results.append({"file": f.name, "status": "error", "error": str(exc)})

    report = {
        "input_dir": str(in_dir),
        "output_dir": str(out_dir),
        "processed": len(results),
        "succeeded": sum(1 for r in results if r["status"] == "ok"),
        "failed": sum(1 for r in results if r["status"] == "error"),
        "items": results,
    }
    report_path = out_dir / "batch_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["failed"] == 0 else 1


# ---------------------------------------------------------------------------
# Self-Test
# ---------------------------------------------------------------------------


def build_synthetic_messy_mesh() -> trimesh.Trimesh:
    """
    Construct a synthetic messy AI 3D mesh exhibiting typical Tripo/Meshy/Hunyuan3D defects:
      - High-poly watertight main body (5,120 faces)
      - Non-unit scale (~180 units tall, simulating cm export)
      - Off-origin displacement (+14.5, +98.2, -23.0)
      - 5 floating debris islands scattered around the body
      - Injected duplicate faces and degenerate zero-area triangles
      - Partially flipped face winding
    """
    body = trimesh.creation.icosphere(subdivisions=4, radius=90.0)
    body.apply_scale([0.8, 1.0, 0.7])
    body.apply_translation([14.5, 98.2, -23.0])

    # Flip winding on the first 500 faces of the body to simulate broken AI normals
    body_faces = body.faces.copy()
    body_faces[:500] = body_faces[:500][:, ::-1]
    body = trimesh.Trimesh(vertices=body.vertices.copy(), faces=body_faces, process=False)

    # 5 tiny floating debris islands (80 faces each)
    debris_offsets = [
        [120.0, 210.0, -40.0],
        [-95.0, 5.0, 60.0],
        [80.0, -15.0, 90.0],
        [-60.0, 180.0, -110.0],
        [150.0, 90.0, 120.0],
    ]
    parts = [body]
    for off in debris_offsets:
        d = trimesh.creation.icosphere(subdivisions=1, radius=2.0)
        d.apply_translation(off)
        parts.append(d)

    messy = trimesh.util.concatenate(parts)

    # Inject 25 duplicate faces and 15 degenerate zero-area triangles
    dup_faces = messy.faces[:25].copy()
    deg_faces = np.column_stack([messy.faces[:15, 0], messy.faces[:15, 0], messy.faces[:15, 1]])
    all_faces = np.vstack([messy.faces, dup_faces, deg_faces])
    return trimesh.Trimesh(vertices=messy.vertices.copy(), faces=all_faces, process=False)


def cmd_self_test(_args: argparse.Namespace) -> int:
    with tempfile.TemporaryDirectory(prefix="ai_3d_mesh_selftest_") as tmp:
        tmp_dir = Path(tmp)
        raw_path = tmp_dir / "messy_ai_prop.glb"
        clean_path = tmp_dir / "clean_ai_prop.glb"
        lod_dir = tmp_dir / "lods"

        messy = build_synthetic_messy_mesh()
        export_mesh(messy, raw_path)

        reloaded_raw = load_as_trimesh(raw_path)
        before = inspect_mesh(reloaded_raw, up_axis="y")

        cleaned, clean_log = clean_mesh(
            reloaded_raw,
            from_axis="none",
            up_axis="y",
            min_island_ratio=0.05,
            largest_only=False,
            fill_holes=True,
            fix_normals=True,
            target_height=1.8,
            pivot_mode="bottom-center",
        )
        export_mesh(cleaned, clean_path)

        # Reload exported GLB to verify round-trip serialization integrity
        reloaded_clean = load_as_trimesh(clean_path)
        after = inspect_mesh(reloaded_clean, up_axis="y")

        # Generate LOD0 / LOD1 / LOD2
        lod_manifest = generate_lods(
            reloaded_clean,
            out_dir=lod_dir,
            base_name="clean_ai_prop",
            targets=[3000, 1200, 400],
            ext="glb",
            engine="godot",
            up_axis="y",
        )

        # Also verify pure-NumPy fallback decimator directly
        fb_mesh, fb_method = decimate_mesh(reloaded_clean, target_faces=800, force_fallback=True)

        # Explicitly exercise networkx-backed repair, not only closed meshes.
        open_box = trimesh.creation.box()
        open_box.update_faces(np.arange(len(open_box.faces)) != 0)
        hole_repaired, hole_log = clean_mesh(open_box, min_island_ratio=0)
        assert hole_repaired.is_watertight and hole_log["hole_fill_status"] == "watertight"
        # A tiny bolt touching a large prop must survive size filtering.
        main = trimesh.creation.box(extents=[2, 2, 2]).subdivide().subdivide().subdivide()
        bolt = trimesh.creation.box(extents=[0.02, 0.02, 0.02])
        bolt.apply_translation([1.01, 0, 0])
        far = bolt.copy()
        far.apply_translation([3, 0, 0])
        parts, _ = clean_mesh(trimesh.util.concatenate([main, bolt, far]), min_island_ratio=0.05)
        assert len(split_connected_components_scipy(parts)) == 2, "Attached detail lost or distant debris retained"

        # Source declarations distinguish vertex color, texture and plain material.
        color_box = trimesh.creation.box()
        color_box.visual.vertex_colors = np.tile([255, 100, 40, 255], (len(color_box.vertices), 1))
        color_path = tmp_dir / "vertex_colors.glb"
        export_mesh(color_box, color_path)
        color_report = inspect_file(color_path)
        assert color_report["has_vertex_colors"] and not color_report["has_textures"]
        plain = trimesh.creation.box()
        plain.visual = trimesh.visual.TextureVisuals(
            uv=np.zeros((len(plain.vertices), 2)),
            material=trimesh.visual.material.PBRMaterial(baseColorFactor=[0.4, 0.5, 0.6, 1]),
        )
        plain_path = tmp_dir / "plain_material.glb"
        export_mesh(plain, plain_path)
        plain_report = inspect_file(plain_path)
        assert plain_report["has_uvs"] and not plain_report["has_textures"]
        # Declaration-only fixture: used texture, missing UV set, unused image,
        # a second color-only primitive and authored animation/skin.
        fixture = {
            "asset": {"version": "2.0"},
            "accessors": [{"type": "VEC3"}, {"type": "VEC3"}, {"type": "VEC2"}],
            "images": [{"uri": "atlas.png"}, {"uri": "unused.png"}],
            "textures": [{"source": 0}, {"source": 1}],
            "materials": [
                {"pbrMetallicRoughness": {"baseColorTexture": {
                    "index": 0, "extensions": {"KHR_texture_transform": {"texCoord": 1}}}}},
                {"extras": {"fakeTexture": {"index": 1}}},
            ],
            "meshes": [{"primitives": [
                {"attributes": {"POSITION": 0, "COLOR_0": 1, "TEXCOORD_0": 2}, "material": 0},
                {"attributes": {"POSITION": 0, "COLOR_0": 1}, "material": 1},
            ]}],
            "nodes": [{"mesh": 0, "skin": 0}],
            "skins": [{}], "animations": [{}],
        }
        fixture_path = tmp_dir / "declarations.gltf"
        fixture_path.write_text(json.dumps(fixture), encoding="utf-8")
        inventory = gltf_inventory(fixture_path)
        assert inventory["vertex_color_primitive_count"] == 2
        assert inventory["textured_primitive_count"] == 1
        assert inventory["used_texture_count"] == inventory["used_image_count"] == 1
        assert inventory["binding_warnings"] == ["mesh[0].primitive[0]: pbrMetallicRoughness.baseColorTexture requires TEXCOORD_1"]
        assert len(inventory["static_processing_risks"]) == 2
        fixture["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_1"] = 2
        fixture_path.write_text(json.dumps(fixture), encoding="utf-8")
        assert not gltf_inventory(fixture_path)["binding_warnings"]

        # Assertions
        assert before["connected_components"] == 6, f"Expected 6 raw islands, got {before['connected_components']}"
        assert after["connected_components"] == 1, f"Expected 1 clean component, got {after['connected_components']}"
        assert after["degenerate_faces"] == 0, f"Expected 0 degenerate faces, got {after['degenerate_faces']}"
        assert after["duplicate_faces"] == 0, f"Expected 0 duplicate faces, got {after['duplicate_faces']}"
        assert after["is_watertight"], "Expected cleaned mesh to be watertight"
        assert after["is_winding_consistent"], "Expected consistent outward face winding"
        assert abs(after["height"] - 1.8) < 1e-3, f"Expected height 1.8m, got {after['height']}"
        assert after["pivot_offset_from_origin"] < 1e-4, (
            f"Expected bottom-center pivot at origin, got offset {after['pivot_offset_from_origin']}"
        )

        lod_faces = [entry["actual_faces"] for entry in lod_manifest["lods"]]
        assert lod_faces[0] > lod_faces[1] > lod_faces[2] > 0, f"LOD faces not strictly decreasing: {lod_faces}"
        assert lod_faces[0] <= 3200 and lod_faces[2] <= 500, f"LOD face counts out of budget: {lod_faces}"
        assert fb_method == "numpy_vertex_clustering" and len(fb_mesh.faces) < len(reloaded_clean.faces), (
            "NumPy fallback decimator did not reduce faces"
        )

        for entry in lod_manifest["lods"]:
            p = Path(entry["file"])
            assert p.exists() and p.stat().st_size > 0, f"Missing or empty LOD GLB: {p}"
            check_reload = load_as_trimesh(p)
            assert len(check_reload.faces) == entry["actual_faces"], "GLB reload face count mismatch"

        summary = {
            "status": "SELF-TEST PASSED",
            "has_fast_simplification": HAS_FAST_SIMPLIFICATION,
            "raw_metrics": {
                "faces": before["faces"],
                "vertices": before["vertices"],
                "connected_components": before["connected_components"],
                "height": before["height"],
                "pivot_offset": before["pivot_offset_from_origin"],
                "is_watertight": before["is_watertight"],
                "is_winding_consistent": before["is_winding_consistent"],
                "issues": before["game_readiness_issues"],
            },
            "clean_metrics": {
                "faces": after["faces"],
                "vertices": after["vertices"],
                "connected_components": after["connected_components"],
                "height": after["height"],
                "bounds_min": after["bounds_min"],
                "bounds_max": after["bounds_max"],
                "pivot_offset": after["pivot_offset_from_origin"],
                "is_watertight": after["is_watertight"],
                "is_winding_consistent": after["is_winding_consistent"],
                "glb_bytes": clean_path.stat().st_size,
                "issues": after["game_readiness_issues"],
            },
            "clean_steps": clean_log["steps"],
            "lods": [
                {
                    "name": e["name"],
                    "faces": e["actual_faces"],
                    "vertices": e["actual_vertices"],
                    "method": e["decimation_method"],
                    "watertight": e["is_watertight"],
                    "glb_bytes": Path(e["file"]).stat().st_size,
                }
                for e in lod_manifest["lods"]
            ],
            "fallback_decimator_test": {
                "method": fb_method,
                "input_faces": after["faces"],
                "output_faces": len(fb_mesh.faces),
            },
        }
        print("SELF-TEST PASSED")
        print(json.dumps(summary, indent=2))
    return 0


# ---------------------------------------------------------------------------
# CLI Argument Parser
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mesh_pipeline.py",
        description="AI 3D Mesh Post-Processing & Game-Ready Standardization Pipeline",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # inspect
    p_ins = sub.add_parser("inspect", help="Inspect mesh topology, islands, pivot, scale, and readiness")
    p_ins.add_argument("input", help="Path to input 3D mesh (.glb, .gltf, .obj, .stl, .ply)")
    p_ins.add_argument("--up-axis", choices=["y", "z"], default="y", help="Engine up axis (default: y)")
    p_ins.set_defaults(func=cmd_inspect)

    # clean
    p_cln = sub.add_parser("clean", help="Clean, orient, scale, ground pivot, and export game-ready mesh")
    p_cln.add_argument("input", help="Input raw AI 3D mesh path")
    p_cln.add_argument("output", help="Output cleaned 3D mesh path (.glb, .obj, .stl, .ply)")
    p_cln.add_argument("--preset", choices=["none", "godot", "unity", "unreal"], default="none")
    p_cln.add_argument(
        "--from-axis",
        choices=["none", "z_up_to_y_up", "y_up_to_z_up", "flip_forward", "z_up_to_y_up_minus_z"],
        default="none",
        help="Coordinate axis conversion preset",
    )
    p_cln.add_argument("--rotate-y", type=float, default=0.0, help="Additional yaw rotation in degrees around +Y")
    p_cln.add_argument("--up-axis", choices=["y", "z"], default="y")
    p_cln.add_argument("--no-merge", action="store_true", help="Skip vertex merging")
    p_cln.add_argument("--merge-uv", action="store_true", help="Allow merging vertices across UV seams")
    p_cln.add_argument("--min-island-ratio", type=float, default=0.02, help="Min component size ratio to keep")
    p_cln.add_argument("--largest-only", action="store_true", help="Keep only the single largest component")
    p_cln.add_argument("--no-fill-holes", action="store_true", help="Skip hole filling")
    p_cln.add_argument("--no-fix-normals", action="store_true", help="Skip normal/winding repair")
    p_cln.add_argument("--target-height", type=float, default=None, help="Normalize mesh height to meters")
    p_cln.add_argument("--target-max-dim", type=float, default=None, help="Normalize max bounding dimension to meters")
    p_cln.add_argument("--unit-scale", type=float, default=1.0, help="Explicit scale multiplier (e.g. 0.01 for cm->m)")
    p_cln.add_argument("--pivot", choices=["bottom-center", "center", "none"], default="bottom-center")
    p_cln.add_argument("--target-faces", type=int, default=None, help="Optional QEM decimation face budget")
    p_cln.set_defaults(func=cmd_clean)

    # lod
    p_lod = sub.add_parser("lod", help="Generate LOD0/LOD1/LOD2 chain via QEM decimation")
    p_lod.add_argument("input", help="Input cleaned mesh path")
    p_lod.add_argument("out_dir", help="Output directory for LOD files and manifest")
    p_lod.add_argument("--name", default=None, help="Base asset name (defaults to input stem)")
    p_lod.add_argument("--ratios", default="1.0,0.5,0.2", help="Comma-separated LOD face ratios (default: 1.0,0.5,0.2)")
    p_lod.add_argument("--targets", default=None, help="Comma-separated explicit face targets (overrides --ratios)")
    p_lod.add_argument("--format", default="glb", help="Output format (glb, obj, stl, ply)")
    p_lod.add_argument("--engine", choices=["godot", "unity", "unreal"], default="godot")
    p_lod.add_argument("--up-axis", choices=["y", "z"], default="y")
    p_lod.add_argument(
        "--bundle-unity-scene",
        action="store_true",
        help="When --engine unity, also export a combined _LODGroup scene file",
    )
    p_lod.set_defaults(func=cmd_lod)

    # batch
    p_bat = sub.add_parser("batch", help="Batch-clean a folder of AI 3D meshes")
    p_bat.add_argument("input_dir", help="Directory containing raw 3D meshes")
    p_bat.add_argument("output_dir", help="Output directory for standardized assets")
    p_bat.add_argument("--format", default="glb", help="Output format (default: glb)")
    p_bat.add_argument("--preset", choices=["none", "godot", "unity", "unreal"], default="godot")
    p_bat.add_argument("--engine", choices=["godot", "unity", "unreal"], default="godot")
    p_bat.add_argument(
        "--from-axis",
        choices=["none", "z_up_to_y_up", "y_up_to_z_up", "flip_forward", "z_up_to_y_up_minus_z"],
        default="none",
    )
    p_bat.add_argument("--rotate-y", type=float, default=0.0)
    p_bat.add_argument("--up-axis", choices=["y", "z"], default="y")
    p_bat.add_argument("--min-island-ratio", type=float, default=0.02)
    p_bat.add_argument("--largest-only", action="store_true")
    p_bat.add_argument("--target-height", type=float, default=None)
    p_bat.add_argument("--target-max-dim", type=float, default=None)
    p_bat.add_argument("--unit-scale", type=float, default=1.0)
    p_bat.add_argument("--pivot", choices=["bottom-center", "center", "none"], default="bottom-center")
    p_bat.add_argument("--target-faces", type=int, default=None)
    p_bat.add_argument("--lod-ratios", default=None, help="Optional comma-separated LOD ratios (e.g. 1.0,0.5,0.2)")
    p_bat.set_defaults(func=cmd_batch)

    # self-test
    p_tst = sub.add_parser("self-test", help="Run end-to-end synthetic verification test")
    p_tst.set_defaults(func=cmd_self_test)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
