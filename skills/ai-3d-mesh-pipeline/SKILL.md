---
name: ai-3d-mesh-pipeline
description: Clean, standardize, and decimate raw AI-generated 3D meshes (Tripo, Meshy, Hunyuan3D, Rodin) into game-engine-ready GLB/OBJ assets for Godot 4, Unity, and Unreal Engine. Handles topology inspection, duplicate/degenerate face removal, floating debris island pruning, hole filling, outward normal repair, coordinate axis conversion (+Y up / -Z forward), real-world metric scale normalization, bottom-center pivot grounding to (0,0,0), and QEM quadric decimation for LOD0/LOD1/LOD2 chains. Use when the user wants to clean AI 3D models, fix non-manifold or messy meshes, remove floating islands, ground 3D pivots, normalize 3D scale, generate LODs, or prepare Tripo/Meshy/Hunyuan3D exports for Godot, Unity, or Unreal (AI 3D模型清洗, 网格修复, 去除悬浮碎片, 脚底枢轴归零, 3D尺寸归一化, 坐标系转换, 网格减面, QEM减面, LOD生成, GLB导出, Godot/Unity/Unreal 3D资产标准化).
---

# AI 3D Mesh Post-Processing & Game-Ready Standardization

For upstream parametric hard-surface generation with an explicitly installed external CSG tool, see [game-hard-surface-csg](../game-hard-surface-csg/SKILL.md). Do not replace valid native models.

Transform raw, messy AI-generated 3D meshes from **Tripo, Meshy, Hunyuan3D, or Rodin** into deterministic, game-ready assets for **Godot 4, Unity, and Unreal Engine**.

## Why Raw AI 3D Meshes Break in Game Engines

AI mesh generators routinely output dense, uncalibrated geometry with five recurring defects:
1. **Garbage topology & floating debris**: Zero-area degenerate slivers, duplicate faces, non-manifold edges, pinholes, flipped winding, and detached tiny floating fragments.
2. **Arbitrary scale**: Models arrive normalized to an arbitrary unit cube or exported in centimeters (100x too large), breaking physics colliders, texel density, and LOD screen-size thresholds.
3. **Off-origin pivots**: Origins float at the geometric centroid or world offset instead of `(0, 0, 0)` at the bottom center, causing props and characters to sink into floors or hover.
4. **Axis & facing mismatch**: Blender/Unreal use `+Z` up; glTF 2.0 specifies right-handed `+Y` up / `+Z` forward (meters); Godot 4 uses right-handed `+Y` up / `-Z` forward; Unity uses left-handed `+Y` up / `+Z` forward.
5. **Unbudgeted polycount & wrong LOD packaging**: Raw AI meshes can exceed 50k–1M+ triangles. Furthermore, **Godot 4 auto-generates mesh LODs on import via `meshoptimizer`** — bundling `_LOD1`/`_LOD2` inside a single `.glb` causes Godot to stack them as visible meshes, whereas Unity uses `_LOD0`/`_LOD1`/`_LOD2` for `LODGroup` (or Unity 6.2+ automatic `Mesh LOD` on `LOD0` alone).

## Setup & Dependencies

Requires Python 3.10+ with `numpy`, `scipy`, `trimesh` and `networkx` for hole filling. Installing `fast-simplification` enables high-speed C++ Garland–Heckbert Quadric Error Metric (QEM) decimation; if unavailable, the script automatically falls back to a built-in pure-NumPy/SciPy adaptive vertex-clustering decimator.

```bash
pip install --user numpy scipy trimesh fast-simplification networkx
```

Script path: `scripts/mesh_pipeline.py`

## Workflow & CLI Reference

### 1. Inspect a Raw AI Mesh
Always inspect first to diagnose polycount, islands, watertightness, scale, and pivot offset:

```bash
python3 scripts/mesh_pipeline.py inspect raw_prop.glb --up-axis y
```

Returns JSON with `vertices`, `faces`, `boundary_edges`, `non_manifold_edges`, `degenerate_faces`, `duplicate_faces`, `connected_components`, `is_watertight`, `is_winding_consistent`, `extents`, `height`, `pivot_offset_from_origin`, and `game_readiness_issues`.

For GLB/glTF, `inspect` reads the original JSON declarations before relying on
flattened mesh geometry for topology. `has_vertex_colors` (COLOR_0),
`has_uvs`, and `has_textures` are independent: a solid-color material
with UVs does not imply a texture. The `gltf_inventory` reports declared
primitive, mesh/node, material, used texture/image, skin, animation and morph
counts; `binding_warnings` identify invalid material/texture indices and
missing required UV sets (including KHR_texture_transform).
This is an inventory of all declared mesh primitives, not active-scene draw calls,
proof of decoded image contents, or full Khronos validation.

**Inspect first; do not blindly clean authored characters.** Multipart models,
skin, animations and morph targets are flagged in
`static_processing_risks`. The static cleanup/LOD pipeline flattens scene
geometry and does not preserve rigging or authored scene hierarchy. Preserve
original files; use rig-aware tooling instead where those features matter.
Multiple separate hair, clothing or accessory shells may be intentional.
A bottom-center bounding-box offset is only a diagnostic, not proof of an
incorrect authored skeleton/root pivot. Inspect the exported file again after
conversion; source and output appearance flags may differ.

### 2. Clean & Standardize a Mesh (`clean`)
Runs the deterministic cleanup order: **axis conversion → vertex merge (preserving UV seams by default) → remove duplicate/degenerate faces → prune floating debris islands → fill small holes & fix outward normals → normalize metric scale → ground bottom-center pivot to `(0, 0, 0)` → optional QEM decimation → export**.

```bash
# Godot 4 prop: Z-up source -> +Y up / -Z forward, 1.8m tall, bottom-center pivot, 8k tris
python3 scripts/mesh_pipeline.py clean raw_character.glb hero_clean.glb \
  --preset godot \
  --from-axis z_up_to_y_up_minus_z \
  --min-island-ratio 0.02 \
  --target-height 1.8 \
  --pivot bottom-center \
  --target-faces 8000
```

Key flags:
- `--preset godot|unity|unreal`: Sets engine up-axis (`y` for Godot/Unity, `z` for Unreal) and Unreal cm scaling (`100x` if no `--target-height`/`--target-max-dim` is given).
- `--from-axis`: `none`, `z_up_to_y_up` (`-90° X`), `y_up_to_z_up` (`+90° X`), `flip_forward` (`180° Y`), `z_up_to_y_up_minus_z` (`-90° X` then `180° Y`).
- `--min-island-ratio 0.02`: Consider small components for removal only if spatially detached from retained parts (1% of the mesh diagonal proximity). Set to 0 to preserve all parts; use `--largest-only` only when explicitly appropriate. This is a heuristic, not a semantic classification.
- Hole filling operates on a copy and rolls back if new non-manifold, duplicate or degenerate faces appear. Inspect the reported `hole_fill_status`; an open surface may be intentional. Use `--no-fill-holes` to preserve it. Missing networkx is an error, not a silent skip.
- `--merge-uv`: Off by default so UV seams are not welded. Enable only when re-unwrapping UVs downstream.
- `--target-height <m>` or `--target-max-dim <m>` or `--unit-scale <factor>`: Uniform real-world metric scaling.
- `--pivot bottom-center|center|none`: Grounds `(cx, min_y, cz)` (or `(cx, cy, min_z)` for Z-up) to `(0, 0, 0)`.

### 3. Generate LOD0 / LOD1 / LOD2 Chain (`lod`)

```bash
# Separate GLB LODs + manifest JSON
python3 scripts/mesh_pipeline.py lod hero_clean.glb ./lods \
  --targets 8000,3200,1000 \
  --format glb \
  --engine godot

# Unity LODGroup bundle (_LOD0, _LOD1, _LOD2 nodes in one scene + separate files)
python3 scripts/mesh_pipeline.py lod hero_clean.glb ./lods \
  --ratios 1.0,0.45,0.15 \
  --engine unity \
  --bundle-unity-scene
```

### 4. Batch-Process an Asset Folder (`batch`)

```bash
python3 scripts/mesh_pipeline.py batch ./raw_meshes ./ready_meshes \
  --preset godot \
  --target-max-dim 1.2 \
  --target-faces 6000 \
  --lod-ratios 1.0,0.5,0.2
```

Writes standardized `.glb` files, optional `<stem>_lods/` folders, and a `batch_report.json` summary.

### 5. Verify Installation (`self-test`)

```bash
python3 scripts/mesh_pipeline.py self-test
```

Generates a synthetic messy mesh (5,120-face body at 180-unit scale, off-origin, 5 floating debris islands, duplicate/degenerate faces, flipped winding), runs cleanup + LOD0/LOD1/LOD2 + NumPy fallback verification, asserts all invariants, and prints `SELF-TEST PASSED` with JSON metrics.

## Engine-Specific Import Rules

| Engine | Preferred Format | Coordinate Convention | Units | LOD Strategy | Normal Map Y |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Godot 4** | `.glb` (glTF 2.0) | Right-handed, `+Y` up, `-Z` forward | Meters | Import **LOD0 only** — Godot auto-generates LODs via `meshoptimizer`. Do **not** bundle `_LOD1`/`_LOD2` in one GLB. | OpenGL (`+Y`) |
| **Unity 6** | `.fbx` or `.glb` (via `glTFast`) | Left-handed, `+Y` up, `+Z` forward | Meters | Either `_LOD0`/`_LOD1`/`_LOD2` (`LODGroup`) **or** Unity 6.2+ auto `Mesh LOD` on LOD0 (never both). | OpenGL (`+Y`) |
| **Unreal 5** | `.fbx` or `.glb` (Interchange) | Left-handed, `+Z` up, `+X` forward | Centimeters | Import LOD0 as Static Mesh, then import separate LOD1/LOD2 files or use UE auto-LOD / Nanite. | DirectX (`-Y`, invert green from OpenGL) |

## Caveats & Downstream Baking Note
- **UVs & Textures on Aggressive Decimation**: QEM decimation alters triangle topology. For hero textured AI assets (e.g., 100k+ tris from Tripo/Meshy), keep the cleaned high-poly mesh as the **bake source**, decimate a copy to your game budget, re-unwrap UVs, and bake Base Color, OpenGL Normal, AO, Roughness, and Metallic maps onto the low-poly mesh (in Blender/xNormal) before final engine import.
- **Skinned Characters**: Avoid aggressive automatic decimation on rigged meshes without preserving bone weights and deformation edge loops.
