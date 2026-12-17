---
name: game-3d-collider-pipeline
description: Generate engine-ready 3D physics collision shapes from raw or AI-generated 3D meshes for Godot 4, Unreal Engine 5, and Unity PhysX. Evaluates tightest primitive collider fits (AABB, OBB, Sphere, Capsule) by volume efficiency, performs deterministic CoACD-inspired concavity-driven recursive binary plane splitting with scipy.spatial.ConvexHull approximate convex decomposition, enforces Unity's 255-triangle convex MeshCollider cap, and exports engine-named collision bundles (Godot -convcolonly/-colonly GLB, Unreal UCX_/UBX_/USP_/UCP_ GLB/OBJ, Unity compound collider GLB + colliders.json). Use when the user wants to generate 3D collision hulls, decompose concave 3D meshes into convex colliders, fit bounding box/sphere/capsule colliders, fix invisible walls on arches or L-shaped props, enforce Unity's 255-triangle convex collider limit, or export Godot -convcolonly or Unreal UCX_ collision meshes (3D碰撞体生成, 凸包分解, 近似凸分解, 物理碰撞盒拟合, 包围盒/球体/胶囊体拟合, 凹形网格碰撞修复, Godot -convcolonly/-colonly碰撞导出, Unreal UCX/UBX/USP/UCP碰撞命名, Unity MeshCollider 255面限制, 复合碰撞体, CoACD/V-HACD工作流).
---

# 3D Physics Collision Hull, Approximate Convex Decomposition & Engine Export

Convert raw or AI-generated 3D meshes into fast, physically accurate collision shapes for **Godot 4**, **Unreal Engine 5**, and **Unity (PhysX)** — choosing the cheapest primitive collider when a prop is convex-ish, or decomposing concave props (arches, frames, L-brackets, furniture, terrain props) into tight compound convex hulls.

## Why Raw Visual Meshes & Single Convex Hulls Break 3D Physics

1. **Concave triangle meshes (`ConcavePolygonShape3D` / non-convex `MeshCollider`) cannot be dynamic**: In PhysX (Unity), Chaos (Unreal), and Jolt/GodotPhysics (Godot 4), non-convex trimesh colliders are restricted to static level geometry and are orders of magnitude slower than primitives or convex hulls.
2. **A single convex hull "shrink-wraps" concavities**: Wrapping an archway, doorway, L-shaped bracket, or chair in a single convex hull seals hollow openings shut (often wasting 50%–200%+ excess volume), creating invisible walls that block players and projectiles.
3. **Unity PhysX hard 255-triangle convex limit**: Unity's `MeshCollider` with `Convex = true` is strictly limited to **255 triangles** per hull; raw decimated meshes or high-poly hulls fail cooking or get silently re-hulled by PhysX.
4. **Engine import conventions differ**: Manually wiring dozens of `CollisionShape3D` nodes or `UCX_` meshes in the editor breaks on every reimport unless collision geometry follows each engine's native naming contract.

## Engine Collision Naming & Spec Reference

| Engine | Primitive / Static Naming | Convex Decomposition Naming | Key Constraint |
|---|---|---|---|
| **Godot 4** | `<Name>-colonly` (StaticBody3D + `ConcavePolygonShape3D`, removes visual mesh) | `<Name>_hull_00-convcolonly` (StaticBody3D + `ConvexPolygonShape3D`, removes visual mesh) | Suffixes (`-col`, `-convcol`, `-colonly`, `-convcolonly`) are case-insensitive and work with `-`, `$`, `_` when `nodes/use_node_type_suffixes` is enabled. |
| **Unreal Engine 5** | `UBX_<Mesh>_00` (Box), `USP_<Mesh>_00` (Sphere), `UCP_<Mesh>_00` (Capsule) | `UCX_<Mesh>_00`, `UCX_<Mesh>_01`, ... | Works in both FBX Static Mesh Pipeline and Interchange glTF (`Import Collision According to Mesh Name`); enable `One Convex Hull Per UCX` for pre-decomposed hulls. |
| **Unity (PhysX)** | `SphereCollider` < `CapsuleCollider` < `BoxCollider` (CPU cost order) | Child GameObjects `<Mesh>_Collider_00..N` under one root `Rigidbody` (Compound Collider) | Every `MeshCollider (Convex = true)` must have **<= 255 triangles** (use `--max-hull-tris 128` for safe headroom). |

## Setup & Dependencies

Requires Python 3.10+ with `numpy`, `scipy`, and `trimesh` (no external C++ boolean or triangulation binaries required):

```bash
pip install --user numpy scipy trimesh
```

Script path: `scripts/collider_pipeline.py`

## Workflow & CLI Reference

### 1. Evaluate Tightest Primitive Colliders (`fit-primitives`)
Always run `fit-primitives` first to test whether a cheap primitive (`Sphere`, `Capsule`, `AABB`, or `OBB`) already fits the mesh tightly before paying the runtime cost of convex hulls.

```bash
python3 scripts/collider_pipeline.py fit-primitives prop.glb \
  --primitive-threshold 0.65 \
  --out-json primitive_fit.json \
  --export-glb prop_prim_godot.glb \
  --engine godot
```

- Computes exact **AABB**, minimum-volume **OBB**, **Bounding Sphere**, and 100%-enclosing **Capsule** (tested across all OBB principal + world axes).
- Ranks primitives by **volume efficiency** (`mesh_volume / primitive_volume`), preferring cheaper physics shapes (`sphere < capsule < aabb < obb`) when within 5% efficiency.
- Recommends `primitive`, `single_convex_hull`, or `convex_decomposition` automatically.

### 2. Approximate Convex Decomposition & Engine Export (`decompose`)
For concave meshes (arches, hollow frames, vehicles, chairs, L-shapes), run `decompose`:

```bash
python3 scripts/collider_pipeline.py decompose arch.glb \
  --out-dir ./colliders_out \
  --name StoneArch \
  --engine all \
  --format glb \
  --threshold 0.05 \
  --max-hulls 16 \
  --max-hull-tris 128
```

**Algorithmic Pipeline (CoACD-inspired, 100% deterministic)**:
1. **Interior Solid Volume Tracking**: Samples deterministic interior voxels (for watertight meshes) to track exact additive sub-volumes across arbitrary recursive cuts without needing external boolean engines.
2. **Collision-Aware Concavity Metric**: Evaluates $C = \max(H_{\text{surface}\to\text{hull}} / D,\; k \cdot R_v / D)$ where $H$ is the exact max surface-to-hull half-space depth and $R_v = (3(V_{\text{hull}} - V_{\text{part}}) / 4\pi)^{1/3}$ ($k = 0.3$).
3. **Disconnected Component Separation**: Immediately splits newly disconnected pieces (e.g., two arch pillars once the top lintel is cut away) at zero search cost.
4. **Concavity-Driven Binary Plane Splitting**: Evaluates world, PCA, and 45° diagonal normals through the **deepest concave vertex** plus projection quantiles, selecting the cut that minimizes total child convex hull volume using a pure-NumPy triangle-plane clipper.
5. **Post-Merge Pass**: Re-merges touching sibling hulls whose combined concavity stays `<= --threshold` to keep hull count minimal.
6. **Triangle-Budget Capping**: Enforces `<= --max-hull-tris` (default `128`, hard-safe for Unity PhysX's `255` limit) via deterministic extreme-seeded farthest-point sampling + `scipy.spatial.ConvexHull`.

**Outputs in `--out-dir`**:
- `<Name>_godot.glb`: Visual mesh `<Name>` + `<Name>_hull_00-convcolonly` ...
- `<Name>_unreal.glb` (or `.obj` with `--format obj`): Visual mesh `<Name>` + `UCX_<Name>_00` ...
- `<Name>_unity.glb`: Visual mesh `<Name>` + `<Name>_Collider_00` ... (every hull `<= --max-hull-tris <= 255`)
- `colliders.json`: Full primitive fit report, per-hull vertices/tris/volume/bounds/engine node names, concavity before/after, `excess_volume_reduction_pct`, and `unity_physx_255_compliant` flag.

### 3. Self-Test Verification (`self-test`)
Synthesizes a watertight curved stone archway, verifies `fit-primitives`, runs `decompose`, tests high-poly triangle capping (`1280` -> `<= 128` tris), exports Godot/Unreal/Unity GLBs + `colliders.json`, and reloads every GLB to assert exact engine node names:

```bash
python3 scripts/collider_pipeline.py self-test
```

## Parameter Tuning Guide

- **`--threshold`** (default `0.05`): Lower (`0.02–0.03`) for tight architectural doorways/arches where players walk through openings; raise (`0.08–0.12`) for small background rubble/props to keep hull count low.
- **`--max-hulls`** (default `16`): Keep `<= 8` for dynamic rigidbodies (barrels, furniture, weapons) and `<= 16–32` for large static concave props.
- **`--max-hull-tris`** (default `128`): Use `64–128` for mobile/VR or dense physics scenes; never exceed `255` if targeting Unity PhysX.
- **`--collider-only`**: Pass this flag when your visual mesh is already in the engine and you only want standalone collision hull geometry.

## Verified References

- **Godot 4 Node Type Suffixes (`-col`, `-convcol`, `-colonly`, `-convcolonly`)**: https://docs.godotengine.org/en/stable/tutorials/assets_pipeline/importing_3d_scenes/node_type_customization.html
- **Unreal Engine FBX Static Mesh Pipeline (`UCX_`, `UBX_`, `USP_`, `UCP_`)**: https://dev.epicgames.com/documentation/unreal-engine/fbx-static-mesh-pipeline-in-unreal-engine
- **Unreal Engine Interchange Import Reference (glTF/FBX `Import Collision According to Mesh Name` & `One Convex Hull Per UCX`)**: https://dev.epicgames.com/documentation/unreal-engine/interchange-import-reference-in-unreal-engine
- **Unity MeshCollider Reference (255-triangle convex limit)**: https://docs.unity.com/en-us/engine/6000.6/manual/physics-section/physics-overview/collision-section/collider-shapes/mesh-colliders/class-mesh-collider
- **Unity Primitive & Compound Colliders**: https://docs.unity3d.com/6000.1/Documentation/Manual/primitive-colliders-introduction.html and https://docs.unity3d.com/6000.1/Documentation/Manual/compound-colliders-introduction.html
- **CoACD (SIGGRAPH 2022, Collision-Aware Approximate Convex Decomposition)**: https://github.com/SarahWeiii/CoACD
- **V-HACD (Voxelized Hierarchical Approximate Convex Decomposition, EOL in favor of CoACD)**: https://github.com/kmammou/v-hacd
