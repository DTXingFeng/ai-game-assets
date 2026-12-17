---
name: game-3d-humanoid-autorig
description: Pure-Python (zero GPU / zero Blender) 3D humanoid auto-rigging and glTF 2.0 skinning pipeline for static A-pose/T-pose AI meshes (.glb/.obj from Tripo, Meshy, Hunyuan3D). Places a standard 19-bone Mixamo/Godot 4 SkeletonProfileHumanoid/Unity Humanoid skeleton, computes smooth bone-capsule distance + Laplacian mesh-graph diffused skinning weights (JOINTS_0 uint16 + WEIGHTS_0 float32, top-4 strictly normalized to sum=1.0), writes exact column-major inverseBindMatrices, and optionally embeds procedural Idle and Walk glTF animations. Use when the user wants to auto-rig AI 3D characters, generate skinned humanoid GLB files, bind a 19-bone skeleton, add Idle/Walk animations, or prepare Tripo/Meshy/Hunyuan3D characters for Godot 4 Skeleton3D, Unity Humanoid, Unreal, or Blender (3D人形自动绑骨, AI角色自动骨骼绑定, glTF 2.0蒙皮导出, 19骨骼标准人形骨架, 拉普拉斯权重平滑, 逆绑定矩阵, 内置待机行走动画, Godot Skeleton3D, Unity Humanoid, Tripo/Meshy/Hunyuan3D角色绑骨).
---

# 3D Humanoid Auto-Rigging & glTF 2.0 Skinning Pipeline

Convert any static A-pose or T-pose AI-generated humanoid mesh (`.glb`, `.gltf`, `.obj`, `.ply`, `.stl` from Tripo, Meshy, Hunyuan3D, or Rodin) into a **spec-compliant skinned binary glTF 2.0 (`.glb`)** with a canonical 19-bone humanoid skeleton, smooth topology-aware skinning weights, exact `inverseBindMatrices`, and ready-to-play procedural `Idle` and `Walk` animations  -  with **zero GPU and zero Blender dependency**.

## Canonical 19-Bone Humanoid Skeleton

Follows the glTF 2.0 right-handed coordinate convention (**+Y up**, **+Z forward**, **+X character-left**, **-X character-right**) and matches **Godot 4 `SkeletonProfileHumanoid`**, **Unity Humanoid Avatar**, and **Mixamo** retargeting conventions:

```text
Hips
├── Spine → Chest
│   ├── Neck → Head
│   ├── LeftShoulder → LeftUpperArm → LeftLowerArm → LeftHand
│   └── RightShoulder → RightUpperArm → RightLowerArm → RightHand
├── LeftUpperLeg → LeftLowerLeg → LeftFoot
└── RightUpperLeg → RightLowerLeg → RightFoot
```

## Core Math & glTF 2.0 Skinning Architecture

1. **Grounding & Anatomical Joint Placement**:
   - Shifts the mesh bottom-center to `(0, 0, 0)` in `+Y` up space using torso-band X/Z medians.
   - Detects the crotch bifurcation slice (leg split around `x = 0`) and neck pinch slice (minimum X-width in `[0.78H, 0.87H]`).
   - Adapts arm joints (`UpperArm`, `LowerArm`, `Hand`) to both **A-pose** and **T-pose** by tracking extreme arm-tip extents and snapping the elbow to the local arm-slice centroid.
2. **Bone-Capsule Distance + Laplacian Mesh-Graph Weight Diffusion**:
   - Computes exact point-to-segment distances $d_{ij}$ from every vertex $v_i$ to all 19 bone capsules with cross-side lateral isolation (preventing left/right limb bleeding).
   - Initializes weights via $w_{ij} = (d_{ij} + \varepsilon)^{-4}$ ($\varepsilon = 0.014 H$), then runs `--smooth-iters` iterations of topology-aware graph diffusion $W \leftarrow (1 - \lambda) W + \lambda (D^{-1} A W)$ ($\lambda = 0.45$) so joint boundaries blend smoothly along the mesh surface without leaking across air gaps (such as A-pose hands near hips).
   - Retains the **top 4 influences per vertex** (`JOINTS_0` `UNSIGNED_SHORT` `VEC4`, `WEIGHTS_0` `FLOAT` `VEC4`) and strictly normalizes $\sum_{k=0}^{3} w_{i,k} = 1.0$ (within `< 1e-5` per vertex).
3. **Spec-Compliant glTF 2.0 Binary (`.glb`) Packing**:
   - Stores 4-byte-aligned `POSITION` (with `min`/`max`), `NORMAL`, `JOINTS_0`, `WEIGHTS_0`, optional `COLOR_0`, and triangle `indices`.
   - Emits a clean root node (`CharacterRoot`) with sibling `HumanoidMesh` (`mesh: 0, skin: 0`) and `Hips` skeleton hierarchy using parent-relative `translation` vectors.
   - Encodes all 19 `inverseBindMatrices` as **column-major `MAT4`** float32 matrices satisfying $M_{\text{world},j} \cdot M_{\text{invBind},j} = I_4$.
   - When `--add-demo-anim` is enabled, embeds looping `Idle` (2.4s breathing + subtle sway) and `Walk` (1.0s stride + counter-swinging arms + knee flexion + hip bob) clips using normalized `[x, y, z, w]` quaternions and `LINEAR` samplers.

## Setup & CLI Usage

Requires Python 3.10+ with `numpy`, `scipy`, and `trimesh`:

```bash
pip install --user numpy scipy trimesh
```

Script path: `scripts/humanoid_autorig.py`

### 1. Auto-Rig a Static Humanoid Mesh (`rig`)

```bash
python3 scripts/humanoid_autorig.py rig character.glb \
  --output-dir ./rigged_out \
  --add-demo-anim \
  --smooth-iters 4
```

Outputs in `--output-dir`:
- `rigged_humanoid.glb`: Ready-to-import skinned glTF 2.0 binary with 19-bone skeleton and optional `Idle` + `Walk` animations.
- `rig_manifest.json`: Full joint world positions, hierarchy table, weight normalization stats, and binary GLB validation results.

### 2. Self-Test Verification (`self-test`)

Synthesizes a 1.75m 3D A-pose humanoid mesh, runs `rig --add-demo-anim`, parses the binary `.glb` JSON and BIN chunks directly from raw bytes, and verifies 19 joints, `M * invBind == I`, per-vertex `sum(WEIGHTS_0) == 1.0`, and unit-quaternion animation tracks:

```bash
python3 scripts/humanoid_autorig.py self-test
```

## Engine Import & Retargeting Quick Setup

- **Godot 4 (`Skeleton3D`)**: Drop `rigged_humanoid.glb` into `res://`, open **Advanced Import Settings** → select `Skeleton3D` → assign a `BoneMap` with `SkeletonProfileHumanoid`. All 19 bone names auto-map directly; `AnimationPlayer` exposes `Idle` and `Walk` immediately.
- **Unity (`Humanoid` Avatar)**: Import `.glb` (via glTFast / UnityGLTF) → **Rig** tab → **Animation Type: Humanoid** → **Configure** (all 15 required Humanoid slots + `Chest`, `Neck`, `LeftShoulder`, `RightShoulder` map cleanly; click **Pose → Enforce T-Pose** if your source mesh is in A-pose).
- **Unreal Engine 5 / Blender**: Imports directly as a Skeletal Mesh / Armature with `Idle` and `Walk` clips ready for IK Retargeting or NLA editing.

## Optional GPU Deep-Learning Upgrade Paths (Non-Humanoid / Quadruped / Complex Creatures)

This skill is intentionally zero-GPU and optimized for **humanoid** characters in A-pose/T-pose. For arbitrary non-humanoid topologies (quadrupeds, dragons, spiders, mechanical articulated props, or extreme clothing/accessories), consider GPU-based neural rigging frameworks:

- **UniRig (`VAST-AI-Research/UniRig`, SIGGRAPH 2025)**: Unified autoregressive skeleton-tree and skinning-weight prediction model trained on Rig-XL / Articulation-XL2.0 for humans, animals, and arbitrary objects.
- **Make-It-Animatable (`jasongzy/Make-It-Animatable`, CVPR 2025 Highlight)**: Fast (<1s on GPU) neural joint, pose, and blend-weight predictor for diverse stylized humanoid characters and 3D Gaussian Splats.

## Verified References

- **Khronos glTF 2.0 Specification (Skinning, `inverseBindMatrices`, `JOINTS_0`/`WEIGHTS_0`, Animations)**: https://github.khronos.org/glTF-Tutorials/gltfTutorial/gltfTutorial_020_Skins.html
- **Godot 4 `SkeletonProfileHumanoid` Class Reference**: https://docs.godotengine.org/en/stable/classes/class_skeletonprofilehumanoid.html
- **Godot 4 Retargeting 3D Skeletons Guide**: https://docs.godotengine.org/zh-cn/4.3/tutorials/assets_pipeline/retargeting_3d_skeletons.html
- **VAST-AI-Research/UniRig (SIGGRAPH 2025)**: https://github.com/VAST-AI-Research/UniRig
- **jasongzy/Make-It-Animatable (CVPR 2025 Highlight)**: https://github.com/jasongzy/Make-It-Animatable
