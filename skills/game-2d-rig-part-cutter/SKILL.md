---
name: game-2d-rig-part-cutter
description: Package independent RGBA layers losslessly for Spine and Godot Skeleton2D; audit explicit joint probes and prepare parts using masks/pivots and deterministic joint-cap overlap. Automatic six-part silhouette cutting is a limited fallback for clean A/T poses; prefer existing layers or model-assisted segmentation. (2D骨骼拆件, 防露缝, Spine, Godot)
---

# 2D Character Skeletal Part Cutter & Spine / Godot Skeleton2D Exporter

## Selection policy

Prefer supplied layers, explicit masks and pivots, or model-assisted part identification for actual characters. For independently painted layers, use [lossless layer export and explicit socket checks](references/authored-layers.md) instead of re-cutting or filling pixels. Use deterministic joint-cap processing only when cutting flattened data. The six-part humanoid silhouette heuristic is a fallback for clean A/T poses; occluded geometry requires separate reconstruction and visual validation. See [skill lifecycle policy](../../docs/skill-management.md).


Convert a single transparent RGBA 2D character sprite into **animation-ready skeletal cutout parts** with **circular joint-cap overlap padding**, ready for direct import into **Spine (`skeleton.json`)** and **Godot 4 (`Skeleton2D` / `Bone2D` `.tscn`)**.

## Core Technical Principles

1. **Anatomical Silhouette Partitioning & Custom Mask Support**
   - **`--preset humanoid`** is designed for clean **A-pose / T-pose** character silhouettes: it automatically locates the symmetry axis, narrowest neck row, central crotch/pelvis split, and upper-torso shoulder band (clamped to `[neck, neck + 0.36 * torso_h]` so hanging garments cannot drag shoulder pivots below the hips), partitioning the character into 6 parts (`torso`, `head`, `arm_l`, `arm_r`, `leg_l`, `leg_r`) with ground-anchored `root`.
   - **`--parts-json`** is **strongly recommended for posed characters with overlapping props** (raised weapons, round shields, flowing capes, quadrupeds, mechs, multi-segment limbs): supply per-part mask PNGs, polygons, or bounding boxes with exact anatomical joint pivots, topologically sorted so parents always precede children.

2. **Circular Joint-Cap Overlap Extension (reduces seam gaps)**
   - Slicing a limb along a straight line exposes triangular gaps as soon as the limb rotates around its joint pivot.
   - At every child joint pivot `(px, py)`, the pipeline estimates local proximal limb thickness (or uses `--joint-radius`), synthesizes a smooth radial anti-aliased circular cap constrained inside the parent socket envelope (so the rest-pose silhouette stays clean), and fills extended cap pixels via **Euclidean nearest-interior RGB dilation** (`scipy.ndimage.distance_transform_edt`) with mild interior smoothing—reducing seam tears and dark alpha fringes; confirm on actual poses.

3. **Coordinate-Accurate Dual Engine Export**
   - **Spine JSON (`skeleton.json`, Spine 3.8+/4.x compatible)**:
     - Converts image pixel coordinates (`+Y` down) into Spine's **`+Y` up** world space anchored at `root = (0, 0)`.
     - Emits parent-before-child `bones` with parent-relative `(x, y)` offsets and bone `length`, back-to-front `slots` (`arm_l`, `leg_l`, `leg_r`, `torso`, `head`, `arm_r`), and `default` skin region `attachments` with bone-relative `(x, y, width, height)` matching every trimmed part PNG.
   - **Godot 4 (`character_rig.tscn`, `format=3`)**:
     - Builds a `Node2D` → `Skeleton2D` → nested `Bone2D` hierarchy in Godot's native `+Y` down coordinate space, writing explicit `position`, `rest = Transform2D(1, 0, 0, 1, dx, dy)`, `auto_calculate_length_and_angle = false`, `length`, and `bone_angle`.
     - Attaches a `Sprite2D` child to each `Bone2D` with `offset = Vector2(cx - px, cy - py)` so rotating the bone pivots around the exact anatomical joint, and assigns `z_index` from the back-to-front draw order so layering stays independent of the bone hierarchy.

## CLI Usage

Script location: `scripts/rig_part_cutter.py` (requires `numpy`, `scipy`, `Pillow`).

### 1. Automatic Humanoid Cutout & Dual Export
```bash
python3 scripts/rig_part_cutter.py cut character.png \
  --output-dir ./export_rig \
  --preset humanoid \
  --feather-px 1.5 \
  --res-prefix "res://assets/hero_rig"
```
Add `--pixel-art` to set `texture_filter = 1` (Nearest) on all Godot `Sprite2D` nodes, or `--joint-radius 16` to override the automatic circular joint-cap radius.

### 2. Custom Multi-Part Rig via `--parts-json`
```bash
python3 scripts/rig_part_cutter.py cut boss_character.png \
  --output-dir ./export_boss \
  --parts-json boss_parts.json
```
Example `boss_parts.json`:
```json
{
  "root_pivot": [256, 480],
  "parts": [
    {"name": "torso", "parent": "root", "pivot": [256, 300], "draw_order": 2, "mask": "masks/torso.png", "apply_joint_cap": false},
    {"name": "upper_arm_r", "parent": "torso", "pivot": [310, 180], "draw_order": 3, "polygon": [[300,165],[380,175],[375,235],[300,225]]},
    {"name": "forearm_r", "parent": "upper_arm_r", "pivot": [372, 205], "draw_order": 4, "bbox": [365, 190, 460, 250]}
  ]
}
```

### 3. Output Artifacts
In `--output-dir`:
- `parts/<part>.png` — trimmed RGBA part PNGs with circular joint-cap overlap and clean zero-alpha backgrounds
- `skeleton.json` — Spine-compatible skeleton data (`skeleton`, `bones`, `slots`, `skins`)
- `character_rig.tscn` — Godot 4 `Skeleton2D` / `Bone2D` / `Sprite2D` scene
- `rig_manifest.json` — bounding boxes, pivots, joint radii, and overlap pixel metrics

### 4. Built-In Self-Test
```bash
python3 scripts/rig_part_cutter.py self-test
```
Synthesizes a 256×320 RGBA humanoid sprite, runs `cut --preset humanoid`, verifies all 6 part PNGs, confirms non-zero joint-cap overlap pixels and ≥95% combined pivot coverage under ±45° limb rotations on the fixture; verifies independent-layer pixel preservation and rejects disconnected joints even when parent-only union coverage is 100%, validates Spine JSON hierarchy/attachments and Godot 4 `.tscn` `Skeleton2D`/`Bone2D`/`Sprite2D` structure, and prints `SELF-TEST PASSED` with JSON metrics.

## References
- Spine JSON Export Format Specification: http://esotericsoftware.com/spine-json-format
- EsotericSoftware Official Export Scripts: https://github.com/EsotericSoftware/spine-scripts
- Godot 4 `Skeleton2D` Class Reference: https://docs.godotengine.org/en/stable/classes/class_skeleton2d.html
- Godot 4 `Bone2D` Class Reference: https://docs.godotengine.org/en/stable/classes/class_bone2d.html
- Godot 4 2D Skeletons Tutorial: https://docs.godotengine.org/en/4.4/tutorials/animation/2d_skeletons.html
- Godot Cutout Animation Guide (Pivots & Draw Order): https://docs.godotengine.org/en/3.0/tutorials/animation/cutout_animation.html
- Open-Source 2D Cutout Rigging Pipelines: https://github.com/firebound/proscenio and https://github.com/brunocpf/spritekiln
