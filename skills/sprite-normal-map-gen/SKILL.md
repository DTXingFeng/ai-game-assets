---
name: sprite-normal-map-gen
description: Deterministic stylized normal/height/specular map estimation from sprite silhouette and luminance, with alpha padding, per-frame isolation and engine conventions. Prefer valid supplied normal maps; single-image estimates are not true surface geometry. (2D法线, 精灵法线, SpriteFrames)
---

# 2D Sprite Normal Map Generator

## Selection policy

Use supplied normal maps when valid. A single sprite does not determine the actual surface geometry. This pipeline is useful for consistent stylized bevel/height normals or fallback when authored maps are unavailable. Verify under directional lighting. See [skill lifecycle policy](../../docs/skill-management.md).


Generate crisp tangent-space normal maps (plus optional height and specular masks) from any 2D sprite, tile, or sprite sheet so flat AI-generated 2D assets react realistically to dynamic point/directional lights in Godot (`CanvasTexture` + `PointLight2D`) and Unity URP 2D (`_NormalMap`).

Based on community techniques from `Hugo-Dz/spritefusion-sprite-normals`, `azagaya/laigter`, and SpriteCook's outline-to-normal pipeline.

## When to Use

- Adding dynamic torchlight, day/night cycles, or spell illumination to 2D/HD-2D AI-generated sprites and tiles.
- Generating normal maps for animation sprite sheets without adjacent frames bleeding bevels into each other.
- Producing matching height/parallax and specular masks alongside a normal map from a single diffuse PNG.
- Fixing flat or inverted-volume normal maps caused by naive Sobel filters on pixel art.

## Core Principle: Silhouette Bevel + Micro-Detail

Running a plain Sobel filter on a 2D sprite's color produces flat interiors and noisy outlines. Instead, this workflow builds a hybrid height field:

1. **Transparent Edge Padding (Critical)**: Always pad the sprite (or each isolated `--frame-size WxH` sheet cell) by transparent pixels before computing the distance transform. Without padding, pixels touching the canvas border fail to register as edges and lose their 3D bevel.
2. **Quarter-Circle Silhouette Bevel**: Run an exact Euclidean Distance Transform (EDT) from transparent pixels and shape the first `bevel-width` pixels with a quarter-circle curve (`sqrt(2t - t^2)`), creating a rounded 3D-like volume that is steep at the rim and smoothly flat across the interior.
3. **Luminance Micro-Detail**: Mix in a controlled fraction (`--detail-weight`) of the sprite's luminance (with optional subtle smoothing `--smooth`) so painted folds, armor plates, and bricks catch light without overpowering the silhouette volume.
4. **Tangent-Space Encoding**: Compute X/Y surface slopes via a Scharr filter, normalize `(nx, ny, nz)` to unit length, and encode to RGB (`(128, 128, 255)` = flat facing camera). Supports both `--format opengl` (`+Y` up) and `--format directx` (`-Y` down).

## Workflow

### Step 1: Generate a Normal Map for a Single Sprite

```bash
python3 scripts/sprite_normals.py generate \
  --input knight.png \
  --output knight_n.png \
  --bevel-width 6 \
  --bevel-height 10.0 \
  --detail-weight 0.25 \
  --smooth 0.8
```

- `--bevel-width`: Rim width in pixels (`3-6` for crisp 16-32px pixel art, `10-20` for HD/hand-painted sprites).
- `--detail-weight`: `0.15-0.30` keeps clean pixel-art volume; `0.40-0.65` emphasizes painted surface texture.
- `--format`: `opengl` (default, standard `+Y` up) or `directx` (flips green channel `-Y` for engines expecting downward `+Y`).
- Optional extra outputs: `--height-out knight_h.png` and `--specular-out knight_s.png`.

### Step 2: Process an Animated Sprite Sheet (Per-Frame Isolation)

For uniform grid sprite sheets, pass `--frame-size WxH` so each frame is isolated and padded independently before EDT:

```bash
python3 scripts/sprite_normals.py generate \
  --input walk_sheet.png \
  --output walk_sheet_n.png \
  --frame-size 32x32 \
  --bevel-width 5
```

### Step 3: Batch Process a Folder

```bash
python3 scripts/sprite_normals.py batch \
  --input-dir sprites/ \
  --output-dir sprites_normals/ \
  --bevel-width 6
```

### Step 4: Engine Integration (Godot 4 & Unity 2D)

- **Disable sRGB** on normal map imports (normal maps are linear data textures, not color images), and keep texture filter on **Nearest** for pixel art.
- **Godot 4**: Assign a `CanvasTexture` to `Sprite2D` (`Diffuse` = sprite, `Normal Texture` = `*_n.png`), add a `PointLight2D` (height ~24-32px) and `CanvasModulate` for ambient shadow. For crisp pixel-art light bands instead of smooth gradients, quantize `NdotL` in a `light()` shader pass into 5-6 discrete steps.
- **Unity URP 2D**: Open Sprite Editor -> Secondary Textures -> add `_NormalMap` pointing to `*_n.png`, and use a 2D Lit material.

## Validation

Run the built-in self-test to verify padded EDT beveling, border-touching edge accuracy, sprite-sheet frame isolation, OpenGL/DirectX green-channel flipping, and unit-length normal vectors:

```bash
python3 scripts/sprite_normals.py self-test
```

Expected output: `SELF-TEST PASSED` with verified unit-vector norms and directional normal checks.

## Gotchas

- **Opaque full-bleed tiles (grass, stone floors)**: Since opaque tiles have no transparent silhouette, set `--bevel-width 0` and raise `--detail-weight 1.0 --strength 2.5` so normals derive purely from surface luminance detail.
- **Sprite sheets without `--frame-size`**: If frames touch each other without transparent gaps, omitting `--frame-size` causes neighboring frames to merge in the distance transform.
- **Inverted lighting top vs. bottom**: If light from above illuminates the bottom edge instead of the top edge, re-export with `--format directx` (flips the green Y channel).
