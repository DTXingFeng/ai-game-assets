---
name: game-2d-parallax-pipeline
description: Convert AI-generated 2D side-scroller backgrounds and environment layers into horizontally seamless tileable parallax strips with physically inspired Beer-Lambert atmospheric depth grading, plus ready-to-use Godot 4 Parallax2D (.tscn) scenes and Unity 2D Parallax JSON configs. Uses 1D horizontal Efros-Freeman DP minimum-error vertical seam carving (preserving sky/ground horizon and alpha silhouettes on midground/foreground layers), 2-band frequency-separated color matching, periodic-safe width alignment, and depth-based scroll_scale curves. Use when the user wants to make 2D side-scroller backgrounds loop seamlessly horizontally, fix parallax seam jumps, grade distant layers with atmospheric haze/fog, assemble multi-layer 2D parallax scenes, or export Godot 4 Parallax2D .tscn or Unity parallax setups (2D横版视差背景, 水平无缝循环背景, 视差多层拼接, 大气透视雾效分级, Godot Parallax2D场景导出, Unity 2D视差配置, 1D接缝雕刻, 保持地平线和透明通道).
---

# 2D Horizontal Seamless Parallax Environment Pipeline

For measured in-scene transform, placement and layer-local lighting checks, use [game-2d-scene-qa](../game-2d-scene-qa/SKILL.md). Seam preparation alone cannot verify camera motion.

Turn raw AI-generated side-scroller backgrounds (sky, distant mountains, midground forests, foreground foliage) into **horizontally seamless**, **atmospherically graded**, engine-ready 2D parallax layers for **Godot 4 (`Parallax2D`)** and **Unity 2D**.

## Core Technical Principles

1. **1D Horizontal-Only Seamless Wrapping (Horizon-Preserving)**
   - Unlike 2D tileable ground textures, side-scroller backgrounds must **only** wrap horizontally (`X`-axis) so the sky stays at the top and the ground stays at the bottom.
   - Extracts right overlap strip `A = img[:, W-ov:W]` and left overlap strip `B = img[:, 0:ov]`, then computes a minimum-error vertical cut `seam[y]` via **Efros & Freeman (SIGGRAPH 2001)** dynamic programming.
   - **Alpha-Aware Cost Function**: Uses premultiplied RGB error plus a heavy alpha-mismatch penalty (`alpha_weight = 3.0`) so the vertical cut naturally routes through transparent sky gaps between trees/peaks instead of slicing silhouettes.
   - **Color-Drift Matching without Ghosting**:
     - Opaque layers (sky/backdrops) use a **2-band frequency-separated blend** (wide cosine ramp on low frequencies to remove left-to-right lighting/color drift + narrow DP-cut feather on high frequencies to keep clouds/stars crisp).
     - Alpha-transparent layers (mountains/trees) compute a vertically smoothed per-row seam color bias across visible pixels and blend strictly in premultiplied alpha along the narrow DP cut.
   - **Periodic-Safe Resampling**: When restoring original width or aligning layers to a common width, each seamless strip is tiled `3×` horizontally before Lanczos resampling and center-cropped—eliminating boundary filter bleed.

2. **Physically Inspired Atmospheric Depth Grading (Beer-Lambert Law)**
   - Farther layers fade toward the sky horizon color via exponential transmittance:
     $$T(d) = e^{-\sigma \cdot d}, \quad C_{\text{out}} = C_{\text{graded}} \cdot T(d) + C_{\text{fog}} \cdot (1 - T(d))$$
   - Combines exponential fog in-scattering with perceptual luminance desaturation, contrast compression toward mid-luminance, and optional vertical horizon mist pooling (`--height-fog`), while leaving the alpha channel untouched.

3. **Engine-Ready Scene & Config Export**
   - **Godot 4 (`Parallax2D`, format=3 `.tscn`)**:
     - Computes non-linear depth `scroll_scale.x` (e.g., `0.05` sky → `0.85` near foreground) and sets `repeat_size = Vector2(width, 0)` (Y=0 disables vertical repeat).
     - Sets `centered = false` on every `Sprite2D` child so the top-left aligns with `(0, 0)` (required by Godot 4's `Parallax2D` infinite repeat canvas).
     - Supports `--pixel-art` (`texture_filter = 1` Nearest) and configurable `repeat_times` (default `2`) to prevent edge gaps during camera zoom-out.
   - **Unity 2D (`unity_parallax.json`)**:
     - Exports ordered `sorting_order`, `z_depth`, `scroll_scale_x`, `unity_parallax_effect` (`1.0 - scroll_scale_x` for standard Unity camera-follow parallax scripts), and `repeat_width_units` (`width / pixels_per_unit`).

## CLI Usage

Script location: `scripts/parallax_pipeline.py` (requires `numpy`, `scipy`, `Pillow`).

### 1. Make a Single Layer Horizontally Seamless
```bash
python3 scripts/parallax_pipeline.py make-horizontal-seamless \
  input_layer.png output_seamless.png \
  --overlap-ratio 0.20 --feather-px 4 --alpha-weight 3.0
```
Add `--no-preserve-width` to keep the natural post-overlap width (`W - ov`) without resampling.

### 2. Apply Atmospheric Depth Grading
```bash
python3 scripts/parallax_pipeline.py grade-depth \
  mid_mountains.png mid_mountains_graded.png \
  --depth 0.55 --fog-color "#a8c4e0" --fog-density 1.2 \
  --desaturate 0.35 --contrast-falloff 0.25 --height-fog 0.2
```

### 3. Assemble Full Multi-Layer Scene (Godot 4 + Unity)
Pass layers ordered **farthest → nearest**:
```bash
python3 scripts/parallax_pipeline.py assemble \
  --layers sky.png far_mountains.png mid_forest.png near_trees.png \
  --output-dir ./export_parallax \
  --overlap-ratio 0.20 --fog-density 1.1 \
  --min-scale 0.05 --max-scale 0.85 \
  --res-prefix "res://assets/parallax" \
  --pixels-per-unit 100
```
Outputs in `--output-dir`:
- `layer_00_<name>.png`, `layer_01_<name>.png`, ... (aligned, horizontally seamless, depth-graded RGBA PNGs)
- `parallax_scene.tscn` (Godot 4.3+ `Parallax2D` scene)
- `unity_parallax.json` (Unity 2D parallax layer manifest)

### 4. Verify Pipeline via Built-In Self-Test
```bash
python3 scripts/parallax_pipeline.py self-test
```
Synthesizes a 3-layer side-scroller scene (sky + alpha mountains + alpha trees) with harsh horizontal seam discontinuities, runs `assemble`, and validates >70% wrap discontinuity reduction, alpha preservation, and valid Godot 4 `.tscn` + Unity JSON output.

## Engine Integration Checklist

- **Godot 4.3+**: Copy the output folder to match `--res-prefix` (e.g., `res://parallax/`), open `parallax_scene.tscn`, and ensure your `Camera2D` viewport width is `<= repeat_size.x` (or increase `--repeat-times` for zoomed-out cameras).
- **Unity 2D**: Import layer PNGs with **Wrap Mode = Repeat** and matching `Pixels Per Unit`, assign `sorting_order` from `unity_parallax.json`, and drive each layer's `SpriteRenderer` with `unity_parallax_effect` and `repeat_width_units`.

## References
- Godot Engine `Parallax2D` Class Reference: https://docs.godotengine.org/en/stable/classes/class_parallax2d.html
- Godot Engine 2D Parallax Tutorial: https://docs.godotengine.org/en/stable/tutorials/2d/2d_parallax.html
- Godot Engine TSCN File Format: https://docs.godotengine.org/en/latest/engine_details/file_formats/tscn.html
- Efros & Freeman (SIGGRAPH 2001), *Image Quilting for Texture Synthesis and Transfer*: https://people.eecs.berkeley.edu/~efros/research/quilting/quilting.pdf
- Okano et al. (SIGGRAPH 2022), *Parallax Background Texture Generation*: https://github.com/diceyecid/Parallax-Background-Generation
- Wronski (SIGGRAPH 2014), *Volumetric Fog* (Beer-Lambert transmittance): https://bartwronski.com/wp-content/uploads/2014/08/bwronski_volumetric_fog_siggraph2014.pdf
- Unity 2D Infinite Parallax Reference: https://github.com/Suvitruf/unity-parallax
