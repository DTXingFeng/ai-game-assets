---
name: game-color-lut-pipeline
description: Generate engine-ready 3D color grading LUTs (256x16 and 1024x32 horizontal strip PNGs + Adobe .cube v1.0) and unify disparate AI-generated game assets (sprites, tiles, backgrounds, 3D textures) under one cohesive art direction for Godot 4 WorldEnvironment, Unreal Engine Post-Process Volumes, and Unity URP/HDRP Color Lookup. Uses perceptual CIE L*a*b* Reinhard color transfer, linear-space 3-way Lift/Gamma/Gain, ACES Narkowicz filmic tone mapping, and exact 8-corner trilinear interpolation with alpha preservation. Use when the user wants to generate neutral or graded 3D LUTs, match game asset colors to concept art, unify mixed AI art palettes across sprites/levels, convert between .cube and 256x16/1024x32 PNG LUT strips, apply ACES filmic color grading, or preview/batch-grade game assets with a LUT (游戏3D LUT调色生成, 跨资产画风与色调统一, 概念图吸色配色, Godot 4颜色校正LUT, Unreal后期LUT, Unity URP/HDRP Color Lookup, .cube转256x16长条贴图, Reinhard Lab色彩迁移, ACES电影色调映射, 批量资产调色预览).
---

# 3D Color Grading LUT & Cross-Asset Style Palette Unification Pipeline

Generate neutral and style-matched **3D Look-Up Tables (LUTs)** in both horizontal strip PNG (`256×16`, `1024×32`) and **Adobe `.cube` v1.0** formats so disparate AI-generated sprites, tilesets, backgrounds, and 3D textures share one cohesive art direction in **Godot 4**, **Unreal Engine**, and **Unity URP/HDRP**.

## Core Technical Principles

1. **Standardized 3D LUT Lattice & Strip Layout (`256×16` / `1024×32` + `.cube`)**
   - A 3D LUT of edge size $N$ stores an $N \times N \times N$ RGB cube (`N = 16` → `256×16` strip for Godot 4 & Unreal Engine; `N = 32` → `1024×32` strip for Unity URP/HDRP).
   - **Horizontal Strip Layout**: $N$ tiles of size $N \times N$ laid out left-to-right where:
     - $x = b \cdot N + r$ (Blue selects the tile left-to-right; Red increases left-to-right within each tile)
     - $y = g$ (Green increases top-to-bottom)
   - **Zero-Quantization Identity for $N = 16$**: Because $255 / 15 = 17$ is an exact integer, an 8-bit `256×16` neutral identity PNG reproduces every lattice coordinate with **0.0 quantization error**.
   - **Adobe `.cube` Specification v1.0**: Writes ASCII LF-terminated (`\n`) files with `TITLE`, `LUT_3D_SIZE N`, `DOMAIN_MIN 0.0 0.0 0.0`, `DOMAIN_MAX 1.0 1.0 1.0`, and $N^3$ RGB rows ordered with **Red fastest, Green middle, Blue slowest**.

2. **Perceptual CIE $L^*a^*b^*$ Reinhard Color Transfer (Concept-Art Style Unification)**
   - Converts sRGB lattice points via IEC 61966-2-1 linearization and CIE D65 XYZ into perceptual **CIE $L^*a^*b^*$**, decorrelating luminance ($L^*$) from chromaticity ($a^*, b^*$).
   - Computes mean ($\mu$) and standard deviation ($\sigma$) from the reference concept art (and optional source screenshot/asset, or a calibrated neutral natural-image prior when `--source` is omitted), transferring chromaticity via clamped Reinhard scaling:
     $$c' = (c - \mu_s) \cdot \operatorname{clip}\!\left(\frac{\sigma_t}{\sigma_s},\, 0.35,\, 2.2\right) + \mu_t$$
   - Blends transferred $L^*$ with original $L^*$ via `--luma-strength` (default `0.35`) so overall mood shifts cleanly toward the concept art while preserving scene exposure, silhouette contrast, and readability.

3. **Linear-Space 3-Way Lift / Gamma / Gain & ACES Narkowicz Filmic Curve**
   - **3-Way Grading (Linear RGB)**: Applies shadow `lift` (fading out toward peak white as $\text{lift}\cdot(1-c)$), highlight `gain` multiplier, and midtone `gamma` power $c^{1/\gamma}$.
   - **ACES Narkowicz (2016) Filmic Tone Mapping**: Optional `--aces` flag applies the real-time filmic fit in linear RGB before sRGB re-encoding:
     $$f(x) = \operatorname{clamp}\!\left(\frac{x(2.51x + 0.03)}{x(2.43x + 0.59) + 0.14},\, 0,\, 1\right)$$
   - **Strength Blending**: Linearly blends the graded LUT against the neutral identity LUT via `--strength` (`0.0` = neutral identity, `1.0` = full grade).

4. **Exact 8-Corner Trilinear Interpolation & Alpha Preservation**
   - `apply` evaluates any `.png` horizontal strip or `.cube` file over single images or asset folders using exact 8-corner trilinear interpolation in normalized domain space, leaving RGBA alpha channels bit-identical (`0.0` alpha error) for 2D sprites and UI icons.

## CLI Usage

Script location: `scripts/lut_pipeline.py` (requires `numpy`, `scipy`, `Pillow`).

### 1. Generate Neutral Identity 3D LUTs
```bash
# Godot 4 / Unreal Engine (256x16 strip + 16^3 .cube)
python3 scripts/lut_pipeline.py identity \
  --size 16 \
  --out-png neutral_256x16.png \
  --out-cube neutral_16.cube

# Unity URP / HDRP (1024x32 strip + 32^3 .cube)
python3 scripts/lut_pipeline.py identity \
  --size 32 \
  --out-png neutral_1024x32.png \
  --out-cube neutral_32.cube
```

### 2. Match Concept-Art Style & Bake Engine LUTs
```bash
python3 scripts/lut_pipeline.py match-style \
  --reference concept_art_sunset.png \
  --source raw_level_screenshot.png \
  --size 16 \
  --strength 0.90 \
  --luma-strength 0.35 \
  --lift "0.01,0.0,-0.01" --gamma "1.02,1.0,0.98" --gain "1.05,1.0,0.95" \
  --aces \
  --out-png sunset_lut_256x16.png \
  --out-cube sunset_lut_16.cube \
  --preview-out graded_preview.png
```
Omit `--source` to build a general-purpose biome LUT calibrated against a neutral natural-image Lab prior.

### 3. Preview or Batch-Bake LUT onto Assets
```bash
# Single image
python3 scripts/lut_pipeline.py apply \
  --lut sunset_lut_256x16.png \
  --input hero_sprite.png \
  --output hero_sprite_graded.png \
  --strength 1.0

# Entire asset folder (preserves alpha channels)
python3 scripts/lut_pipeline.py apply \
  --lut sunset_lut_16.cube \
  --input ./raw_sprites/ \
  --output ./graded_sprites/
```

### 4. Verify Pipeline via Built-In Self-Test
```bash
python3 scripts/lut_pipeline.py self-test
```
Verifies `0.0` identity round-trip error on both `256×16` PNG and `.cube`, builds a warm-sunset LUT from a synthetic concept-art reference, applies it to a cool-blue RGBA test image, confirms substantial CIE Lab $\Delta E$ reduction with `>0.95` luminance structure correlation and `0.0` alpha error, and prints `SELF-TEST PASSED` with JSON metrics.

## Engine Integration Checklist

- **Godot 4 (`WorldEnvironment`)**: Import the `256×16` PNG with **Compress Mode = Lossless** and **Mipmaps = Off** (or import as `Texture3D` with `Horizontal = 16, Vertical = 1`), enable **Adjustments → Enabled** on the `Environment` resource, and assign the LUT to **Color Correction**. Note: Godot 4 Color Correction operates in LDR after tonemapping.
- **Unreal Engine (Post-Process Volume)**: Import the `256×16` PNG, open it in the Texture Editor, and set **Mip Gen Settings = NoMipMaps** and **Texture Group = Color Lookup Table** (disables sRGB/compression artifacts). Enable **Color Grading → Global → Color Grading LUT** on your Post-Process Volume and tune **Color Grading LUT Intensity**.
- **Unity URP / HDRP (`Color Lookup`)**:
  - **URP**: Import the `1024×32` PNG strip with **sRGB (Color Texture) = Off**, **Generate Mip Maps = Off**, **Filter Mode = Bilinear**, and **Compression = None**. Add a **Color Lookup** override to your Volume and assign the texture + **Contribution**.
  - **HDRP**: Set **Grading LUT Size = 32** in the HDRP Asset and import either the `1024×32` strip or `.cube` LUT directly into the **Color Lookup** Volume override.

## References

- Godot Engine 4 Environment and Post-Processing (WorldEnvironment Color Correction LUT): https://docs.godotengine.org/en/stable/tutorials/3d/environment_and_post_processing.html
- Godot Engine 4 `Environment` Class Reference: https://docs.godotengine.org/ja/stable/classes/class_environment.html
- Unreal Engine Documentation — Using Look-up Tables for Color Grading (`256×16` / `16×16×16`): https://dev.epicgames.com/documentation/unreal-engine/using-lookup-tables-for-color-grading-in-unreal-engine
- Unity URP Manual — Color Lookup Override Reference: https://docs.unity3d.com/6000.2/Documentation/Manual/urp/post-processing-color-lookup.html
- Unity HDRP Manual — Create an LUT in Adobe Photoshop (`Grading LUT Size = 32`): https://docs.unity3d.com/Packages/com.unity.render-pipelines.high-definition@16.0/manual/LUT-Authoring-Photoshop.html
- Adobe Systems (2013), *Cube LUT Specification Version 1.0*: https://kono.phpage.fr/images/a/a1/Adobe-cube-lut-specification-1.0.pdf
- Reinhard, Ashikhmin, Gooch & Shirley (IEEE CG&A 2001), *Color Transfer between Images*: https://home.cis.rit.edu/~cnspci/references/dip/color_transfer/reinhard2001.pdf
- Krzysztof Narkowicz (2016), *ACES Filmic Tone Mapping Curve*: https://knarkowicz.wordpress.com/2016/01/06/aces-filmic-tone-mapping-curve/
- Open-Source Reference (`colour-science` IRIDAS/Adobe `.cube` I/O): https://colour.readthedocs.io/en/v0.4.3/_modules/colour/io/luts/iridas_cube.html
- Open-Source Reference (`bjzhou/3dlut-creator`): https://github.com/bjzhou/3dlut-creator
- Open-Source Reference (`jschw/Reverse-LUT-Estimator`): https://github.com/jschw/Reverse-LUT-Estimator
