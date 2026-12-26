---
name: pbr-material-extractor
description: CPU-only single-image PBR material estimation fallback and engine channel packing (albedo, normal, height, roughness, metallic, AO, ORM, MaskMap). Prefer existing or specialist-generated maps; inferred material properties are not measured. Validate under relighting. (PBR材质估计, 贴图通道打包)
---

# Single-Image 3D PBR Material Extractor & Channel Packer

## Selection policy

Prefer existing PBR maps or a suitable specialized material model with known provenance. Single-image luminance cannot uniquely recover physical albedo, depth, roughness or metallicity: these are estimated maps, not measured material properties. Keep the CPU extractor as an explicitly selected fallback and verify relighting and channel conventions; do not overwrite good source maps. See [skill lifecycle policy](../../docs/skill-management.md).


Turn any single AI-generated surface texture or photograph into a candidate 3D PBR material set and engine-packed channel maps using local `numpy`, `scipy`, and `PIL` signal processing — no GPU or cloud API required.

## Core Engineering Workflow

1. **Frequency-Separation De-Lighting (Estimated Albedo)**
   - Converts sRGB input to linear RGB (IEC 61966-2-1) and separates multiplicative illumination in the log-luminance domain using a wrap-aware wide Gaussian field.
   - Neutralizes baked directional lighting gradients and vignetting while applying a uniform linear gain ratio across RGB channels to preserve surface hue/chromaticity.
2. **Multi-Scale Height / Displacement Estimation**
   - Combines fine, medium, and coarse band-pass luminance scales from the de-lit linear surface, robustly normalized via 1st–99th percentile range mapping.
   - Supports `--invert-height` for the classic "white grout test" (e.g., brick or tile surfaces where bright mortar lines should recess inward).
3. **Multi-Scale Scharr Tangent-Space Normal Map**
   - Evaluates surface gradients with rotationally symmetric 3×3 Scharr kernels across three spatial scales using periodic (`wrap`) boundary conditions for seamless textures.
   - Exports exact unit-length normals ($Z > 0$) in either **OpenGL (`+Y` up)** convention (Godot, Unity, Blender, glTF) or **DirectX (`-Y` up)** convention (Unreal Engine, Fab default).
4. **Cavity-Based Ambient Occlusion (AO)**
   - Computes multi-radius local concavity ($\max(0, \bar{H}_r - H)$) plus steep-slope occlusion to darken crevices while keeping flat surfaces and ridges near `1.0`.
5. **Material-Preset Roughness & Metallic Estimation**
   - Derives microfacet roughness from local high-frequency surface variance and cavity depth, mapped to physically grounded preset ranges (`auto`, `stone`, `metal`, `wood`, `fabric`).
   - Estimates metallic masks for `metal` and `auto` (mixed dielectric/metal surfaces) using low-saturation, high-reflectance, smooth-surface cues.
6. **Engine Channel Packing & Material Stubs**
   - **ORM (`orm.png`)** — glTF 2.0 / Godot 4 `ORMMaterial3D` / Unreal Engine: `R = AO`, `G = Roughness`, `B = Metallic` (Linear RGB).
   - **Unity MaskMap (`unity_mask.png`)** — Unity HDRP/URP Lit: `R = Metallic`, `G = AO`, `B = Detail Mask (0.5)`, `A = Smoothness (1 - Roughness)` (Linear RGBA).
   - **Godot 4 `.tres` (`material.tres`)** — Ready-to-drop `StandardMaterial3D` resource referencing the generated maps.

## Quick Start

Run the bundled CLI script `scripts/pbr_extractor.py`:

### 1. Single Material Extraction
```bash
# Default (Godot / glTF / Blender OpenGL normal + ORM)
python3 scripts/pbr_extractor.py extract input_stone.png -o out_stone/ --preset stone --godot-tres

# Unreal Engine (DirectX -Y normal + ORM)
python3 scripts/pbr_extractor.py extract input_metal.png -o out_metal/ --preset metal --normal-format directx

# Unity HDRP / URP (OpenGL normal + Unity MaskMap RGBA)
python3 scripts/pbr_extractor.py extract input_wood.png -o out_wood/ --preset wood --unity-mask

# Mixed materials (e.g., painted metal / trim sheet)
python3 scripts/pbr_extractor.py extract input_panel.png -o out_panel/ --preset auto --unity-mask --godot-tres
```

### 2. Batch Folder Processing
```bash
python3 scripts/pbr_extractor.py batch ./raw_textures/ -o ./pbr_materials/ --preset stone --unity-mask --godot-tres
```

### 3. Self-Test Verification
```bash
python3 scripts/pbr_extractor.py self-test
```

## CLI Reference

| Flag | Default | Description |
| --- | --- | --- |
| `--preset` | `auto` | Material preset: `auto`, `stone`, `metal`, `wood`, `fabric` |
| `--normal-format` | `opengl` | Normal map Y convention: `opengl` (`+Y`, Godot/Unity/glTF) or `directx` (`-Y`, Unreal) |
| `--normal-strength` | preset | Override normal map relief strength (e.g., `0.4` fabric, `1.4` stone) |
| `--delight-strength` | preset | Illumination removal strength `[0.0–1.0]` |
| `--ao-strength` | preset | Cavity ambient occlusion darkening strength `[0.0–1.5]` |
| `--invert-height` | `False` | Invert height field (use when bright features like white grout are recessed) |
| `--no-seamless` | `False` | Use reflect padding instead of periodic wrap padding for non-tileable images |
| `--unity-mask` | `False` | Also export `unity_mask.png` (`R=Metallic, G=AO, B=Detail, A=Smoothness`) |
| `--godot-tres` | `False` | Also export a Godot 4 `material.tres` (`StandardMaterial3D`) stub |
| `--json` | `False` | Print machine-readable JSON summary metrics to stdout |

## Engine Import Checklist

- **Color Space**: Import `albedo.png` as **sRGB**. Import `normal.png`, `height.png`, `roughness.png`, `metallic.png`, `ao.png`, `orm.png`, and `unity_mask.png` as **Linear / Non-Color Data** (disable sRGB).
- **Normal Y-Axis**: Use `--normal-format opengl` for Godot 4, Unity, Blender, and glTF 2.0; use `--normal-format directx` for Unreal Engine 5.
- **Tiling**: Keep `--seamless` enabled (default) for tileable ground/wall textures so filter kernels wrap cleanly across borders.

## References & Proven Workflows

- **Materialize** (Bounding Box Software, GPL-3.0): https://github.com/BoundingBoxSoftware/Materialize
- **AwesomeBump** (Krzysztof Kolasinski): https://github.com/kmkolasinski/awesomebump
- **CHORD** (Ubisoft La Forge, SIGGRAPH Asia 2025): https://github.com/ubisoft/ubisoft-laforge-chord
- **glTF 2.0 ORM Specification**: https://github.com/KhronosGroup/glTF/blob/main/specification/2.0/README.md
- **Unity HDRP Mask Map Docs**: https://docs.unity3d.com/Packages/com.unity.render-pipelines.high-definition@13.1/manual/Mask-Map-and-Detail-Map.html
- **Godot 4 StandardMaterial3D & ORMMaterial3D Docs**: https://docs.godotengine.org/en/latest/tutorials/3d/standard_material_3d.html
- **Unreal Engine / Fab PBR Conventions**: https://dev.epicgames.com/documentation/fab/setting-up-assets-for-fab-in-launcher
