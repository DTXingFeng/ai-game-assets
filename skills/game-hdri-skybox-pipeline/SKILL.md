---
name: game-hdri-skybox-pipeline
description: Convert raw AI-generated LDR 2:1 equirectangular panoramas or procedural sky domes into true Radiance .hdr (RGBE) HDRIs, seamless 6-face cubemaps (+X/-X/+Y/-Y/+Z/-Z + horizontal cross), cosine-convolved diffuse irradiance maps, and Godot 4 PanoramaSkyMaterial .tres environments for Godot 4, Unity Skybox, and Unreal Engine HDRI Backdrop. Handles ±180° wrap seam repair, zenith/nadir pole-pinching suppression, inverse sRGB + hotspot HDR dynamic range expansion, bilinear spherical cubemap projection, and Lambertian IBL convolution. Use when the user wants to convert AI panoramas to HDRI .hdr files, fix skybox seams or pole pinching, boost LDR skies into linear HDR lighting, slice equirectangular skies into 6-face cubemaps, compute diffuse irradiance IBL maps, or export Godot 4 PanoramaSkyMaterial / Unity Skybox / Unreal HDRI Backdrop environments (3D天空盒与HDRI环境光管线, AI全景图转Radiance HDR, RGBE编码, 全景接缝与极点修复, 6面立方体贴图切分, 漫反射辐照度IBL卷积, Godot 4全景天空材质, Unity天空盒, Unreal HDRI背景).
---

# 3D Skybox & HDRI Environment Lighting Pipeline

Convert raw AI-generated 8-bit LDR 2:1 panoramas (or built-in procedural sky domes) into true **Radiance `.hdr` (RGBE)** linear HDRIs, seamless **6-face Cubemaps** (`+X/-X/+Y/-Y/+Z/-Z` + 4×3 horizontal cross), **cosine-convolved Diffuse Irradiance** panoramas, and ready-to-import **Godot 4 `PanoramaSkyMaterial` `.tres`** resources for **Godot 4**, **Unity**, and **Unreal Engine**.

## Core Technical Principles

1. **Equirectangular Conditioning (±180° Seam Repair & Pole-Pinching Suppression)**
   - Enforces an exact **2:1** equirectangular aspect ratio ($W = 2H$).
   - **Symmetric Cosine-Tapered Wrap Seam Repair**: Eliminates discontinuities between column $x = 0$ and $x = W - 1$ by applying a $C^1$-smooth cosine ramp over a 4% boundary band using $\Delta(y) = \tfrac{1}{2}(I_{y,0} - I_{y,W-1})$, leaving already-seamless panoramas untouched.
   - **Zenith & Nadir Pole Stabilization**: Progressively blends the top and bottom 3% polar rows toward their horizontal mean with quadratic weight $\alpha(r) = ((R - r)/R)^2$, eliminating star-shaped pinching artifacts on the `+Y` and `-Y` cubemap faces.

2. **Inverse sRGB + Hotspot Dynamic Range Expansion & Radiance RGBE (`.hdr`) Encoding**
   - Linearizes sRGB via the exact IEC 61966-2-1 EOTF, then lifts clipped bright sun/light pixels ($\text{luminance} > 0.92$) into true linear HDR radiance ($> 1.0$, reaching `~10+` EV dynamic range) using a chromaticity-preserving smooth gain curve (`--sun-boost`, default `6.0`).
   - Encodes linear float32 RGB into **Greg Ward's Radiance RGBE** (`FORMAT=32-bit_rle_rgbe`, `-Y H +X W`) using a shared exponent (`frexp` with bias `128`) and adaptive scanline RLE (`[2, 2, W_hi, W_lo]` followed by 4 separate R/G/B/E RLE channel streams):
     $$v = \max(R, G, B) = m \cdot 2^e,\quad E = e + 128,\quad C_{\text{u8}} = \left\lfloor C \cdot \frac{256m}{v} \right\rfloor$$

3. **Bilinear Spherical Equirectangular-to-Cubemap Projection**
   - Maps pixel-center face coordinates $(s, t) \in [-1, 1]^2$ (top-left origin, $s$ left→right, $t$ top→bottom) to 3D direction vectors following the standard OpenGL / RenderMan interior-view cubemap convention:
     - `px` (`+X` Right): $(+1, -t, -s)$ · `nx` (`-X` Left): $(-1, -t, +s)$
     - `py` (`+Y` Top): $(+s, +1, +t)$ · `ny` (`-Y` Bottom): $(+s, -1, -t)$
     - `pz` (`+Z` Front): $(+s, -t, +1)$ · `nz` (`-Z` Back): $(-s, -t, -1)$
   - Samples the linear HDR panorama via periodic-horizontal bilinear interpolation ($\phi = \operatorname{atan2}(x, z)$, $\theta = \arccos(y)$) and tone-maps face PNGs + the 4×3 horizontal cross (`cubemap_cross.png`) with ACES Narkowicz filmic tone mapping.

4. **Cosine-Weighted Diffuse Irradiance Convolution (Lambertian IBL)**
   - Evaluates the solid-angle-weighted hemispherical integral on the sphere:
     $$E(\mathbf{n}) = \frac{1}{\pi} \int_{\Omega} L(\boldsymbol{\omega})\max(\mathbf{n}\cdot\boldsymbol{\omega}, 0)\,\sin\theta\,d\theta\,d\phi$$
   - Emits both a linear `irradiance_env.hdr` and tone-mapped `irradiance_preview.png`, alongside `skybox_manifest.json` (EV dynamic range, peak radiance, dominant sun direction vector `[x, y, z]`, and linear/sRGB sun color).

## CLI Usage

Script location: `scripts/hdri_skybox_pipeline.py` (requires `numpy`, `scipy`, `Pillow`).

### 1. Convert an AI-Generated 2:1 Panorama into HDRI + Cubemap + Irradiance + Godot `.tres`
```bash
python3 scripts/hdri_skybox_pipeline.py convert \
  --input raw_ai_sky_pano.png \
  --output-dir ./out_skybox \
  --face-size 512 \
  --sun-boost 6.0 \
  --hotspot-threshold 0.92 \
  --irradiance-width 128
```

### 2. Generate from Built-In Procedural Sky Presets (`sunset` | `overcast` | `night`)
```bash
python3 scripts/hdri_skybox_pipeline.py convert \
  --procedural sunset \
  --width 1024 \
  --face-size 512 \
  --output-dir ./out_sunset_sky
```

### 3. Verify Pipeline via Built-In Self-Test
```bash
python3 scripts/hdri_skybox_pipeline.py self-test
```
Generates a procedural sunset 2:1 sky with a bright sun disc, runs `convert --face-size 128`, decodes `environment.hdr` with an independent RGBE parser (verifying peak linear radiance `> 4.0`), verifies zero ±180° wrap discontinuity and smooth cubemap edge continuity, validates all 6 cubemap faces and `sky_environment.tres`, and prints `SELF-TEST PASSED` with JSON metrics.

## Engine Integration Checklist

- **Godot 4 (`PanoramaSkyMaterial` + `WorldEnvironment`)**: Copy `environment.hdr` and `sky_environment.tres` into `res://` (or update `--godot-hdr-path`), assign `sky_environment.tres` to your `WorldEnvironment` node's **Environment** slot (`background_mode = 2`, `ambient_light_source = 3`, `reflected_light_source = 2`, `tonemap_mode = 3` ACES). Optionally align a `DirectionalLight3D` to `dominant_sun_direction` from `skybox_manifest.json`.
- **Unity (`Skybox/Panoramic` or `Skybox/6 Sided`)**:
  - **HDRI Panoramic**: Import `environment.hdr` with **Texture Shape = Cube** (or **2D** for `Skybox/Panoramic` with **Mapping = Latitude Longitude Layout** and **Image Type = 360 Degrees**) and assign to **Window → Rendering → Lighting → Environment → Skybox Material**.
  - **6-Sided LDR**: Create a Material with shader `Skybox/6 Sided` and assign `cubemap/pz.png` (Front), `nz.png` (Back), `nx.png` (Left), `px.png` (Right), `py.png` (Up), `ny.png` (Down).
- **Unreal Engine (`HDRI Backdrop`)**: Enable the **HDRI Backdrop** plugin (*Edit → Plugins → Rendering*), import `environment.hdr` as a Texture Cube (**Mip Gen Settings = NoMipmaps**, **Maximum Texture Size** matching source width), place an **HDRI Backdrop** actor in your level, and assign `environment.hdr` to its **Cubemap** slot.

## References

- Greg Ward — Radiance RGBE (`.hdr`) File Format Overview (Cornell Program of Computer Graphics): https://www.graphics.cornell.edu/~bjw/rgbe.html
- Radiance Lighting Simulation System (Radsite): https://www.radiance-online.org/about
- Khronos OpenGL Wiki — Cubemap Texture Coordinate Conventions: https://wikis.khronos.org/opengl/Cubemap_Texture
- Godot Engine 4 — `PanoramaSkyMaterial` Class Reference: https://docs.godotengine.org/en/stable/classes/class_panoramaskymaterial.html
- Godot Engine 4 — Environment and Post-Processing: https://docs.godotengine.org/en/stable/tutorials/3d/environment_and_post_processing.html
- Unity Manual — Panoramic Skybox Shader Reference: https://docs.unity3d.com/6000.6/Documentation/Manual/shader-skybox-panoramic.html
- Unreal Engine Documentation — HDRI Backdrop: https://dev.epicgames.com/documentation/unreal-engine/hdri-backdrop
