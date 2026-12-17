---
name: game-3d-terrain-heightmap-splat
description: Generate engine-ready 3D terrain heightmaps (16-bit PNG & little-endian .r16), particle hydraulic & thermal erosion, tangent-space normal/AO maps, and strictly normalized 4-channel RGBA splatmaps (R=Grass, G=Rock, B=Snow, A=Sediment, R+G+B+A==255) for Unity Terrain, Unreal Engine Landscape, and Godot 4 Terrain3D from AI-generated grayscale elevation images or procedural seeds. Use when the user wants to convert AI heightmaps into 16-bit terrain, run hydraulic or thermal erosion, generate biome splatmaps/weightmaps, fix 8-bit terrain terracing, or export Unity/Unreal/Godot Terrain3D maps (3D地形高度图生成, 水力侵蚀与热侵蚀, 16位RAW/R16高度图, 四通道RGBA Splatmap权重图, 地形法线与AO烘焙, 消除8位地形阶梯锯齿, Unity Terrain导入, Unreal Landscape地形, Godot 4 Terrain3D导入).
---

# 3D Terrain Heightmap, Hydraulic/Thermal Erosion & 4-Channel Splatmap Pipeline

Convert any AI-generated grayscale/RGB elevation image (or built-in procedural `mountain`, `canyon`, `island` seed) into artifact-free, 16-bit engine-ready terrain heightmaps, physically eroded river gullies and alluvial fans, tangent-space normal maps, cavity ambient occlusion, and strictly normalized 4-channel RGBA splatmaps for **Unity Terrain**, **Unreal Engine Landscape**, and **Godot 4 Terrain3D**.

## Why Raw AI Elevation Images Fail in 3D Terrain Engines

1. **8-bit quantization causes ugly "terracing" (stair-stepping)**: Standard 8-bit PNGs provide only 256 discrete height levels; stretched across a 250 m mountain, every step is a harsh ~1 m contour ledge. Exporting true **16-bit unsigned integer (`0..65535`)** PNG and little-endian `.r16` yields sub-centimeter vertical precision.
2. **Engine heightmap resolution contracts differ**:
   - **Unity Terrain** requires `2^N + 1` resolutions (`33`, `65`, `129`, `257`, `513`, `1025`, `2049`, `4097`) in 16-bit little-endian RAW (`.raw`/`.r16`).
   - **Unreal Engine Landscape** recommends quad-component sizes (`505×505`, `1009×1009`, `2017×2017`, `4033×4033`, `8129×8129`) in 16-bit grayscale PNG or `.r16`.
   - **Godot 4 Terrain3D** cannot natively import 16-bit PNGs (Godot's built-in PNG loader downsamples to 8-bit); it requires `.r16`/`.raw` (unsigned 16-bit little-endian) or 16/32-bit `.exr`.
3. **AI noise lacks geological flow**: Diffusion heightmaps often look like bumpy Perlin blobs with vertical spikes and no connected drainage basins. Particle-based hydraulic erosion carves dendritic river gullies and deposits alluvial fans, while thermal talus-angle slumping relaxes impossible overhangs.
4. **Unnormalized splatmaps break terrain shaders**: If `R + G + B + A != 255`, terrain shaders either darken, blow out, or show black seams. Largest-remainder integer apportionment guarantees `R + G + B + A == 255` at every pixel (`max_sum_err == 0`).

## Engine Specification Reference

| Engine | Default / Recommended Resolutions | Preferred Heightmap Format | Key Import Setting |
|---|---|---|---|
| **Unity Terrain** | `513×513`, `1025×1025`, `2049×2049` (`2^N + 1`) | `heightmap.r16` (16-bit unsigned little-endian RAW) | `Terrain Settings → Import Raw`: Depth = **Bit 16**, Byte Order = **Windows (Little-Endian)**, Terrain Size = `[world_size_m, max_height_m, world_size_m]` |
| **Unreal Engine Landscape** | `505×505`, `1009×1009`, `2017×2017`, `4033×4033` | `heightmap_16bit.png` (16-bit grayscale PNG) or `heightmap.r16` | `Landscape Mode → Import from File`: Set **Z Scale** $= \text{max\_height\_m} \times 100 \times 0.001953125$ (e.g., `250 m` → `48.8281`). Enable *Flip Green Channel* on `terrain_normal.png` unless generated with `--normal-convention directx`. |
| **Godot 4 Terrain3D** | `513×513`, `1025×1025`, `2049×2049` (auto-sliced into regions) | `heightmap.r16` (avoid 8-bit PNG) | Open `addons/terrain_3d/tools/importer.tscn`: set `r16_range = [0, max_height_m]`, `r16_size = [size, size]`, `vertex_spacing = world_size_m / (size - 1)` |

## Setup & Dependencies

Requires Python 3.10+ with `numpy`, `scipy`, and `Pillow`:

```bash
pip install --user numpy scipy Pillow
```

Script path: `scripts/terrain_heightmap_splat.py`

## Algorithmic Pipeline

1. **Precision Loading & Bicubic Resampling**: Loads 8-bit/16-bit grayscale or RGB heightmaps into `float64 [0, 1]` and resamples via `scipy.ndimage.zoom(order=3)` to exact engine dimensions without 8-bit quantization.
2. **Vectorized Particle Hydraulic Erosion** (Beyer / Lague model): Simulates batches of water droplets (`--droplets 12000` default, 48 steps) with inertia, bilinear gradient sampling, sediment capacity $C = \max(-\Delta h \cdot v \cdot w \cdot k_c,\; C_{\min})$, circular-brush gully carving, and bilinear sediment deposition. Tracks cumulative `erosion_map` and `deposition_map`.
3. **Thermal Talus-Angle Slumping**: Mass-conserving 8-neighbor diffusion transferring excess material downslope wherever local height difference exceeds $\Delta h_{\text{talus}} = \tan(\theta_{\text{talus}}) \cdot \Delta x_{\text{world}} / H_{\max}$ (default $\theta_{\text{talus}} = 46^\circ$).
4. **Derived Maps & Strict RGBA Splatmap Normalization**:
   - **Normal Map (`terrain_normal.png`)**: Central-difference world gradients $\mathbf{N} = \text{normalize}(-\partial z/\partial x,\; \mp \partial z/\partial y,\; 1)$ (OpenGL `+Y` default, DirectX `-Y` optional).
   - **Cavity AO (`terrain_ao.png`)**: Multi-scale Gaussian horizon concavity ($\sigma \in \{1.5, 5.0, 14.0\}$) + slope darkening.
   - **4-Channel RGBA Splatmap (`terrain_splatmap.png`)**:
     - `R`: Grass / flat meadow (gentle slope, mid elevation)
     - `G`: Cliff / exposed rock (steep slope + scoured gullies)
     - `B`: Snow / alpine peak (high elevation + moderate slope)
     - `A`: Sediment / riverbed / sand (low basin elevation or alluvial deposition)
     - Quantized via **largest-remainder (Hamilton) apportionment** so `R + G + B + A == 255` at every single pixel (`max_sum_err == 0`).

## CLI Usage

### 1. Process an AI Heightmap or Procedural Seed (`process`)

```bash
# Process an AI-generated elevation image for Unity Terrain (513x513)
python3 scripts/terrain_heightmap_splat.py process ai_mountain.png \
  --engine unity \
  --size 513 \
  --droplets 12000 \
  --world-size 1000 \
  --max-height 250 \
  --out-dir ./terrain_unity

# Generate a procedural alpine mountain for Unreal Engine Landscape (505x505, DirectX normals)
python3 scripts/terrain_heightmap_splat.py process \
  --procedural mountain \
  --engine unreal \
  --normal-convention directx \
  --out-dir ./terrain_unreal

# Generate a procedural island for Godot 4 Terrain3D (1025x1025)
python3 scripts/terrain_heightmap_splat.py process \
  --procedural island \
  --engine godot \
  --size 1025 \
  --droplets 20000 \
  --out-dir ./terrain_godot
```

**Outputs in `--out-dir`**:
- `heightmap_16bit.png` — True 16-bit grayscale PNG (`I;16`, `0..65535`)
- `heightmap.r16` — 16-bit unsigned little-endian raw heightmap (`size * size * 2` bytes)
- `terrain_normal.png` — Tangent-space normal map (RGB)
- `terrain_ao.png` — Multi-scale cavity ambient occlusion (L)
- `terrain_splatmap.png` — Strictly normalized 4-channel biome weightmap (RGBA, `R+G+B+A == 255`)
- `terrain_preview.png` — 3D-lit biome color preview (RGB)
- `terrain_manifest.json` — Elevation stats, slope histogram, erosion metrics, splatmap coverage %, and engine import parameters

### 2. Automated Verification (`self-test`)

Runs `process --procedural mountain --size 257 --droplets 4000` and asserts 16-bit PNG dynamic range `> 50000`, exact `.r16` byte size (`257*257*2 = 132098`), splatmap `max_sum_err == 0`, measurable hydraulic gully detail gain, and zero `NaN`/`Inf`:

```bash
python3 scripts/terrain_heightmap_splat.py self-test
```

## Verified References

- **Unity Terrain Working with Heightmaps (16-bit RAW, Byte Order, `2^N + 1` resolution)**: https://docs.unity.com/en-us/engine/6000.0/manual/creating-environments/script-terrain/terrain-heightmaps
- **Unreal Engine Landscape Technical Guide (Recommended Sizes `505×505`, `1009×1009`, Z-Scale formula)**: https://dev.epicgames.com/documentation/unreal-engine/landscape-technical-guide-in-unreal-engine
- **Godot 4 Terrain3D Heightmaps & Scaling**: https://terrain3d.readthedocs.io/en/latest/docs/heightmaps.html
- **Godot 4 Terrain3D Importing & Exporting Data (`.r16`/`.raw` vs 8-bit PNG note)**: https://terrain3d.readthedocs.io/en/stable/docs/import_export.html
