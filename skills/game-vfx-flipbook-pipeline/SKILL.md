---
name: game-vfx-flipbook-pipeline
description: Extract dark-fringe-free transparent alpha from black-background AI-generated game VFX (fire, magic, slashes, explosions) using Unmult / Color-Unmixing unpremultiplication and RGB edge dilation, align and temporally crossfade SubUV flipbook sprite sheets for Godot/Unity/Unreal, and generate seamless periodic 4-channel RGBA procedural shader noise packs (Perlin fBM, Worley/Voronoi cellular, Curl-warped smoke, Caustics). Use when the user wants to remove black backgrounds from VFX without dark halos, align or loop-crossfade particle flipbooks, export SubUV sheets and engine metadata, or generate tileable RGBA shader noise textures for dissolve/fire/water effects (游戏特效去黑底, 无黑边透明通道提取, Unmult解混, 特效序列帧对齐, 无缝循环特效翻书图, SubUV图集, 通道打包程序化噪声图, 溶解火焰水面Shader贴图, Godot/Unity/Unreal粒子特效).
---

# Game VFX Flipbook & Procedural Shader Noise Pipeline

Convert AI-generated black-background VFX imagery into engine-ready, dark-fringe-free transparent SubUV flipbooks, and synthesize strictly periodic 4-channel RGBA procedural shader noise packs for **Godot 4**, **Unity (URP/HDRP/Built-in)**, and **Unreal Engine (Niagara / Materials)**.

All processing runs locally via the bundled script `scripts/vfx_pipeline.py` using `numpy`, `scipy`, and `PIL`.

## Core Engineering Principles

1. **Black-Background Unmult / Color-Unmixing (`extract-alpha`)**:
   - AI generators bake glowing VFX (fire, plasma, lightning, slashes) onto opaque black `(0, 0, 0)` with faint dark-gray compression noise (`RGB ≈ 1–12 / 255`).
   - Naive luminance-to-alpha without unpremultiplication leaves semi-transparent edges dark and muddy when alpha-blended over bright backgrounds.
   - **Formula**:
     1. Compute raw alpha via `max(R, G, B)` (standard AE Unmult / Screen-to-Alpha), Rec.709 luminance (`luma`), or hybrid `smoothscreen` (`0.7 * max + 0.3 * luma`).
     2. Strip AI background noise floor: `alpha_clean = clip((alpha_raw - threshold) / (1 - threshold), 0, 1)`, with optional core solidity gamma `alpha_out = alpha_clean^(1 / gamma)`.
     3. **Unpremultiply RGB**: `RGB_out = clip(RGB_shifted / max(denom, eps), 0, 1)` to restore pure emissive chroma with zero black contamination.
     4. **RGB Edge Dilation (Alpha Bleeding)**: For straight-alpha PNGs, dilate nearest visible RGB outward into `alpha == 0` pixels via Euclidean distance transform (`scipy.ndimage.distance_transform_edt`) without altering alpha—preventing GPU bilinear filtering and mipmap generation from averaging black `(0,0,0)` into soft glow edges.
     5. Supports both `--output-mode straight` (for standard alpha blend + RGB dilation) and `--output-mode premultiplied` (for `BLEND_MODE_PREMULT_ALPHA` / `One OneMinusSrcAlpha`).

2. **SubUV Flipbook Alignment & Seamless Loop Crossfade (`flipbook`)**:
   - Slices a grid sheet (`--cols C --rows R`, left-to-right, top-to-bottom) or loads an ordered frame folder/glob.
   - Optionally runs `--unmult` per frame before alignment.
   - **Emission Centroid Alignment**: Computes alpha-and-luminance-weighted emission centroids per frame and shifts frames in premultiplied RGBA space (`scipy.ndimage.shift`) so jittery AI frames lock smoothly to cell center, with transparent edge `--padding` to prevent SubUV bilinear tile bleed.
   - **Temporal Loop Crossfade (`--loop-crossfade K`)**: Blends the last `K` tail frames over the first `K` head frames using a smooth cosine weight in premultiplied RGBA space, outputting `M - K` seamlessly looping frames for continuous fire, smoke, and portals.
   - Exports a packed SubUV RGBA PNG plus a JSON metadata manifest containing normalized UV rects and ready-to-use presets for Godot `CanvasItemMaterial`, Unity `TextureSheetAnimation`, and Unreal Niagara `SpriteRenderer` / `SubUVAnimation`.

3. **Strictly Periodic 4-Channel RGBA Shader Noise Packs (`noise-pack`)**:
   - Packs 4 independent tileable grayscale procedural noises into a single linear 32-bit RGBA PNG (cutting GPU texture samples by 4x):
     - **R**: Multi-octave periodic Perlin gradient fBM (dissolve masks, flame turbulence, cloud erosion).
     - **G**: Multi-octave periodic Worley / Voronoi cellular noise (`f1_inv`, `f1`, or `f2_minus_f1` — sparks, foam, cracks).
     - **B**: Periodic divergence-free Curl / Domain-Warped Smoke fBM (organic UV distortion, billowing smoke).
     - **A**: Dual-octave periodic Voronoi ridge Caustics (water caustics, energy veins, electric dissolve).
   - Every generator uses integer lattice periods and modulo-wrapped toroidal evaluation, guaranteeing **exact periodic boundary wrap error `== 0.0`**.

## Quick CLI Reference

```bash
# 1. Extract dark-fringe-free straight-alpha PNG from black-BG AI VFX
python3 scripts/vfx_pipeline.py extract-alpha \
  --input fireball_black_bg.png \
  --output fireball_rgba.png \
  --mode max --threshold 0.04 --gamma 1.15 --dilate-px 8

# 2. Slice 4x4 black-BG sheet -> unmult -> align centroids -> 4-frame loop crossfade -> 4x3 SubUV sheet + JSON
python3 scripts/vfx_pipeline.py flipbook \
  --input raw_fire_4x4.png --cols 4 --rows 4 \
  --unmult --threshold 0.04 \
  --align centroid --padding 2 \
  --loop-crossfade 4 --out-cols 4 --out-rows 3 --cell-size 256x256 --fps 24 \
  --output fire_loop_4x3.png

# 3. Generate a 512x512 seamless 4-channel RGBA VFX noise pack (+ optional per-channel preview PNGs)
python3 scripts/vfx_pipeline.py noise-pack \
  --output vfx_noise_rgba_512.png --size 512 --seed 42 --export-channels

# 4. Run automated verification suite
python3 scripts/vfx_pipeline.py self-test
```

## Engine Integration Checklist

- **Godot 4 (`GPUParticles2D` / `CPUParticles2D`)**:
  - Assign a `CanvasItemMaterial` with `particles_animation = true`, `particles_anim_h_frames = cols`, `particles_anim_v_frames = rows`, `particles_anim_loop = true/false`.
  - Match `blend_mode`: `BLEND_MODE_MIX` for `--output-mode straight`, `BLEND_MODE_PREMULT_ALPHA` for `--output-mode premultiplied`, or `BLEND_MODE_ADD` for pure glowing lasers/sparks.
  - For RGBA noise packs in shaders, import with **Mipmaps** enabled and **Compress / sRGB = Disabled (Linear)** so R/G/B/A data channels are not gamma-warped.
- **Unity (Particle System / URP / HDRP)**:
  - Enable **Texture Sheet Animation** → `Mode: Grid`, `Tiles: (cols, rows)`, `Animation: Whole Sheet`, `Time Mode: FPS` or `Lifetime`.
  - For RGBA noise packs, uncheck **sRGB (Color Texture)** in Texture Import Settings and set **Wrap Mode: Repeat**.
- **Unreal Engine (Niagara / Materials)**:
  - On **Sprite Renderer**, set `Sub Image Size = (cols, rows)` and check `Sub UV Blending Enabled`; add `Sub UV Animation` in Particle Update (`StartFrame = 0`, `EndFrame = frame_count - 1`).
  - For RGBA noise packs, open the Texture Editor and **uncheck sRGB** (`Compression Settings: Masks` or `Default` with sRGB off).

## Verified Reference Sources

- VFXSprite — AE Unmult / Screen-to-Alpha formula & blend mode guide: https://vfxsprite.com/
- Unreal Engine — Niagara Flipbook Baker Quick Start (RGB/Alpha Divide de-fringe & SubUV): https://dev.epicgames.com/documentation/unreal-engine/niagara-flipbook-baker-quick-start-guide-in-unreal-engine
- SEAMPROOF — Straight Alpha RGB Dilation & Mipmap Dark Halo Prevention: https://seamproof.itch.io/vfx-sprite-sheets-28-effects-64-frames-4k-straight-alpha
- Real-Time VFX — Temporal Crossfade Looping Flipbooks: https://realtimevfx.com/t/slate-editor-1-75-update-free-for-individuals/1053?page=6
- Godot Engine Docs — `CanvasItemMaterial` (`particles_anim_h_frames` / `BlendMode`): https://docs.godotengine.org/en/stable/classes/class_canvasitemmaterial.html
- Unity Docs — Texture Sheet Animation Module: https://docs.unity3d.com/6000.1/Documentation/Manual/PartSysTexSheetAnimModule.html
- GitHub — `tuxalin/procedural-tileable-shaders` (Periodic Perlin fBM, Worley/Voronoi, Curl/Domain Warp): https://github.com/tuxalin/procedural-tileable-shaders
- GitHub — `Bubblebird-Studio/NoiseGenerator` (Seamless 2D/3D Perlin & Voronoi): https://github.com/Bubblebird-Studio/NoiseGenerator
