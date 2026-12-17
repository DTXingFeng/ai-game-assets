---
name: game-3d-to-2d-impostor-baker
description: Pure-Python (zero GPU / zero Blender) 3D-to-2D multi-angle turntable sprite sheet and distant LOD impostor baker for AI-generated .glb/.obj meshes. Orthographically renders synchronized 8-direction or 16-direction Albedo, View/Tangent-Space Normal, and Linear Depth atlases with supersampled anti-aliasing, RGB edge dilation, animated GIF preview, manifest JSON, and Godot 4 SpriteFrames/CanvasTexture (.tres) for Dead Cells / Hades / Factorio / Diablo II style 2.5D pipelines and Godot 4, Unity, and Unreal Engine impostors (3D转2D多角度精灵表烘焙, 远景LOD公告牌替身烘焙, 8向/16向转盘序列帧, 纯Python软光栅化, 法线深度图集, Godot CanvasTexture/SpriteFrames导出, Unity 2D次级法线贴图).
---

# Game 3D-to-2D Impostor Baker

Pure-Python orthographic software rasterizer (`numpy`, `scipy`, `Pillow`, `trimesh`) that converts any 3D mesh (`.glb`, `.gltf`, `.obj`) into synchronized **8-direction or 16-direction** sprite sheets (**Albedo + View-Space Normal + Linear Depth**) with identical scale and locked foot baselines across all angles—no GPU or Blender required.

## Core Pipeline & Conventions

1. **Bottom-Center Pivot & Uniform Bounding Sphere**:
   - Translates the mesh so its bottom-center sits at `(0, 0, 0)` and computes the 3D bounding sphere around `(0, height/2, 0)`.
   - Because the orthographic half-extent is fixed to `R / (1 - padding)` for every yaw angle, all 8 or 16 directions share **identical silhouette scale** and an **invariant foot baseline pixel Y** (`foot_baseline_px`).
2. **Vectorized NumPy Orthographic Z-Buffer Rasterizer**:
   - Supports UV-mapped PBR/diffuse textures, vertex colors, face colors, and `baseColorFactor`.
   - Barycentric interpolation of depth, view-space normals, and colors across supersampled grids (`--supersample 2` for smooth AA, `--supersample 1` for crisp *Dead Cells*-style pixel art).
   - Coverage-weighted supersample resolve prevents dark background premultiplication fringes; `scipy.ndimage.distance_transform_edt` dilates foreground RGB outward by `--dilate-px` (default `4px`) to eliminate bilinear/mipmap halos.
3. **Normal & Depth Encoding**:
   - **Normal Map (`impostor_normal.png`)**: Unit-length view/tangent-space normal encoded as `RGB = N * 0.5 + 0.5` with **exact alpha parity** to `impostor_albedo.png`. Default `--normal-convention opengl` (`+X` right, `+Y` up, `+Z` toward camera) matches Godot 4 and Unity; pass `--normal-convention directx` (`-Y` up) for Unreal Engine.
   - **Depth Map (`impostor_depth.png`)**: 8-bit grayscale linear depth normalized globally across all angles (`0` = empty background, `1` = farthest foreground, `255` = closest to camera), with exact camera-space `[z_min, z_max]` recorded in `impostor_manifest.json`.

## CLI Usage

```bash
# 8-direction 2.5D / isometric sprite sheet (default 25° elevation, 2x SSAA, soft studio shading)
python3 scripts/impostor_baker.py bake model.glb -o out_dir/ \
  --angles 8 --frame-size 128 --elevation-deg 25 --supersample 2

# 16-direction unlit impostor atlas (best for dynamic 2D/3D lighting with normal map)
python3 scripts/impostor_baker.py bake model.glb -o out_dir/ \
  --angles 16 --frame-size 128 --elevation-deg 20 --unlit --columns 4

# Crisp pixel-art / cel-shaded 2.5D sprites (Dead Cells / Hades style)
python3 scripts/impostor_baker.py bake model.glb -o out_dir/ \
  --angles 8 --frame-size 64 --elevation-deg 25 --supersample 1 --cel-shade

# Self-test (synthesizes multi-part colored .glb, bakes 8 angles, verifies unit normals & alpha parity)
python3 scripts/impostor_baker.py self-test
```

### Outputs
- `impostor_albedo.png` — RGBA sprite sheet with transparent background and RGB edge dilation
- `impostor_normal.png` — RGBA normal map sprite sheet with identical alpha channel
- `impostor_depth.png` — Grayscale linear depth sprite sheet (`0` background, `1..255` far-to-near)
- `impostor_preview.gif` — Animated turntable preview
- `impostor_manifest.json` — Camera pitch, angle list, frame pixel/UV rects, `foot_baseline_px`, `depth_range_cam`, and `shader_uv_step`
- `impostor_frames.tres` — Ready-to-use Godot 4 `SpriteFrames` resource using `CanvasTexture` (`diffuse_texture` + `normal_texture`)

## Engine Integration

### Godot 4 (`AnimatedSprite2D` + `Light2D` / `CanvasTexture`)
1. Copy `impostor_albedo.png`, `impostor_normal.png`, and `impostor_frames.tres` into the same `res://` folder (adjust `res://` paths inside `.tres` if placed in a subfolder).
2. Assign `impostor_frames.tres` to an `AnimatedSprite2D`'s **Sprite Frames** property. Because `impostor_frames.tres` wraps both sheets in a `CanvasTexture` (`diffuse_texture` + `normal_texture` in OpenGL `X+ Y+ Z+` space), any `PointLight2D` / `DirectionalLight2D` automatically lights the 2D sprite in 3D relief.
3. For directional characters, set `frame = int(round(wrapf(angle_deg, 0.0, 360.0) / (360.0 / angles))) % angles`.

### Unity URP 2D (`SpriteRenderer` + Secondary `_NormalMap`)
1. Import `impostor_albedo.png` (Sprite Mode = Multiple, slice by `frame_size × frame_size`) and `impostor_normal.png` with **Texture Type = Normal Map** and **sRGB (Color Texture) disabled**.
2. Open **Sprite Editor -> Secondary Textures** on `impostor_albedo.png`, click `+`, choose Name `_NormalMap`, and assign `impostor_normal.png`.
3. Use `Sprite-Lit-Default` on the `SpriteRenderer` and enable **Use Normal Map** (`Fast` or `Accurate`) on your 2D Light.

### 3D Distant LOD Billboard Impostors (Godot 4 / Unity / Unreal)
- Use `shader_uv_step` from `impostor_manifest.json` to select the closest yaw slice from camera azimuth relative to the billboard's forward vector: `idx = floor(mod(azimuth_deg + step*0.5, 360.0) / step)`.
- Pass `--unlit` when lighting the impostor dynamically in-engine with `impostor_normal.png` and `impostor_depth.png` (use `--normal-convention directx` for Unreal Engine).

## Verified References
- [Godot 4.4 CanvasTexture Documentation (`diffuse_texture` / `normal_texture`, X+ Y+ Z+)](https://docs.godotengine.org/en/4.4/classes/class_canvastexture.html)
- [Godot 4.4 TSCN / TRES File Format (`format=3`)](https://docs.godotengine.org/en/4.4/contributing/development/file_formats/tscn.html)
- [Unity 6000.0 URP 2D Secondary Textures (`_NormalMap`)](https://docs.unity.com/en-us/engine/6000.0/manual/unity2d/2d-urp/2d-index/secondary-textures)
- [Ryan Brucks — Octahedral Impostors](https://shaderbits.com/blog/octahedral-impostors)
- [Amplify Impostors Custom Baking (Albedo / Normal / Depth Outputs)](https://wiki.amplify.pt/index.php?title=Unity_Products:Amplify_Impostors/Custom_Baking)
- [Dead Cells 3D-to-2D Animation Pipeline — Thomas Vasseur (Game Developer)](https://www.gamedeveloper.com/production/art-design-deep-dive-using-a-3d-pipeline-for-2d-animation-in-i-dead-cells-i-)
