---
name: game-texture-atlas-packer
description: >-
  Pack loose 2D game sprites and UI icons into GPU-ready texture atlases using
  MaxRects Best-Short-Side-Fit (BSSF) bin packing, transparent bounding-box
  trimming with pivot preservation, 1-2px edge pixel extrusion to eliminate
  bilinear/mipmap texture bleeding, Power-of-Two (POT) sizing, and multi-engine
  export (TexturePacker JSON Hash for Phaser/PixiJS, Godot 4 AtlasTexture .tres,
  and Unity 2D SpriteSheet JSON). Use when the user wants to pack game sprites
  into a texture atlas, reduce draw calls, trim transparent sprite margins,
  extrude sprite borders to fix atlas bleeding/seams, generate POT sprite sheets,
  or export Godot 4 AtlasTexture / Unity / Phaser / PixiJS atlas metadata
  (游戏纹理图集打包, MaxRects装箱算法, 精灵图集合并, 透明边缘裁剪, 像素边缘外扩防渗色,
  二次幂图集, POT纹理, TexturePacker JSON, Godot 4 AtlasTexture, Unity精灵图集,
  Phaser/PixiJS图集导出, 减少Draw Call).
---

# Game Texture Atlas Packer

Pack folders of loose RGBA PNG sprites into compact, GPU-ready texture atlases with lossless transparent trimming, edge pixel extrusion, Power-of-Two (POT) sizing, and native multi-engine descriptors.

## Core Engineering Principles

1. **MaxRects Best-Short-Side-Fit (BSSF)**:
   - Based on Jukka Jylänki's `RectangleBinPack` (`MaxRectsBinPack`), the packer maintains a list of maximal free rectangles and places each sprite (sorted descending by longest side, then area) into the free rectangle minimizing `min(|fr.w - w|, |fr.h - h|)` with `max(...)` tie-breaking.
   - Intersected free rectangles are split into up to 4 maximal sub-rectangles and pruned for containment (`is_contained_in`), achieving high packing density without uniform-grid VRAM waste.
2. **Transparent Bounding-Box Trimming with Pivot Preservation**:
   - Scans `alpha > alpha_threshold` (default `0`) to crop empty transparent margins while preserving exact original canvas dimensions (`sourceSize`) and crop offsets (`spriteSourceSize`).
   - Preserves original sprite pivots across engines:
     - **TexturePacker / Phaser / PixiJS**: writes `frame`, `spriteSourceSize`, `sourceSize`, `trimmed`, `rotated: false`, and `pivot`.
     - **Godot 4 `AtlasTexture` (`.tres`)**: writes `region = Rect2(fx, fy, fw, fh)`, `margin = Rect2(trim_x, trim_y, orig_w - trim_w, orig_h - trim_h)`, and `filter_clip = true`.
     - **Unity 2D SpriteSheet JSON**: converts top-left atlas coordinates to Unity bottom-left Y-up coordinates and computes trim-compensated normalized pivots so sprites never shift when trimmed asymmetrically.
3. **Edge Pixel Extrusion (Anti-Bleeding)**:
   - Duplicates each sprite's outer 1px perimeter outward by `--extrude` pixels (default `2`) across all 4 edge strips and all 4 corner blocks, outside the UV `frame` rectangle.
   - Prevents GPU bilinear filtering, sub-pixel camera movement, and mipmap downsampling from sampling neighboring sprites or transparent black gutters.
   - Separates extruded footprints by `--padding` transparent gutter pixels (default `2`).
4. **Power-of-Two (POT) vs. Tight Sizing**:
   - `--pot` searches candidate Power-of-Two pairs (`16` to `--max-size`, default `4096`) sorted by minimum area and aspect ratio closest to square—required for legacy mobile/WebGL block compression (ETC2, PVRTC) and clean mipmap chains.
   - Omitting `--pot` packs into a minimal tight bounding box.

## Usage

Run the bundled CLI script `scripts/atlas_packer.py` (requires Python 3, `numpy`, `Pillow`):

### 1. Pack Sprites into an Atlas

```bash
python3 scripts/atlas_packer.py pack <input_sprites_dir> <output_dir> \
  --name atlas \
  --extrude 2 \
  --padding 2 \
  --pot \
  --godot-dir <output_dir>/godot_tres \
  --godot-res-path res://assets/atlas.png \
  --unity-json <output_dir>/unity_spritesheet.json
```

Key options:
- `--extrude <int>`: Outer edge duplication in pixels (default `2`; use `1` for crisp 2D sprites, `2` for mipmapped or tile-heavy atlases, `0` to disable).
- `--padding <int>`: Transparent gutter between extruded blocks in pixels (default `2`).
- `--border-padding <int>`: Outer padding around the entire atlas edge (default `0`).
- `--pot`: Enforce Power-of-Two atlas dimensions.
- `--no-trim`: Keep original untrimmed sprite dimensions.
- `--alpha-threshold <0-254>`: Treat pixels with `alpha <= threshold` as transparent during trimming (default `0`).
- `--max-size <int>`: Maximum atlas width/height (default `4096`).
- `--godot-dir <path>` & `--godot-res-path <res://...>`: Export one Godot 4 `AtlasTexture` `.tres` resource per sprite.
- `--unity-json <path>`: Export Unity 2D bottom-left Y-up SpriteSheet JSON with trim-adjusted pivots.

### 2. Verify Round-Trip Unpacking

Reconstructs full-size untrimmed RGBA PNGs from `atlas.png` + `atlas.json`:

```bash
python3 scripts/atlas_packer.py unpack <output_dir>/atlas.png <output_dir>/atlas.json <unpacked_dir>
```

### 3. Run Built-In Self-Test

Synthesizes 12 varied-size RGBA sprites with asymmetric transparent margins, packs with `--extrude 2 --pot`, and verifies POT sizing, zero overlaps, exact edge/corner extrusion pixels, lossless round-trip unpack recovery, and valid JSON + Godot 4 `.tres` outputs:

```bash
python3 scripts/atlas_packer.py self-test
```

## Engine Integration Quick Reference

- **Godot 4**: Copy `atlas.png` and `godot_tres/*.tres` into your project matching `--godot-res-path`. Assign any `.tres` `AtlasTexture` directly to `Sprite2D.texture`, `TextureRect.texture`, or `AnimatedSprite2D` frames. Keep texture wrap mode on **Clamp** (disabled Repeat).
- **Phaser 3 / 4**: Load with `this.load.atlas('key', 'atlas.png', 'atlas.json')` (auto-detected as TexturePacker JSON Hash).
- **PixiJS v7 / v8**: Load `atlas.json` via `Assets.load('atlas.json')` or `new Spritesheet(baseTexture, atlasData)`.
- **Unity 2D**: Import `atlas.png` with **Sprite Mode: Multiple**, **Wrap Mode: Clamp**, and apply `unity_spritesheet.json` rects and pivots via an `AssetPostprocessor` / `ISpriteEditorDataProvider` editor script.

## References

- Jukka Jylänki, `RectangleBinPack` (`MaxRectsBinPack.h`): https://github.com/juj/RectangleBinPack
- Godot 4 `AtlasTexture` Class Reference: https://docs.godotengine.org/en/latest/classes/class_atlastexture.html
- PixiJS Spritesheets Guide (JSON Hash): https://pixijs.com/7.x/guides/components/sprite-sheets
- Phaser TextureManager (JSON Hash / Array): https://docs.phaser.io/api-documentation/class/textures-texturemanager
- TexturePacker CLI Parameters (`--extrude`, `--padding`, POT): https://www.codeandweb.com/texturepacker/documentation/commandline/parameters
- Open-Source Reference Packers: `free-tex-packer` (https://github.com/odrick/free-tex-packer) and `crunch` (https://github.com/ChevyRay/crunch)
