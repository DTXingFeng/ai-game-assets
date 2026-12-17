---
name: game-isometric-tile-pipeline
description: >-
  Convert flat top-down textures and 2.5D isometric building/prop renders into
  engine-ready 2:1 dimetric tilesets for Godot 4 (TileSet .tres with tile_shape = 1),
  Tiled (.tsx XML), and Unity 2D Isometric Tilemap JSON. Generates exact 2:1 diamond
  ground tiles with optional 3D cliff extrusion and 4x4 seamless tiling previews,
  computes bottom-diamond Y-sort anchors, and losslessly slices N x M multi-tile
  buildings into depth-sortable vertical strips to prevent Z-fighting. Use when the
  user wants to make isometric game tiles, project top-down textures onto 2:1 diamond
  tiles, extrude isometric cliff blocks, slice tall isometric buildings for Y-sorting,
  or export Godot 4 / Tiled / Unity isometric tilesets (2.5D等距瓦片生成, 2:1菱形地砖,
  等距建筑垂直切条, Y-Sort深度排序防穿模, 等距悬崖厚度挤出, Godot 4等距TileSet导出,
  Tiled TSX等距瓦片集, Unity 2D Isometric Tilemap导出).
---

# Game Isometric Tile Pipeline

Turn raw AI-generated top-down textures and 2.5D isometric building/prop renders into engine-ready **2:1 dimetric** tilesets for **Godot 4**, **Tiled**, and **Unity 2D Isometric Tilemaps**.

## Core Engineering Principles

1. **Exact 2:1 Dimetric Projection & Zero-Overlap Diamond Mask**:
   - Evaluates the inverse dimetric transform at pixel centers `(x + 0.5, y + 0.5)`:
     - `dx = (x + 0.5) / (W / 2) - 1.0`, `dy = (y + 0.5) / (H / 2) - 1.0`
     - `u = 0.5 * (dx + dy + 1.0)`, `v = 0.5 * (dy - dx + 1.0)`
   - The analytical condition `|dx| + |dy| <= 1.0` yields an exact 2-px pixel-art staircase diamond with total area `(W * H) / 2`, tiling seamlessly on `(±W/2, +H/2)` lattice steps with **zero gaps, zero overlap, and zero corner bleed**.
   - `--pixel-art` uses nearest-neighbor sampling and binary alpha (`0`/`255`); default HD mode applies 4×4 supersampled anti-aliasing strictly inside the diamond boundary with bilinear sampling.
2. **2.5D Directional Cliff/Block Extrusion (`--thickness-px`)**:
   - Extrudes the bottom rim of the diamond downward by `T` pixels into a `W × (H + T)` block.
   - Shades the left face darker (`0.68×` with subtle cool tint) and the right face brighter (`0.86×` with subtle warm tint) plus vertical ambient occlusion and strata variation.
   - Automatically renders a `4×4` painter's-order seamless tiling preview PNG to verify edge continuity.
3. **Multi-Tile `N × M` Prop Anchor & Lossless Depth Slicing (`prop-slice`)**:
   - Computes the exact bottom-diamond Y-sort anchor (`origin_x, origin_y`) and per-tile center coordinates for any `N × M` isometric footprint.
   - Slices tall structures vertically into `N + M - 1` diagonal column strips (`--slice-mode strips`, default) or `N × M` full footprint tiles (`--slice-mode grid`), saved as `parts/slice_r{r}_c{c}.png`.
   - Pixel ownership is a strict disjoint partition: compositing all strips back onto the source canvas recovers the original RGBA sprite with **`max_diff == 0`**, allowing characters to walk cleanly in front of and behind tall buildings without Z-fighting.
4. **Unified Multi-Engine Export (`export`)**:
   - Packs ground tiles and sliced prop strips into a uniform grid atlas (`isometric_tileset.png`) with bottom-aligned anchoring.
   - **Godot 4 (`isometric_tileset.tres`)**: Sets `tile_shape = 1` (`TILE_SHAPE_ISOMETRIC`), `tile_layout = 4` (`Diamond Down`), `tile_size = Vector2i(W, H)`, `TileSetAtlasSource` with `texture_region_size`, and per-tile `texture_origin` + `y_sort_origin`.
   - **Tiled (`isometric_tileset.tsx`)**: Emits valid XML with `<grid orientation="isometric" width="W" height="H"/>`, `<tileoffset x="0" y="0"/>`, `objectalignment="bottom"`, and per-tile footprint properties.
   - **Unity 2D (`isometric_tileset.json`)**: Emits `pixelsPerUnit = W`, Grid `cellSize = (1.0, 0.5, 1.0)` (2:1 ratio), `TransparencySortMode = CustomAxis (0, 1, 0)`, bottom-left Y-up sprite rects, and normalized pivots.

## CLI Usage

Run `scripts/iso_tile_pipeline.py` (requires Python 3, `numpy`, `scipy`, `Pillow`):

### 1. Generate a 2:1 Isometric Ground Tile (`ground`)

```bash
python3 scripts/iso_tile_pipeline.py ground topdown_stone.png out/stone_iso.png \
  --tile-width 128 \
  --tile-height 64 \
  --thickness-px 24 \
  --preview out/stone_preview_4x4.png
```

Add `--pixel-art` for crisp 2-px staircase edges with nearest-neighbor sampling and zero alpha fringe.

### 2. Slice a Multi-Tile Building/Prop for Y-Sorting (`prop-slice`)

```bash
python3 scripts/iso_tile_pipeline.py prop-slice tower_2x2.png out/tower_slices \
  --rows 2 \
  --cols 2 \
  --tile-width 128 \
  --tile-height 64 \
  --slice-mode strips
```

Outputs `parts/slice_r{r}_c{c}.png` and `prop_metadata.json` with exact `origin_x, origin_y`, per-strip canvas offsets, and verified `reconstruction_max_diff == 0`.

### 3. Pack & Export Engine Tilesets (`export`)

```bash
python3 scripts/iso_tile_pipeline.py export out/export \
  --ground out/stone_iso.png \
  --prop-dir out/tower_slices \
  --tile-width 128 \
  --tile-height 64 \
  --name isometric_tileset \
  --godot-res-path res://assets/isometric_tileset.png
```

Outputs `isometric_tileset.png`, `isometric_tileset.tres`, `isometric_tileset.tsx`, and `isometric_tileset.json`.

### 4. Run Built-In Self-Test (`self-test`)

Synthesizes a procedural stone/grass texture and a `2×2` isometric tower RGBA sprite, runs `ground`, `prop-slice`, and `export`, and quantitatively validates geometry, zero corner bleed, `.tsx` XML, `.tres` headers, Unity JSON, and exact `max_diff == 0` slice reconstruction:

```bash
python3 scripts/iso_tile_pipeline.py self-test
```

## Engine Integration Quick Reference

- **Godot 4**: Copy `isometric_tileset.png` and `isometric_tileset.tres` into your project matching `--godot-res-path`. Assign `isometric_tileset.tres` to a `TileMapLayer`, enable **Y Sort Enabled** on both the `TileMapLayer` and its parent `Node2D`, and set Default Texture Filter to **Nearest** for pixel art.
- **Tiled**: Open `isometric_tileset.tsx` alongside `isometric_tileset.png` in an **Isometric** map with matching tile width/height (`W × H`).
- **Unity 2D**: Import `isometric_tileset.png` with **Sprite Mode: Multiple** and **Pixels Per Unit = W**. Create an **Isometric Tilemap** with Grid **Cell Size = `(1, 0.5, 1)`**, set the 2D Renderer **Transparency Sort Mode** to **Custom Axis `(0, 1, 0)`**, and apply the sprite rects and pivots from `isometric_tileset.json`.

## Verified References

- Godot 4 `TileSet` Class Reference (`TILE_SHAPE_ISOMETRIC = 1`, `tile_size`): https://docs.godotengine.org/en/stable/classes/class_tileset.html
- Godot 4 Using TileSets Tutorial: https://docs.godotengine.org/en/4.8/tutorials/2d/using_tilesets.html
- Tiled TMX / TSX Map & Tileset XML Format (`<tileset>`, `<tileoffset>`, `<grid orientation="isometric">`): https://doc.mapeditor.org/en/latest/reference/tmx-map-format/
- Unity 2D Create an Isometric Tilemap (`Cell Size` 2:1 ratio, `Transparency Sort Axis`): https://docs.unity.com/en-us/engine/6000.3/manual/unity2d/tilemaps/isometric-tilemap/create-isometric-tilemap
- Unity 2D Import Sprites for an Isometric Tilemap (PPU & Pivot placement): https://docs.unity3d.com/6000.1/Documentation/Manual/tilemaps/work-with-tilemaps/isometric-tilemaps/import-sprites-isometric-tilemap.html
