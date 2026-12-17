---
name: seamless-terrain-tileset
description: Generate seamless, non-repetitive 2D game terrain textures and Dual-Grid 16-tile tilesets from single AI-generated images without blurry edge feathering. Use when the user wants to make seamless game maps, tileable textures (grass, gravel, water, brick walls, stone slabs), Dual-Grid auto-tiling for Godot or Unity, Image Quilting seam carving, or cross-seam AI inpainting masks (无缝地形, 贴图无缝化, 十字重绘, 绕石弯曲裁切, 双网格笔刷, 游戏地图瓦片).
---

# Seamless Terrain & Dual-Grid Tileset

Turn a single AI-generated terrain image into lightweight, seamless, non-repetitive 2D game tilesets (around 350 KB for a full 4-layer map instead of a 60 MB+ 8K static image).

## When to Use

- Making AI-generated game textures seamlessly tileable without visible grid repetition.
- Preparing brick, stone slab, or structured textures for AI cross-seam inpainting.
- Converting organic textures (grass, gravel, dirt, water, snow) into seamless tiles locally without extra AI image generation calls.
- Building a 16-tile Dual-Grid tileset for Godot (`TileMapLayer`) or Unity (`Tilemap`).
- Adding lightweight procedural/overlay terrain interactions (water ripples, snow footprints, grass parting).

## Decision Routing: Choose the Right Method

Pick the pipeline based on the texture structure:

1. **Structured / Geometric Surfaces (brick walls, stone slabs, floor tiles)** -> Use **Cross-Seam Inpainting (`cross-prepare`)**.
   - Shift the image by 50% horizontally and vertically so outer edges meet in a center cross.
   - Paint the center cross seam with a pure magenta mask (`#FF00FF`) and send it to an AI image-editing/inpainting model to fill the seam.
   - Gotcha: Generating many variants via repeated AI edits hits API rate limits quickly. Use this only when preserving rigid geometric alignment is required.

2. **Organic / Natural Surfaces (grass, gravel, water, sand, snow)** -> Use **Single AI Source + Local Algorithm (`quilt` + `dual-grid`)**.
   - Generate the base texture with AI **once**.
   - **NEVER use edge feathering or alpha blur** (`边缘羽化`) at tile boundaries. Feathering destroys crisp pixel/surface detail and creates muddy, blurry seams.
   - Instead, use **Image Quilting** (`quilt`): 20% to 25% overlap band + dynamic programming minimum-error seam carving that routes cuts around stones, clumps, and blades of grass.

## Workflow

### Step 1: Prepare Seamless Base Textures

For **organic textures** (zero extra AI calls):

```bash
python3 scripts/terrain_tools.py quilt \
  --input grass_raw.png \
  --output grass_seamless.png \
  --tile-size 256 \
  --overlap-ratio 0.22 \
  --variants 4
```

- `--overlap-ratio`: Keep between `0.20` and `0.25` (default `0.22`). Too small leaves visible edges; too large reduces variation.
- `--variants`: Generates multiple non-repeating seamless variants from the same single source image.

For **structured textures** (brick/stone):

```bash
python3 scripts/terrain_tools.py cross-prepare \
  --input brick_raw.png \
  --output brick_shifted.png \
  --mask-output brick_mask.png
```

Send `brick_shifted.png` (and `brick_mask.png` if supported) to your AI inpainting tool to seamlessly fill the center cross, then slice or shift back as needed.

### Step 2: Generate 16-Tile Dual-Grid Spritesheet

Convert each seamless terrain texture into a 4x4 (16-tile) Dual-Grid spritesheet representing all `2^4 = 16` corner combinations `(TL, TR, BR, BL)`:

```bash
python3 scripts/terrain_tools.py dual-grid \
  --input grass_seamless.png \
  --output grass_dual_grid.png \
  --cell-size 64 \
  --pixel-art
```

- Omit `--pixel-art` for smooth high-res anti-aliased edges; keep `--pixel-art` for crisp nearest-neighbor pixel art without blurry edges.
- Repeat for each terrain layer (e.g., grass, gravel, water, stone slab) to keep total asset size tiny (~350 KB total).

### Step 3: Engine Setup (Godot / Unity)

- Place the visual `TileMapLayer` / `Tilemap` at an offset of **`(-0.5, -0.5)` tiles** relative to the logical collision/data grid.
- Map each visual tile's 4 corners to the 4 adjacent logical cells `(TL, TR, BR, BL)` bitmask (`0` to `15`).
- Painting single logical cells will automatically produce rounded corners, smooth shorelines, and non-repetitive transitions.

### Step 4: Lightweight Interactive Surface Effects (Optional)

Reuse the same small-texture principle for player-terrain interaction instead of heavy baked animations:

- **Water ripples**: Add one tiny (~5 KB) foam/ripple sprite (`沫花图`) and spawn expanding elliptical ripples at the player's feet when entering water tiles.
- **Snow footprints / Grass parting**: Stamp or offset small directional decal/overlay sprites on the logical grid cells around the actor.

## Validation

Run the built-in self-test to verify Image Quilting, cross-seam preparation, and Dual-Grid generation work in the current environment:

```bash
python3 scripts/terrain_tools.py self-test
```

Expected output: `SELF-TEST PASSED` with zero errors and verified output dimensions.

## Gotchas

- **Never feather edges**: Alpha blending or Gaussian blur across seams ruins pixel art and sharp textures. Always use hard DP seam carving (`quilt`).
- **Keep overlap in 20% to 25%**: Lower than 15% risks cutting straight through stones/features; higher than 30% wastes texture area.
- **Remember the `(-0.5, -0.5)` visual offset**: Without offsetting the visual Dual-Grid layer by half a tile, collisions and painted tiles will be misaligned by half a cell.
