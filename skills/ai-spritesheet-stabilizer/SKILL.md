---
name: ai-spritesheet-stabilizer
description: Slice, remove backgrounds, stabilize foot-anchor jitter, normalize character scale, register independently annotated landmarks without resampling, and repack messy AI-generated 2D sprite sheets into engine-ready PNG atlases, preview GIFs, Godot 4 SpriteFrames (.tres), and Unity/Phaser JSON metadata. Uses border-seeded BFS flood-fill chroma keying (preserving interior green armor/leaves), spill suppression, and integer-pixel bottom-center foot baseline locking. Use when the user wants to fix jittery AI sprite sheets, align character animation frames, lock foot baselines, remove green-screen backgrounds safely, or export Godot/Unity sprite sheets (AI序列帧对齐, 精灵表去抖动, 脚底锚点对齐, 绿幕抠图防穿帮, 动画序列帧切片, Godot SpriteFrames导出).
---

# AI Sprite Sheet Stabilizer

For a fixed-view guide from explicit skeletal poses before style generation, use [game-motion-reference-pipeline](../game-motion-reference-pipeline/SKILL.md). A stabilized baseline alone does not prove contact or natural motion.

**Prefer [lossless landmark registration](references/landmark-registration.md)** when a changing pose alters the silhouette or when a real root/contact track is available. Bounding-box centering and height normalization can introduce jitter and erase intended motion; use them only when those assumptions fit. The explicit registration mode preserves original RGBA and authored offsets. It needs transparent equal-grid cells and an independently marked anchor for each frame.

Turn messy, jittering AI-generated 2D character sprite sheets (uneven spacing, floating baselines, inconsistent character heights, noisy green/solid backgrounds) into rock-solid, engine-ready animation sheets with matching preview GIFs, Godot 4 `.tres` (`SpriteFrames`), and Unity/Phaser JSON atlases.

Based on production techniques from SpriteForge (`dev.to/woojinlim530`), `camenduru/TostAI-Sprite-Sheet-Studio`, and `alydperri/spritesheet-animation-tool`.

## When to Use

- Fixing AI-generated walk, idle, run, or attack sprite sheets where the character bounces vertically, drifts horizontally, or changes height between frames.
- Removing green-screen or solid AI backgrounds without destroying matching colors (like green armor, capes, or leaves) inside the character.
- Repacking uneven or irregular AI sheets into a uniform grid with clean margins.
- Generating instant GIF motion previews and Godot 4 `.tres` / Unity JSON slice metadata in one pass.

## Core Principles

1. **Border-Seeded BFS Flood-Fill (Never Global Chroma Key)**: Global color keying punches holes in green armor or foliage inside a sprite. Seeding BFS strictly from the outer border of each sliced cell removes only the exterior backdrop, followed by 1px border spill desaturation to eliminate color fringes.
2. **Integer-Pixel Pivot Alignment**: Half-pixel centers (`x.5`) cause adjacent frames to land 1px apart and still jitter. Every frame's anchor is snapped to exact integer coordinates.
3. **Foot-Baseline Locking (`Y = 94%`) + Optional Height Normalization**: For grounded animations (walk/idle/attack), lock every frame's opaque bottom edge to a consistent baseline (`--baseline-ratio 0.94`) and optionally scale each frame to the median character height (`--normalize-height`). For jumps or flying loops, use `--anchor preserve-vertical` so X stays centered while vertical motion is preserved.

## Workflow

### Step 1: Stabilize a Uniform-Grid AI Sprite Sheet

```bash
python3 scripts/spritesheet_stabilizer.py stabilize \
  --input walk_raw.png \
  --output walk_clean.png \
  --grid 4x2 \
  --remove-bg \
  --normalize-height \
  --gif-out walk_preview.gif \
  --godot-tres walk.tres \
  --json-out walk.json
```

- `--grid COLSxROWS`: Slices the input into an exact uniform grid (e.g. `4x2`, `8x1`). Omit `--grid` to auto-detect frame bounding boxes from transparency/background gaps when AI spacing is irregular.
- `--anchor`: `bottom-center` (default for grounded characters), `center` (for projectiles/effects), or `preserve-vertical` (for jumps where Y bounce is intentional).
- `--cell-size WxH`: Optional fixed output cell size (e.g. `128x128`). If omitted, automatically fits the full motion envelope plus `--padding` (default `8` px). Fixed cells use one shared scale for the sequence, reserving padding and preserving the jump trajectory relative to the lowest original foot position. The JSON reports the effective integer baseline and applied scale.
- `--pixel-art`: Uses nearest-neighbor scaling when `--normalize-height` is enabled, keeping crisp 1px edges.

### Step 2: Inspect the Animated GIF Preview

Open `walk_preview.gif` (default `--fps 8`) to check that intended root movement, contact and clean edges are preserved before importing into your game engine.

### Step 3: Import into Godot 4 or Unity

- **Godot 4**: Place `walk_clean.png` and `walk.tres` in the same `res://` folder, then assign `walk.tres` directly to an `AnimatedSprite2D`'s `Sprite Frames` property.
- **Unity / Phaser**: Load `walk_clean.png` alongside `walk.json` (standard frame rectangles + normalized `bottom-center` pivot coordinates).

## Validation

Run the built-in self-test to verify BFS background removal (with interior green preservation), uneven-scale normalization, integer foot-anchor locking, GIF output, and Godot `.tres` / JSON generation:

```bash
python3 scripts/spritesheet_stabilizer.py self-test
```

Expected output: `SELF-TEST PASSED` with verified baseline variance (`<= 1px`) and interior color retention.

## Gotchas

- **Jump or hover animations**: Never use `--anchor bottom-center` on a jump cycle—it pins the character's feet to the floor in midair. Switch to `--anchor preserve-vertical` instead.
- **Noisy AI green screens**: If faint green halo pixels remain around the outline, raise `--bg-tolerance` from `32` to `45-55` and keep `--despill` enabled (default on).
- **Detached floating weapons/particles**: In auto-slice mode (no `--grid`), small detached parts can split into separate frames. Use `--grid COLSxROWS` whenever the AI sheet follows an approximate grid.
