---
name: ai-pixel-art-fixer
description: Convert messy, blurry, or off-grid AI-generated pixel art into true 1x1 pixel-perfect game sprites, icons, badges, and textures using FFT gradient-spectrum fractional grid detection, phase-locked lattice alignment, full-resolution border-BFS background removal, two-stage decoupled structure/color reconstruction, perceptual OKLab foreground-only K-Means++ palette snapping, contrast-protected highlight-preserving denoise, and optional 1px dark outline plus safe margin. Use when the user wants to fix AI pixel art, remove mixels, lock small pixel icons/badges to an OKLab palette without color bleed, denoise while preserving 1px highlights/rivets, snap blurry sprites to a true pixel grid, or clean dirty alpha fringes (AI像素图修复, 去除mixels, OKLab锁色板, 保高光去噪, 像素徽章防串色, 像素网格对齐, 像素画降采样, 调色板量化, 游戏精灵去底).
---

# AI Pixel Art Fixer

Recover true 1x1 native-resolution pixel art from AI-generated sprites, icons, badges, and tiles that suffer from inconsistent pseudo-pixel sizes ("mixels"), anti-aliased edge blur, color bleed, and dirty semi-transparent fringes.

## When to Use

- Fixing AI-generated pixel art (characters, props, tiles, icons, rank badges) before importing into Godot, Unity, or Aseprite.
- Eliminating inconsistent "mixels" and anti-aliased ramps where naive nearest-neighbor or Lanczos downscaling fails.
- Locking small pixel icons/badges to a strict metal or retro palette in **perceptual OKLab space** without warm/cool hue drift.
- Cleaning isolated muddy noise pixels via **contrast-protected denoise** (`--keep-contrast 90`) without erasing 1px rivets, eyes, or star-tip highlights.
- Adding a crisp 1px dark outline and transparent safe margin so Godot/Unity shader glows never clip the sprite border.

## Core Pipeline (v3)

1. **Full-Resolution Border-BFS Background Removal (First)**: Runs border-seeded BFS flood-fill at original resolution before downscaling so 1px dark outlines stay sealed.
2. **FFT Gradient-Spectrum Fractional Step & Phase Lock (`detect`)**: Recovers exact fractional pseudo-pixel step `(step_x, step_y)` and sub-pixel phase offset `(offset_x, offset_y)`.
3. **Perceptual OKLab Foreground-Only K-Means++ Palette**: Runs K-Means++ and nearest-palette matching in **OKLab** (`--color-space oklab`, default) strictly on opaque foreground pixels so rare accents and metallic ramps lock accurately without sRGB hue drift.
4. **Two-Stage Majority-Vote Reconstruction**: Uses center-weighted majority vote per lattice cell with configurable alpha duty-cycle (`--coverage 0.45`) and either true-color mean recovery or strict palette snapping.
5. **Contrast-Protected Highlight-Preserving Denoise & Polish**: Optional `--denoise-passes 2 --keep-contrast 90` removes isolated low-contrast stray pixels while locking high-contrast 1px highlights untouched, followed by optional `--prune-specks`, `--safe-margin 2`, and `--outline-color 080710`.

## Workflow

### Step 1: Inspect the Detected Pseudo-Pixel Grid

```bash
python3 scripts/pixel_fixer.py detect --input sprite_ai.png
```

### Step 2: Fix and Downscale to Native 1x1 Pixel Art

True-color two-stage mode:

```bash
python3 scripts/pixel_fixer.py fix \
  --input sprite_ai.png \
  --output sprite_clean.png \
  --transparent-bg
```

Strict OKLab palette lock + contrast-protected denoise + 1px dark outline (ideal for small pixel icons/badges):

```bash
python3 scripts/pixel_fixer.py fix \
  --input badge_ai.png \
  --output badge_clean.png \
  --mode palette \
  --color-space oklab \
  --palette "38252b,69361e,9e5423,d47d26,f5ad38,ffd763,fff0a8,fffbe6,8ce0eb" \
  --coverage 0.45 \
  --denoise-passes 2 \
  --keep-contrast 90 \
  --prune-specks 4 \
  --safe-margin 2 \
  --outline-color 080710 \
  --transparent-bg \
  --upscale 4
```

### Step 3: Batch Process a Folder

```bash
python3 scripts/pixel_fixer.py batch \
  --input-dir raw_sprites/ \
  --output-dir clean_sprites/ \
  --transparent-bg \
  --colors 24 \
  --denoise-passes 2
```

## Validation

```bash
python3 scripts/pixel_fixer.py self-test
```

Expected output: `SELF-TEST PASSED` confirming FFT fractional step recovery, OKLab accent preservation, contrast-protected denoise (noise removed while 1px rivet preserved), and safe-margin outline padding.

## Gotchas

- **Feed full-resolution inputs**: Never pre-resize an AI sprite with bilinear or Lanczos before running `pixel_fixer.py`.
- **Tune `--keep-contrast` for your palette**: `90` (0-255 luminance scale) preserves bright 1px metallic rivets and glowing eyes while swallowing same-hue muddy speckles; lower to `50-65` for low-contrast pastel palettes.
- **Integer upscaling only**: Always use `--upscale 2/4/8` (nearest-neighbor) when enlarging for UI previews.
