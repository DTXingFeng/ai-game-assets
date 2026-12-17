---
name: ai-pixel-art-fixer
description: Convert messy, blurry, or off-grid AI-generated pixel art into true 1x1 pixel-perfect game sprites and textures using FFT gradient-spectrum fractional grid detection, phase-locked lattice alignment, full-resolution border-BFS background removal, two-stage decoupled structure/color reconstruction, and foreground-only K-Means++ palette snapping. Use when the user wants to fix AI pixel art, remove mixels, snap blurry sprites to a true pixel grid, downscale AI sprites to native resolution, quantize to a retro palette, or clean dirty alpha fringes (AI像素图修复, 去除mixels, 像素网格对齐, 像素画降采样, 调色板量化, 游戏精灵去底).
---

# AI Pixel Art Fixer

Recover true 1x1 native-resolution pixel art from AI-generated sprites, icons, and tiles that suffer from inconsistent pseudo-pixel sizes ("mixels"), anti-aliased edge blur, and dirty semi-transparent fringes.

Based on community techniques from Retro Diffusion's `pixel-art-fixer` (two-stage decoupled structure/color reconstruction), `spritefusion-pixel-snapper`, and `proper-pixel-art`, enhanced with FFT fractional-step phase locking and foreground-only K-Means++ palette quantization.

## When to Use

- Fixing AI-generated pixel art (characters, props, tiles, icons) before importing into Godot, Unity, or Aseprite.
- Eliminating inconsistent "mixels" and anti-aliased ramps where naive nearest-neighbor or Lanczos downscaling fails.
- Snapping an AI sprite to a strict retro color palette (custom hex list or N-color foreground quantization).
- Removing solid or slightly noisy AI backgrounds via full-resolution edge flood-fill without eating thin 1px outlines, and binarizing dirty semi-transparent alpha fringes.
- Batch-cleaning a folder of AI pixel-art assets.

## Core Principle: Why v2 Pipeline Beats Naive Downscaling

Naive downscaling averages across blurred ramps (creating muddy outlines), while downscaling *before* background removal or running global palette quantization on background-heavy sprites breaks thin outlines and wastes palette slots on backdrop gray. This pipeline executes four decoupled steps in strict order:

1. **Full-Resolution Border-BFS Background Removal (First)**: When `--transparent-bg` is enabled, runs border-seeded BFS flood-fill at the original high resolution *before* downscaling. Because 1px dark outlines are still several pixels thick at full resolution, flood-fill stays sealed outside the sprite and never leaks into bright interior blades or highlights.
2. **FFT Gradient-Spectrum Fractional Step & Phase Lock (`detect`)**: Computes horizontal and vertical Sobel/gradient projection profiles, runs a 1D FFT spectrum with parabolic peak interpolation to recover the exact fractional pseudo-pixel step (avoiding integer/harmonic traps), and locks the sub-pixel phase offset `(offset_x, offset_y)` so grid boundaries align directly with actual pixel transitions.
3. **Foreground-Only Farthest-Point K-Means++ Palette**: Runs K-Means++ strictly on opaque foreground pixels (ignoring transparent background) with farthest-point seeding so rare high-contrast accents (gold hilts, glowing eyes, highlights) survive even at 8–16 colors.
4. **Two-Stage Decoupled Structure & Color Reconstruction**:
   - **Stage 1 (Structure)**: Each phase-locked lattice cell runs a center-weighted majority vote over flat color labels (with strict alpha binarization) so edges snap crisply without smearing.
   - **Stage 2 (Color)**:
     - **Default (`--mode true-color`)**: Colors each output pixel using the center-weighted mean of original un-quantized pixels carrying that cell's winning label, preserving crisp outlines and subtle highlights.
     - **Strict Palette (`--mode palette` or `--palette`)**: Locks every output pixel to the foreground K-Means++ palette or a user-supplied hex list.

## Workflow

### Step 1: Inspect the Detected Pseudo-Pixel Grid

Always pass the **original full-resolution** AI image (do not pre-shrink with bilinear/Lanczos):

```bash
python3 scripts/pixel_fixer.py detect --input sprite_ai.png
```

Review the detected `step_x`, `step_y`, `offset_x`, `offset_y`, `snr`, and native `(cols x rows)`. If the image has extreme warping or very low SNR, override with `--pixel-size <float>` in Step 2.

### Step 2: Fix and Downscale to Native 1x1 Pixel Art

True-color two-stage mode (crisp lines + accurate original highlights):

```bash
python3 scripts/pixel_fixer.py fix \
  --input sprite_ai.png \
  --output sprite_clean.png \
  --transparent-bg
```

Strict retro palette mode (foreground-only 16-color K-Means++ quantization, plus 4x nearest-neighbor preview):

```bash
python3 scripts/pixel_fixer.py fix \
  --input sprite_ai.png \
  --output sprite_retro.png \
  --mode palette \
  --colors 16 \
  --transparent-bg \
  --upscale 4
```

Custom hex palette example:

```bash
python3 scripts/pixel_fixer.py fix \
  --input sprite_ai.png \
  --output sprite_pico8.png \
  --palette "0f0f1b,565a75,c6b7be,fafbf6,ff4d6d,29adff,00e436,ffec27" \
  --transparent-bg
```

### Step 3: Batch Process a Folder

```bash
python3 scripts/pixel_fixer.py batch \
  --input-dir raw_sprites/ \
  --output-dir clean_sprites/ \
  --transparent-bg \
  --colors 24
```

## Validation

Run the built-in self-test to verify FFT fractional grid detection, phase locking, full-res background removal, two-stage reconstruction, and foreground-only palette preservation:

```bash
python3 scripts/pixel_fixer.py self-test
```

Expected output: `SELF-TEST PASSED` along with recovered fractional step, SNR, grid dimensions, and accent color preservation stats.

## Gotchas

- **Feed full-resolution inputs**: Never pre-resize an AI sprite with bilinear or Lanczos before running `pixel_fixer.py`; pre-shrinking blurs the gradient spectrum and introduces aliasing.
- **Do not use Lanczos or Bicubic rescaling after fixing**: Always use integer nearest-neighbor scaling (`--upscale 2/4/8`) when enlarging for preview or UI.
- **Background flood-fill tolerance**: Default `--bg-tolerance 18` handles mild JPEG/AI compression noise around flat backgrounds. Raise to `25-35` for gradient-tinted AI backdrops, or omit `--transparent-bg` for full-bleed terrain textures.
- **Avoid over-quantizing complex sprites**: Keep `--colors` at `16-32` for standard 16-bit sprites; lower values (`4-8`) are best reserved for Game Boy / PICO-8 styles.
