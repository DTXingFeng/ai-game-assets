---
name: game-ui-icon-pipeline
description: Auto-slice AI-generated game UI panels and buttons into engine-ready 9-slice assets (Godot 4 StyleBoxTexture .tres + Unity spriteBorder JSON + optional compact center-shrinking) and batch-normalize messy RPG/game icon packs (grid slicing, border-BFS background removal, optical visual-weight centering, safe-area padding, crisp EDT outer outlines/drop shadows, and pack-wide brightness matching). Use when the user wants to 9-slice UI panels/frames/buttons, export Godot StyleBoxTexture or Unity 9-slice metadata, trim redundant 9-slice centers, slice and clean AI icon sheets, normalize game/RPG inventory icons, or add uniform icon outlines and shadows (游戏UI九宫格自动切图, 九宫格边距检测, Godot StyleBoxTexture导出, Unity九宫格, 游戏图标批处理归一化, RPG图标切图去底, 视觉重心居中, 统一描边投影).
---

# Game UI 9-Slice Auto-Slicing & Icon Pack Normalization

Turn raw AI-generated UI frames, buttons, and RPG icon sheets into clean, uniform, engine-ready assets for **Godot 4** and **Unity** using `scripts/ui_icon_pipeline.py` (`numpy`, `scipy`, `Pillow`).

## When to Use Which Subcommand

1. **`nine-slice`**: Input is a UI panel, dialog box, frame, or button PNG/JPG/WebP.
   - Removes outer solid backgrounds safely via border-seeded 4-connected BFS (preserving interior colors) and crops transparent padding.
   - Detects exact `left / right / top / bottom` stretch margins via smoothed adjacent row/column 95th-percentile RGBA gradient profiles (resilient to AI micro-noise while catching corner filigree, bevels, and rivets).
   - Optionally shrinks redundant uniform center rows/columns (`--trim-center --keep-center 4`) to save 60–90%+ texture atlas/VRAM space while keeping corners and borders pixel-accurate.
   - Outputs: `<name>_9slice.png`, `<name>_9slice.json` (with Unity `TextureImporter.spriteBorder` `Vector4(X=left, Y=bottom, Z=right, W=top)`), and a ready-to-drop Godot 4 `StyleBoxTexture` `<name>_9slice.tres`.

2. **`normalize-icons`**: Input is either a `CxR` AI-generated icon grid sheet (e.g. `2x2`, `4x4`) or a folder of individual icon images.
   - Slices grid sheets into individual cells.
   - Runs border-seeded 4-connected BFS background removal + 1px edge color decontamination + isolated noise speckle pruning + zero-RGB alpha hygiene (`alpha == 0 -> RGB = 0`).
   - Fits every icon into a uniform square canvas (`--size 128`) with safe-area padding (`--padding 0.14`) that automatically reserves room for outlines and shadows so nothing clips at the edges.
   - Applies **optical (visual-weight) centering** (`--optical-weight 0.5` blending geometric bounding-box center and alpha-weighted center of mass, clamped strictly inside the safe area) so asymmetric icons (swords, bows, play arrows, potions) look balanced when rendered with simple geometric centering in-engine.
   - Composites crisp Euclidean Distance Transform (EDT) outer outlines and soft Gaussian drop shadows underneath the icon.
   - Optionally equalizes median foreground luminance across the entire pack (`--match-brightness`).

3. **`self-test`**: Runs a synthetic verification suite (ornate 9-slice frame + noisy 2×2 icon sheet) to confirm dependencies and accuracy.

---

## Quick-Start Commands

Locate the bundled script at `<skill_dir>/scripts/ui_icon_pipeline.py`.

### 1. Auto 9-Slice a UI Panel (with Center Trimming + Godot `.tres`)

```bash
python3 scripts/ui_icon_pipeline.py nine-slice panel_raw.png \
  -o ./out_ui \
  --name dialog_frame \
  --remove-bg auto \
  --trim-center \
  --keep-center 4 \
  --res-prefix "res://assets/ui"
```

Key options for `nine-slice`:
- `--symmetric`: Enforce `left == right` and `top == bottom` margins.
- `--tolerance <float>`: Override adaptive gradient tolerance (default: auto-calibrated from the center noise floor). Increase to `10–16` for heavily textured parchment/stone centers; decrease to `2–4` for crisp pixel art.
- `--keep-center <int>`: Minimum center pixels retained when `--trim-center` is enabled (default `4` to avoid bilinear filtering bleed in Godot/Unity).
- `--content-inset <int>`: Add extra interior padding to `content_margin_*` in the generated Godot `.tres`.
- `--axis-stretch-h / --axis-stretch-v`: `0` = Stretch (default), `1` = Tile, `2` = Tile Fit.

### 2. Batch-Normalize an AI Icon Sheet (e.g. 4×4 RPG Inventory Pack)

```bash
python3 scripts/ui_icon_pipeline.py normalize-icons rpg_icons_4x4.png \
  -o ./out_icons \
  --grid 4x4 \
  --size 128 \
  --padding 0.14 \
  --remove-bg auto \
  --optical-weight 0.5 \
  --outline-width 2 \
  --outline-color "#141018" \
  --shadow-offset "0,3" \
  --shadow-blur 2.0 \
  --shadow-opacity 0.45 \
  --match-brightness
```

Key options for `normalize-icons`:
- Omit `--grid` when passing a **folder** of individual icon PNGs (`normalize-icons ./raw_icons/ -o ./out_icons`).
- `--pixel-art`: Switches resampling to `NEAREST` and outline rendering to hard 1-bit pixel edges (disables shadow blur).
- `--optical-weight <0.0..1.0>`: `0.0` = strict geometric bbox centering; `0.5` = balanced optical centering (default); `1.0` = pure alpha center-of-mass.
- `--remove-bg auto|off|#RRGGBB`: Use `#RRGGBB` if the outer border contains decorative elements and you want to key against a known background hex color.
- `--target-luma <0..255>`: Pin `--match-brightness` to a fixed Rec.709 luminance instead of the pack median.

### 3. Verify Environment

```bash
python3 scripts/ui_icon_pipeline.py self-test
```

---

## Engine Integration Recipes

### Godot 4 (`StyleBoxTexture` & `NinePatchRect`)
- Copy `<name>_9slice.png` and `<name>_9slice.tres` into the folder matching `--res-prefix` (e.g. `res://assets/ui/`).
- Assign `<name>_9slice.tres` directly to `PanelContainer` (`theme_override_styles/panel`) or `Button` (`normal` / `hover` / `pressed`).
- For pixel-art UI, set **Project Settings → Rendering → Textures → Canvas Textures → Default Texture Filter = Nearest** (or per-node `Texture Filter = Nearest`) and ensure `custom_minimum_size` is at least `(left + right, top + bottom)` so corners never overlap.

### Unity (uGUI `Image` & 2D `SpriteRenderer`)
- Read `unity_sprite_border.vector4` from `<name>_9slice.json` — it is pre-ordered for Unity's exact `TextureImporter.spriteBorder` convention: `new Vector4(X=left, Y=bottom, Z=right, W=top)`.
- In the Texture Inspector, set **Texture Type = Sprite (2D and UI)** and **Mesh Type = Full Rect** (never `Tight`, which breaks 9-slicing), then apply the border in the Sprite Editor or via an `AssetPostprocessor` script:
  ```csharp
  importer.spriteMeshType = SpriteMeshType.FullRect;
  importer.spriteBorder = new Vector4(left, bottom, right, top);
  ```
- Set `Image.type = Image.Type.Sliced` (uGUI) or `SpriteRenderer.drawMode = SpriteDrawMode.Sliced` (2D).

---

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| 9-slice margins are too large / swallow the center | Heavy AI grain or center texture gradient | Raise `--tolerance` (e.g. `12.0`) or omit `--trim-center` for patterned centers |
| 9-slice cuts through corner rivets or rounded bevels | Tolerance too high | Lower `--tolerance` (e.g. `4.0`) |
| Interior dark area of an icon was erased | Not possible with border-BFS unless connected to outer edge via a gap | Lower `--bg-tolerance` (e.g. `18.0`) so background flood doesn't leak through thin outlines |
| Dark/white halo around cut-out icons | Strong JPEG/AI anti-aliased fringe | Increase `--bg-tolerance` slightly (`30–36`) and add a `1.5–2px` dark `--outline-width` |
| Icon shadow or outline touches canvas edge | Too little padding | Increase `--padding` (e.g. `0.16`) or reduce `--shadow-blur` |

## References
- Godot 4 `StyleBoxTexture`: https://docs.godotengine.org/en/stable/classes/class_styleboxtexture.html
- Godot 4 `NinePatchRect`: https://docs.godotengine.org/en/4.4/classes/class_ninepatchrect.html
- Unity 9-Slicing Sprites: https://docs.unity.com/en-us/engine/6000.0/manual/unity2d/sprite/9-slice/set-sprite-9slicing
- Unity `TextureImporter.spriteBorder` (`X=left, Y=bottom, Z=right, W=top`): https://docs.unity3d.com/ScriptReference/TextureImporter-spriteBorder.html
- `kyubuns/Auto9Slicer` (Unity auto 9-slice & center trimming): https://github.com/kyubuns/Auto9Slicer
- `utkaka/ScaleNineSlicer` (Unity 9-slice trimming & preview): https://github.com/utkaka/ScaleNineSlicer
- `vindolin/ninepatch` (Python 9-patch CLI & JSON metadata): https://github.com/vindolin/ninepatch
- Optical Alignment for UI Icons: https://github.com/vinimrdi/optical-alignment-ui/blob/main/skills/optical-alignment-ui/references/shapes-and-icons.md
