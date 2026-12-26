---
name: game-sdf-font-atlas
description: Optional offline SDF font atlas export (TTF/OTF/TTC, fixed UTF-8 charset, BMFont/JSON, Godot/Unity/Phaser). Prefer native font/MSDF import when suitable. Use for portable bitmap atlases or fixed glyph sets, not general text layout. (SDF字体图集, BMFont, CJK字库)
---

# Game SDF Font Atlas Generator

## Selection policy

For Godot projects with normal TTF/OTF and dynamic text, use the engine’s native MSDF import first. This offline SDF atlas is useful for fixed glyph sets, external atlas consumers or portable assets; it is not a replacement for text shaping, fallback or native font handling. See [skill lifecycle policy](../../docs/skill-management.md).


Generate compact, GPU-ready Signed Distance Field (SDF) font atlases from `.ttf`/`.otf` fonts with exact dual Euclidean Distance Transforms, Power-of-Two (POT) MaxRects BSSF packing, AngelCode BMFont (`.fnt`) export, engine JSON metrics, and 3x magnified shader previews.

## Core Engineering Principles

1. **Oversampled Dual Euclidean Distance Transform (Valve SIGGRAPH 2007)**:
   - Based on Chris Green's *Improved Alpha-Tested Magnification for Vector Textures and Special Effects* (Valve, SIGGRAPH 2007), each glyph is rasterized at `oversample × font_size` (default `4x`, e.g. `192px` for a `48px` atlas glyph) inside a guard-banded canvas so exterior distances never clip at tile edges.
   - Exact signed distance is computed with dual `scipy.ndimage.distance_transform_edt`:
     - `inside_dist = distance_transform_edt(inside)`
     - `outside_dist = distance_transform_edt(~inside)`
     - `sd_hi = np.where(inside, inside_dist - 0.5, -(outside_dist - 0.5))`
   - Subtracting `0.5px` places the exact `0.0` zero-crossing cleanly on the pixel boundary between inside and outside pixels with unit gradient slope (no 2-pixel jump across the contour).
   - Box-average downsampling converts `sd_hi` back to target atlas resolution in atlas-pixel units, normalized by `--spread` (default `8.0px`) into `uint8 [0, 255]` where **`128` (`~0.50`) is the exact glyph contour**, `> 128` is interior, and `< 128` is exterior.
2. **Power-of-Two (POT) MaxRects Best-Short-Side-Fit (BSSF) Packing**:
   - Glyphs are sorted descending by longest side, then area, and packed into the smallest Power-of-Two `(W, H)` atlas (`64` up to `--max-size`, default `4096`) with `--padding` gutter pixels (default `2`) between cells and along the outer border to eliminate bilinear sampling bleed from adjacent glyphs.
3. **AngelCode BMFont (`.fnt`) & Multi-Engine Metadata**:
   - Emits strict AngelCode BMFont text format (`info`, `common`, `page`, `chars`, `char`, `kernings`, `kerning`) compatible with **Godot 4** (`FontFile` / `ResourceImporterBMFont`), **Phaser**, **Cocos**, and **LibGDX**.
   - Emits `font_sdf.json` with exact floating-point `xoffset`, `yoffset`, `xadvance`, `bearing_x`, `bearing_y`, top-left UVs (`u0, v0, u1, v1`), OpenGL/Unity bottom-left UVs (`u0_gl, v0_gl, u1_gl, v1_gl`), and kerning pairs.
4. **Resolution-Independent Shader Effects**:
   - Because hardware bilinear interpolation reconstructs the linear distance gradient smoothly under magnification, a single SDF texture supports crisp anti-aliased text (`smoothstep(0.5 - w, 0.5 + w, sdf)`), zero-extra-draw-call outlines (shifting the threshold outward), and soft drop shadows (sampling a UV-offset copy with wider smoothing).

## Usage

Run the bundled CLI script `scripts/sdf_font_atlas.py` (requires Python 3, `numpy`, `scipy`, `Pillow`):

### 1. Generate an SDF Font Atlas

```bash
python3 scripts/sdf_font_atlas.py generate \
  --font /path/to/MyFont.ttf \
  --out-dir ./output/ui_font \
  --name font_sdf \
  --font-size 48 \
  --oversample 4 \
  --spread 8.0 \
  --padding 2 \
  --charset ascii
```

For Chinese/CJK game UI fonts (including `.ttc` font collections such as `NotoSansCJK-Bold.ttc`), pass `--font-index` (e.g. `2` for Simplified Chinese SC), use `--charset ascii+cjk-game` (built-in 460+ ASCII + common Chinese RPG/UI glyphs), or pass `--charset-file ./localization_strings.txt` to extract every unique character from your game's localization table automatically.

Omit `--font` to auto-discover a clean system TrueType font. Outputs:
- `font_sdf.png` — 8-bit grayscale SDF atlas (`128 = edge`).
- `font_sdf.fnt` — AngelCode BMFont text descriptor.
- `font_sdf.json` — Engine-agnostic JSON metrics & UV table.

### 2. Render a 3x Magnified SDF Preview (AA + Outline + Drop Shadow)

```bash
python3 scripts/sdf_font_atlas.py preview \
  --atlas-json ./output/ui_font/font_sdf.json \
  --text "LEVEL UP! 123" \
  --out ./output/ui_font/preview_3x.png \
  --scale 3.0 \
  --outline 2.0
```

### 3. Run Automated Self-Test

```bash
python3 scripts/sdf_font_atlas.py self-test
```

Verifies POT dimensions, zero glyph overlaps, `~128` contour edge value, monotonic distance gradient, AngelCode `.fnt` schema validity, and crisp 3x preview rendering.

## Engine Integration

### Godot 4 (`FontFile` / BMFont + CanvasItem SDF Shader)
- Place `font_sdf.fnt` and `font_sdf.png` together in your Godot project (`res://fonts/`). Godot's `ResourceImporterBMFont` imports `.fnt` directly as a `FontFile`.
- For SDF rendering in a custom `ShaderMaterial` (`shader_type canvas_item;`):
```glsl
shader_type canvas_item;
uniform vec4 fill_color : source_color = vec4(1.0);
uniform vec4 outline_color : source_color = vec4(0.1, 0.37, 0.73, 1.0);
uniform float outline_width = 0.12; // in normalized SDF units

void fragment() {
    float d = texture(TEXTURE, UV).r;
    float w = max(fwidth(d), 0.01);
    float fill_a = smoothstep(0.5 - w, 0.5 + w, d);
    float out_a = smoothstep(0.5 - outline_width - w, 0.5 - outline_width + w, d);
    vec3 col = mix(outline_color.rgb, fill_color.rgb, fill_a);
    COLOR = vec4(col, out_a * fill_color.a);
}
```

### Unity TextMeshPro / Custom UI Shader
- Unity TextMeshPro uses single-channel Distance Field atlases with `0.5` as the glyph edge and material shader parameters for Dilate, Outline, and Underlay (Drop Shadow).
- For custom UI/mesh text renderers, import `font_sdf.png` with **Filter Mode = Bilinear**, **sRGB = Off** (linear data), and **Compression = None** (or uncompressed R8) to avoid DXT/BC block artifacts in the distance field, and read `u0_gl, v0_gl, u1_gl, v1_gl` from `font_sdf.json`.

### Phaser 3/4
- Phaser's `BitmapText` (`this.load.bitmapFont`) consumes AngelCode BMFont XML; convert `font_sdf.fnt` or use `font_sdf.json` with a custom WebGL SDF pipeline for crisp scaled UI text.

## Verified References

- Chris Green (Valve, SIGGRAPH 2007), *Improved Alpha-Tested Magnification for Vector Textures and Special Effects*: https://steamcdn-a.akamaihd.net/apps/valve/2007/SIGGRAPH2007_AlphaTestedMagnification.pdf
- Viktor Chlumský, `msdf-atlas-gen`: https://github.com/Chlumsky/msdf-atlas-gen
- soimy, `msdf-bmfont-xml`: https://github.com/soimy/msdf-bmfont-xml
- AngelCode BMFont File Format Specification: https://www.angelcode.com/products/bmfont/doc/file_format.html
- Godot 4 `FontFile` & Using Fonts (BMFont `.fnt`): https://docs.godotengine.org/en/stable/classes/class_fontfile.html and https://docs.godotengine.org/en/stable/tutorials/ui/gui_using_fonts.html
- Unity TextMeshPro Font Assets (Distance Field): https://docs.unity3d.com/Packages/com.unity.textmeshpro@3.2/manual/FontAssets.html
- Phaser `BitmapText` Documentation: https://phaser.io/oss/docs/api-documentation/class/gameobjects-bitmaptext
