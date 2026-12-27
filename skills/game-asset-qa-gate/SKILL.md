---
name: game-asset-qa-gate
description: Cross-domain automated QA gate and self-healing validator for AI-generated game assets (2D sprites, pixel art, sprite sheets, seamless tiles, normal maps, 3D PBR maps, 3D GLB/OBJ meshes, UI 9-slice/icons, VFX flipbooks, and WAV game audio). Enforces quantitative Godot 4, Unity, Unreal Engine, and glTF 2.0 import standards and emits structured JSON PASS/WARN/FAIL reports with exact recommended_skill and repair_command hints for autonomous agent retry loops. Use when the user wants to validate, QA-check, audit, or auto-repair game assets before engine import (游戏资产质检, 自动化QA门禁, 资产验收, 精灵表检查, 像素画网格检测, 无缝贴图接缝检测, 法线贴图校验, 3D模型拓扑与枢轴检查, 游戏音效响度与静音检测, 批量资产目录审计, Godot/Unity/Unreal导入规范校验).
---

# Game Asset QA Gate (`game-asset-qa-gate`)

Scene-level visible contact and measured camera/layer transforms belong to [game-2d-scene-qa](../game-2d-scene-qa/SKILL.md). Per-asset validity does not certify placement.

For same-canvas character expression/differential A/B flicker checks, use the dedicated [character-variant-consistency](../character-variant-consistency/SKILL.md) skill. It requires an independent reference and allowed-edit mask; single-image QA cannot establish this relationship.


The keystone verification gate for autonomous AI game asset pipelines. Run this skill after generating or processing any 2D, 3D, or Audio game asset—or across an entire asset folder—to verify engine-ready quantitative standards and receive structured `PASS / WARN / FAIL` JSON reports with exact `recommended_skill` and `repair_command` hints for automatic self-healing retries.

## Grounded Engine & Specification Standards

Every threshold in `scripts/asset_qa_gate.py` maps directly to official engine import pipelines and standards:

| Domain | Rule ID | Default Threshold | Engine / Spec Grounding |
|---|---|---|---|
| **2D** | `NON_POWER_OF_TWO` | `W, H` both `2^n` (`WARN` by default) | Khronos `glTF-Validator` NPOT warning; Unity TextureImporter NPOT/PVRTC scaling; Godot VRAM compression & mipmap chains |
| **2D** | `ALPHA_FRINGE_DIRTY_RGB` | `<= 5.0%` of 2px exterior `alpha==0` ring deviating `> 35` RGB from nearest opaque pixel | Godot `Process > Fix Alpha Border` bilinear halo mitigation |
| **2D** | `PIXEL_ART_GRID_SNR_LOW` | FFT gradient peak/median SNR `>= 5.0` (or native 1x1 `<= 128px`, `<= 64` colors, `<= 2%` semi-alpha) | Eliminates blurry AI mixels before Godot Lossless / Nearest-neighbor pixel-art import |
| **2D** | `SEAMLESS_WRAP_DISCONTINUITY` | Periodic wrap-edge / interior gradient ratio `<= 2.2x` | Prevents visible tiling seams on repeating terrain/material UV wraps |
| **2D** | `NORMAL_MAP_NEGATIVE_Z` / `NORMAL_MAP_NON_UNIT_LENGTH` | `<= 1.0%` pixels with `Z <= 0`, `mean Z >= 0.2`, `mean |len - 1| <= 0.12` | Godot OpenGL tangent-space normal map (`X+, Y+, Z+`) and `RGTC` normal compression |
| **3D** | `MESH_TRIANGLE_BUDGET_EXCEEDED` | `<= 50,000` triangles (configurable) | Unreal Data Validation performance budgets & real-time LOD targets |
| **3D** | `MESH_NON_MANIFOLD_EDGES` / `MESH_NOT_WATERTIGHT` | `0` non-manifold edges (`> 2` incident faces); watertight `WARN` (`FAIL` with `--require-watertight`) | Clean manifold topology for lighting, baking, and physics collision |
| **3D** | `MESH_SUSPECTED_DEBRIS` / `MESH_MULTIPART_REVIEW` | Auto: distant tiny (<2% of largest area) components fail heuristic; other multipart geometry warns | Spatial AABB proximity after position welding; not semantic classification |
| **3D** | `MESH_FLOATING_ISLANDS` | Only explicit `--max-islands N` / `--island-policy single` | Strict project-specific limit; no destructive auto-repair suggestion |
| **3D** | `MESH_PIVOT_NOT_GROUNDED` | Bottom-center offset `<= 0.05m` from `(0, 0, 0)` (`+Y` up) | glTF 2.0 / Godot / Unity grounded placement pivot |
| **3D** | `MESH_METRIC_SCALE_OUT_OF_BOUNDS` | Max extent within `[0.05m, 20.0m]` | glTF 2.0 real-world meter scale convention |
| **Audio** | `AUDIO_LEADING_SILENCE` | `<= 20.0 ms` below `-50 dBFS` | Godot WAV `Trim` (`-50 dB`) latency elimination |
| **Audio** | `AUDIO_CLIPPING` | Peak `<= -0.1 dBFS` and `0` clipped samples (`>= 0.999`) | Prevents digital distortion across mixer buses |
| **Audio** | `AUDIO_RMS_OUT_OF_RANGE` | Active RMS within `[-30.0, -6.0] dBFS` | Consistent in-game loudness across SFX/BGM |
| **Audio** | `AUDIO_CHANNEL_POLICY_MISMATCH` | `mono` (1ch) for 3D SFX, `stereo` (2ch) for BGM/ambient | Unity AudioClip `Force To Mono` for 3D spatialized SFX |
| **Audio** | `AUDIO_LOOP_SEAM_CLICK` | Wrap sample jump `<= 0.05` and edge RMS jump `<= 6.0 dB` | Seamless zero-click looping for ambient/BGM WAVs |

These numeric limits are repository QA policies, not universal engine requirements. Auto island mode retains counts and flags plausible debris; for reviewed multipart props use `--island-policy multipart` (distant tiny pieces remain WARN); for a true single shell use `--island-policy single` or an explicit `--max-islands N`. AABB proximity is conservative and cannot prove intent. Never remove geometry merely to satisfy a component count.

## Autonomous Self-Healing Loop

When running in an automated agent workflow:

1. **Validate** the generated asset or directory with `asset_qa_gate.py`.
2. **Inspect** the JSON output (`status`, `violations`, `recommended_skill`, `repair_command`).
3. **If `status == "FAIL"`**:
   - Invoke the listed `recommended_skill` (or run `repair_command` directly).
   - Re-run `asset_qa_gate.py` on the repaired output until `status == "PASS"` (cap retries at 2–3 passes).

### Ecosystem Skill Routing Map

| Violation / Asset Type | `recommended_skill` |
|---|---|
| Pixel art mixels / low FFT grid SNR | `ai-pixel-art-fixer` |
| Tiling wrap seam discontinuity | `seamless-terrain-tileset` |
| 2D sprite tangent-space normal map errors | `sprite-normal-map-gen` |
| Transparent alpha fringe (any 2D asset) | `game-asset-qa-gate repair-alpha` |
| Sprite sheet NPOT / alignment | `ai-spritesheet-stabilizer` |
| PBR texture / 3D material normal or POT issues | `pbr-material-extractor` |
| 3D mesh topology, islands, pivot, scale, LOD budget | `ai-3d-mesh-pipeline` |
| UI panel / icon normalization | `game-ui-icon-pipeline` |
| VFX flipbook alpha / premultiply issues | `game-vfx-flipbook-pipeline` |
| WAV silence lag, clipping, RMS, mono/stereo, loop click | `game-audio-sfx-pipeline` |

## CLI Usage

### 1. Validate a 2D Image (`check-2d`)
```bash
# Sprite / sprite sheet (alpha fringe + POT)
python3 scripts/asset_qa_gate.py check-2d hero_walk_sheet.png --asset-hint spritesheet

# Pixel art (FFT grid SNR + binary alpha)
python3 scripts/asset_qa_gate.py check-2d hero_pixel.png --pixel-art

# Seamless terrain tile (periodic wrap seam ratio)
python3 scripts/asset_qa_gate.py check-2d grass_tile.png --seamless

# Tangent-space normal map (unit length + Z > 0)
python3 scripts/asset_qa_gate.py check-2d hero_normal.png --normal-map
```

### 2. Validate a 3D Mesh (`check-3d`)
```bash
python3 scripts/asset_qa_gate.py check-3d prop_clean.glb \
  --max-triangles 25000 \
  --min-scale-m 0.1 \
  --max-scale-m 5.0 \
  --max-pivot-offset-m 0.05 \
  --island-policy auto
```

### 3. Validate Game Audio (`check-audio`)
```bash
# 3D SFX (mono policy, leading silence, peak/RMS)
python3 scripts/asset_qa_gate.py check-audio sword_hit.wav --channel-policy mono

# Seamless ambient/BGM loop
python3 scripts/asset_qa_gate.py check-audio forest_ambient_loop.wav --channel-policy stereo --loop
```

### 4. Audit an Entire Asset Directory (`audit-dir`)
```bash
python3 scripts/asset_qa_gate.py audit-dir ./assets --output qa_report.json
# Optional explicit manifest:
python3 scripts/asset_qa_gate.py audit-dir ./assets --manifest qa_manifest.json --output qa_report.json
```

### 5. Run Built-in Self-Test (`self-test`)
```bash
python3 scripts/asset_qa_gate.py self-test
```

## Exit Codes
- `0`: Asset(s) `PASS` (or `WARN` only), or `self-test` passed.
- `1`: One or more `FAIL` violations detected (CI/CD gate failure).

### Repair transparent fringe without re-slicing

```bash
python3 scripts/asset_qa_gate.py repair-alpha sprite.png --output sprite_fixed.png
```

Copies nearest edge RGB into the two-pixel transparent ring, preserving all nonzero-alpha pixels, alpha values, and dimensions. Re-check the repaired PNG with the original QA flags; unrelated warnings (e.g. NPOT) remain.
