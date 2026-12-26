---
name: game-asset-pipeline-orchestrator
description: Master cross-skill game asset pipeline orchestrator sitting on top of the entire ai-game-assets skill suite (2D sprites, pixel art, sprite sheets, seamless terrain, PBR materials, UI panels/icons, VFX flipbooks, 3D GLB/OBJ meshes, HDRI skyboxes, and SFX/BGM/dialogue WAVs). Automatically classifies raw files or mixed directories, builds deterministic multi-stage execution plans chaining sibling skill scripts, runs game-asset-qa-gate at the end, and emits unified pipeline_report.json + pipeline_summary.md. Use when the user wants to batch-process mixed game assets, auto-route files across multiple game asset skills, run an end-to-end game asset pipeline with automated QA gating, or preview a multi-skill asset processing plan (游戏资产总控编排器, 多技能自动化管线, 混合资产目录自动分类与路由, 端到端游戏资产批处理, 自动化QA质检闭环, 资产管线报告生成).
---

# Game Asset Pipeline Orchestrator

Master cross-skill orchestrator that sits on top of the `ai-game-assets` skill suite. Given any single raw asset file or mixed directory, it automatically inspects and classifies each file, chains the right sibling skill scripts in deterministic order, validates outputs with `game-asset-qa-gate`, and writes unified machine-readable (`pipeline_report.json`) and human-readable (`pipeline_summary.md`) reports.

## Capability selection

Read the [skill lifecycle policy](../../docs/skill-management.md). Inspect before execution, prefer supplied valid maps/rigs/timing, and use native or specialist tools where suitable. The existing automatic routing is a backward-compatible CPU fallback, not a quality guarantee. In particular, the PBR route estimates material maps from color, and the voice route estimates mouth cues; these are not measured material properties or speech alignment. Use `--native-first` to defer PBR estimation and skip approximate mouth cues while retaining deterministic dialogue mastering. The deferred PBR case is reported as WARN without a generated asset; the flag does not invoke any external tool.

## Routing Matrix Across All Asset Types

| Profile | Detection Cues (Auto Mode) | Stage 1 | Stage 2 | Stage 3 (Optional) | Final QA Gate |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`pixel`** | `.png/.jpg/.webp` with pixel/retro cues or blocky/low-color sprite heuristics | `ai-pixel-art-fixer` (`fix --transparent-bg`) | `sprite-normal-map-gen` (`generate`) |  -  | `game-asset-qa-gate` (`check-2d --asset-hint pixel_art`) |
| **`sprite`** (sheet) | Wide strip (`aspect >= 2.5`) or `sheet`/`walk`/`idle`/`anim` cues | `ai-spritesheet-stabilizer` (`stabilize --remove-bg`) | `sprite-normal-map-gen` (`generate`) |  -  | `game-asset-qa-gate` (`check-2d --asset-hint spritesheet`) |
| **`sprite`** (single) | Transparent RGBA sprite without pixel/sheet cues | `sprite-normal-map-gen` (`generate`) |  -  |  -  | `game-asset-qa-gate` (`check-2d --asset-hint sprite`) |
| **`terrain`** | `terrain`/`tile`/`grass`/`dirt`/`ground`/`seamless` cues or opaque square tile | `seamless-terrain-tileset` (`quilt`) |  -  |  -  | `game-asset-qa-gate` (`check-2d --seamless --asset-hint terrain`) |
| **`pbr`** | `pbr`/`material`/`metal`/`wood`/`brick`/`stone`/`fabric` cues | `pbr-material-extractor` (`extract --godot-tres --unity-mask`) |  -  |  -  | `game-asset-qa-gate` (`check-2d --normal-map --asset-hint normal`) |
| **`ui`** | `ui`/`panel`/`button`/`frame`/`hud`/`9slice`/`icon` cues | `game-ui-icon-pipeline` (`nine-slice` or `normalize-icons`) |  -  |  -  | `game-asset-qa-gate` (`check-2d --asset-hint ui --pot-policy ignore`) |
| **`vfx`** | `vfx`/`fire`/`smoke`/`spark`/`explosion`/`magic`/`slash` cues or black-BG bright core | `game-vfx-flipbook-pipeline` (`extract-alpha`) |  -  |  -  | `game-asset-qa-gate` (`check-2d --asset-hint vfx`) |
| **`mesh3d`** | `.glb`, `.gltf`, `.obj`, `.stl`, `.ply` | `ai-3d-mesh-pipeline` (`clean --preset godot --target-height 1.8 --pivot bottom-center`) | `game-3d-collider-pipeline` (`decompose --engine all --format glb`) | `game-3d-gltf-optimizer` (auto-run if installed) | `game-asset-qa-gate` (`check-3d`) |
| **`hdri`** | `hdri`/`skybox`/`pano`/`equirect` cues or opaque `2:1` wide image (`w >= 512`) | `game-hdri-skybox-pipeline` (`convert`) |  -  |  -  | Preview / report summary |
| **`sfx`** | `.wav/.mp3/.ogg/.flac` (default audio profile) | `game-audio-sfx-pipeline` (`clean --mono`) |  -  |  -  | `game-asset-qa-gate` (`check-audio --channel-policy mono`) |
| **`music`** | Audio with `bgm`/`music`/`loop`/`ambient`/`theme` cues | `game-audio-sfx-pipeline` (`clean`) | `game-audio-sfx-pipeline` (`loop`) |  -  | `game-asset-qa-gate` (`check-audio --loop`) |
| **`voice`** | Audio with `voice`/`npc`/`dialogue`/`speech`/`vo_` cues | `game-voice-dialogue-pipeline` (`master`) | `game-voice-dialogue-pipeline` (`lipsync`) |  -  | `game-asset-qa-gate` (`check-audio --channel-policy mono --max-leading-silence-ms 120`) |

## CLI Usage

```bash
SCRIPT="skills/game-asset-pipeline-orchestrator/scripts/asset_orchestrator.py"

# 1. Inspect a single file or mixed directory (dry classification + routing plan JSON, no writes)
python3 "$SCRIPT" inspect ./raw_assets/
python3 "$SCRIPT" inspect ./raw_assets/hero.png --profile pixel

# 2. Preview execution plan without running sibling scripts
python3 "$SCRIPT" run ./raw_assets/ --output-dir ./processed_assets/ --dry-run

# 3. Execute full multi-skill pipeline + automated QA gate + unified reports
python3 "$SCRIPT" run ./raw_assets/ --output-dir ./processed_assets/

# 4. Override profile or custom skills root, or skip final QA gate
python3 "$SCRIPT" run ./raw_audio/ --output-dir ./clean_sfx/ --profile sfx --skills-root ./skills
python3 "$SCRIPT" run ./raw_assets/ --output-dir ./out/ --skip-qa

# 5. Run end-to-end synthetic verification across 2D pixel + 3D mesh + WAV SFX + QA Gate
python3 "$SCRIPT" self-test
```

## Self-Healing QA Loop Design

1. **Dynamic Discovery**: At startup, `asset_orchestrator.py` locates the sibling `skills/` directory relative to its own path (or `--skills-root`) and inventories every installed skill script. Optional stages (such as `game-3d-gltf-optimizer`) are chained automatically when present and skipped cleanly when absent.
2. **Sequential Stage Chaining**: For each asset, stages execute sequentially inside an isolated per-asset output subdirectory (`<output_dir>/<asset_slug>/`), forwarding each stage's primary output artifact into the next stage. Stdout, stderr, exit code, and elapsed time are captured per stage.
3. **Automated QA Gating**: Unless `--skip-qa` is passed, `game-asset-qa-gate` runs on the final produced asset. Its structured JSON output (`status`, `checks`, `recommended_skill`, `repair_command`) is embedded directly into `pipeline_report.json` and surfaced in `pipeline_summary.md`.
4. **Actionable Repair Hints**: If any asset receives `WARN` or `FAIL`, the report captures the exact failing checks alongside `recommended_skill` and `repair_command` so an autonomous agent or developer can immediately trigger a targeted repair pass and re-validate.
