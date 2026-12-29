# AI Game Assets — Autonomous Game Asset Production Skills

> **Goal:** Enable AI agents to **fully autonomously produce engine-ready game assets of all types** (2D, 2.5D, 3D, Auto-Rigging, GPU Optimization, Physics Colliders, Terrain, HDRI Skyboxes, PBR Materials, UI, Bilingual CJK SDF Fonts, VFX, Color Grading LUTs, SFX, Voice Lip-Sync, Adaptive Music, Procedural WFC/BSP Levels, QA Gate, and Master Pipeline Orchestration) for **Godot 4, Unity, Unreal Engine, Spine, Tiled, FMOD, and Phaser/PixiJS**.

Raw AI-generated assets (images, 3D meshes, SFX, BGM, TTS) almost always break in real game engines: mixels, broken 1px outlines, jittery sprite sheets, visible tile seams, baked lighting in albedo maps, floating 3D mesh debris, UV-seam tearing, concave collider lag, dead-air audio latency, and inconsistent cross-asset color grading.

This repository packages **33 self-tested skills** (`34/34 script self-tests PASS`, zero GPU / zero Blender required for core downstream processing; optional native Blender trace sampler and installed external CSG CLI, plus an agent-native upstream bridge for local ComfyUI & cloud APIs) following one autonomous closed-loop contract:

```text
Local ComfyUI / Cloud API (comfyui-cloud-bridge)  ──▶  Master Orchestrator  ──▶  Deterministic Pipelines  ──▶  Automated QA Gate  ──▶  Engine Export
                                                                         ▲                             │
                                                                         └──── auto-route & repair ────┘
```

## Skill Selection & Lifecycle

Start with the [skill management policy](docs/skill-management.md). Prefer native engine and validated specialist capabilities for semantic inference; use this suite for repeatable transforms, exports, and objective QA. Approximate CPU fallbacks remain available but should not overwrite valid source assets. Use the orchestrator’s optional `--native-first` mode to defer single-image PBR estimates and skip approximate voice mouth cues, while keeping dialogue mastering. The balance simulator supports a metrics-only mode, recommended for new projects; legacy design heuristics are optional.

## Evidence & Real-Asset Validation

The 34 built-in script self-tests verify implementation contracts, not production quality on unseen inputs. See the [skill evidence register](docs/validation/skill-evidence.md) for source gaps, applicability and acceptance coverage, and [reproducible real-asset cases](docs/validation/real-asset-cases.md) for measured results, licensed fixture hashes, engine checks and unresolved defects. [Lossless motion registration evidence](docs/validation/landmark-registration-2026-12-28.md). [Authored-layer rig and joint validation](docs/validation/authored-layer-rig-2026-12-28.md). [Scene placement, procedural VFX, external CSG and white-model motion guide evidence](docs/validation/douyin-distillation-2026-12-27.md).

[Baked secondary-motion QA and native Blender rig regression](docs/validation/secondary-motion-2026-12-29.md).

## Visual Showcase

### 1. Seamless Terrain Quilting & 16-Tile Dual-Grid Auto-Tiling (`seamless-terrain-tileset`)
Efros-Freeman DP minimum-error seam carving around stones/foliage (zero blurry edge feathering) + 16-tile Dual-Grid corner brush sheet ready for Godot 4 / Unity Tilemaps:

![Seamless Terrain & Dual-Grid Showcase](docs/showcase/01_seamless_terrain_dual_grid.png)

### 2. Pixel-Perfect 1×1 Reconstruction, 2D Dynamic Normal Maps & Cutout Rigging (`ai-pixel-art-fixer` + `sprite-normal-map-gen` + `game-2d-rig-part-cutter`)
FFT fractional-step phase locking + border-BFS background removal → alpha-padded EDT tangent-space normal maps → anatomical 6-part Spine/Godot `Skeleton2D` cutout with circular joint-cap overlap:

![Pixel Art, Normal Map & 2D Rig Showcase](docs/showcase/02_pixel_art_normal_rig.png)

### 3. Jitter-Free Sprite Sheet Stabilization (`ai-spritesheet-stabilizer`)
Border-BFS green-screen chroma key (preserving interior green armor/cloaks) + integer-pixel bottom-center foot-baseline locking:

![Stabilized Sprite Sheet GIF](docs/showcase/03_spritesheet_stabilized.gif)

### 4. 2.5D Isometric Tiles, Hydraulic-Eroded 3D Terrain, HDRI Skyboxes & WFC/BSP NavMesh Levels
2:1 dimetric cliff tiles (`game-isometric-tile-pipeline`), 16-bit eroded terrain + normalized RGBA splatmaps (`game-3d-terrain-heightmap-splat`), Greg Ward Radiance `.hdr` cubemaps (`game-hdri-skybox-pipeline`), and deterministic BSP/WFC levels with greedy merged AABBs & A* playability guarantee (`game-wfc-level-navmesh`):

![World, Terrain, HDRI & Level Showcase](docs/showcase/04_world_terrain_hdri_level.png)

## Skill Catalog (33 Skills)

### Upstream Generation Bridge, Master Orchestration & Autonomous QA Gate
| Skill | What It Solves | Engine Outputs |
| :--- | :--- | :--- |
| [`comfyui-cloud-bridge`](skills/comfyui-cloud-bridge/SKILL.md) | Agent-native upstream image/animation bridge replacing built-in cloud image gen with local ComfyUI or optional cloud REST APIs (runtime discovery, workflow inspection, dynamic node patching, optional `catalog.json`) | Raw images/masks/frames + `gen_manifest.json` feeding downstream skills |
| [`game-asset-pipeline-orchestrator`](skills/game-asset-pipeline-orchestrator/SKILL.md) | Auto-classifies single files or mixed directories across 11 asset profiles, chains sibling skill pipelines, and runs automated QA gating | Unified `pipeline_report.json` + `pipeline_summary.md` + all engine artifacts |
| [`game-balance-simulator`](skills/game-balance-simulator/SKILL.md) | Queueing Theory steady-state (`rho = lambda / mu`), optional configurable upgrade/pacing heuristics & 600-run Monte Carlo build simulator; metrics-only mode (`P90/P10`, strategy differentiation) | `balance_report.json`, `balance_summary.md`, optional `balance_dashboard.png` |
| [`game-asset-qa-gate`](skills/game-asset-qa-gate/SKILL.md) | Cross-domain quantitative validation across 2D, pixel art, seamless tiles, normals, 3D GLB/OBJ meshes & WAV audio against Godot/Unity/Unreal/glTF specs | Structured `PASS/WARN/FAIL` JSON with exact `recommended_skill` & `repair_command` |
| [`character-variant-consistency`](skills/character-variant-consistency/SKILL.md) | Same-canvas character-differential A/B blink test, explicit edit mask, exact visible-pixel lock, CIEDE2000 diagnostics, localized patch composition | Verified PNG variants, JSON, protected-leak overlay and lossless blink APNG |

### 2D Sprites, Rigging, Scenes & Atlases
| Skill | What It Solves | Engine Outputs |
| :--- | :--- | :--- |
| [`seamless-terrain-tileset`](skills/seamless-terrain-tileset/SKILL.md) | Image Quilting DP seam carving, cross-seam inpainting masks & 16-tile Dual-Grid auto-tiling | Seamless PNG, 16-tile Dual-Grid sheet |
| [`ai-pixel-art-fixer`](skills/ai-pixel-art-fixer/SKILL.md) | Full-res border-BFS bg removal, FFT phase locking, perceptual OKLab foreground K-Means++ palette lock, contrast-protected highlight-preserving denoise (`keep_contrast`), optional 1px dark outline & safe margin | Native 1×1 PNG, OKLab-locked badge/sprite palette, optional dark outline |
| [`ai-spritesheet-stabilizer`](skills/ai-spritesheet-stabilizer/SKILL.md) | Sheet slicing, border-BFS chroma-key (preserves green armor/cloaks), integer-pixel foot baseline locking; explicit lossless landmark registration with authored motion offsets | Stabilized PNG atlas, preview GIF, Godot 4 `SpriteFrames` `.tres`, Unity/Phaser JSON |
| [`game-2d-rig-part-cutter`](skills/game-2d-rig-part-cutter/SKILL.md) | Lossless authored-layer rig export, explicit posed socket QA, optional silhouette cutting + circular joint-cap overlap padding | Trimmed part PNGs, Spine `skeleton.json`, Godot 4 `Skeleton2D`/`Bone2D` `.tscn` |
| [`game-2d-scene-qa`](skills/game-2d-scene-qa/SKILL.md) | Independent contact anchors and visual support, actual layer transform and subpixel parallax checks, registered layer-local pixel rigidity | Scene-level evidence JSON (not a GPU render) |
| [`game-motion-reference-pipeline`](skills/game-motion-reference-pipeline/SKILL.md) | Explicit skeletal pose and contact checks, fixed orthographic neutral proxy guide, exact loop boundary | Raster guide sequence, contact sheet, motion JSON |
| [`game-secondary-motion-qa`](skills/game-secondary-motion-qa/SKILL.md) | Baked hair/cloth/accessory motion: compare protected main poses, anchor-local root lock, jumps and declared evaluated-mesh overlaps | Numeric QA JSON and optional Blender pose/mesh trace |
| [`game-2d-parallax-pipeline`](skills/game-2d-parallax-pipeline/SKILL.md) | 1D horizontal Efros-Freeman DP seam carving (preserves horizon & alpha) + Beer-Lambert atmospheric depth grading | Seamless parallax strips, Godot 4 `Parallax2D` `.tscn`, Unity JSON |
| [`game-texture-atlas-packer`](skills/game-texture-atlas-packer/SKILL.md) | MaxRects BSSF bin packing, transparent trim with pivot preservation, 1–2px edge extrusion, POT sizing | POT `atlas.png`, TexturePacker JSON Hash, Godot 4 `AtlasTexture` `.tres`, Unity JSON |
| [`sprite-normal-map-gen`](skills/sprite-normal-map-gen/SKILL.md) | Alpha-padded exact EDT quarter-circle bevel + luminance micro-detail tangent-space normal/height/specular maps with per-frame sheet isolation | 2D Normal, Height & Specular PNGs for Godot `CanvasTexture` / Unity URP 2D |

### 2.5D Isometric, Impostors & Procedural Levels
| Skill | What It Solves | Engine Outputs |
| :--- | :--- | :--- |
| [`game-isometric-tile-pipeline`](skills/game-isometric-tile-pipeline/SKILL.md) | 2:1 dimetric diamond ground projection, 3D cliff extrusion, and lossless `N×M` vertical building strip slicing for Y-sort depth ordering | Godot 4 `TileSet` `.tres` (`tile_shape = 1`), Tiled `.tsx`, Unity Isometric JSON |
| [`game-3d-to-2d-impostor-baker`](skills/game-3d-to-2d-impostor-baker/SKILL.md) | Pure-Python orthographic Z-buffer multi-angle turntable renderer (8/16 directions) for 2.5D sprites & distant LOD impostors | Synchronized Albedo + Normal + Depth sheets, turntable GIF, Godot `SpriteFrames` `.tres` |
| [`game-wfc-level-navmesh`](skills/game-wfc-level-navmesh/SKILL.md) | Deterministic Wave Function Collapse + BSP Dungeon generator with guaranteed A* solvability and greedy AABB wall collider merging (`-67%` to `-95%` colliders) | Tiled `.tmx`, Godot 4 `TileMapLayer` + `NavigationRegion2D` `.tscn`, NavMesh JSON |

### 3D Meshes, Auto-Rigging, GPU Optimization, Colliders, Terrain, HDRI & PBR
| Skill | What It Solves | Engine Outputs |
| :--- | :--- | :--- |
| [`game-hard-surface-csg`](skills/game-hard-surface-csg/SKILL.md) | Optional installed Sculta CLI (separate GPL tool), strict boolean observations and independent per-part topology/material gate | Multipart GLB, neutral studio preview, JSON |
| [`ai-3d-mesh-pipeline`](skills/ai-3d-mesh-pipeline/SKILL.md) | UV-seam-safe spatial debris pruning, non-manifold/normal repair, `+Y` up / `-Z` forward, metric scaling, bottom-center pivot grounding, QEM LOD0–LOD2 | Cleaned `.glb`/`.obj`, LOD0/LOD1/LOD2 chains, Unity `LODGroup` bundle |
| [`game-3d-humanoid-autorig`](skills/game-3d-humanoid-autorig/SKILL.md) | Pure-Python 19-bone Mixamo/Godot/Unity humanoid auto-rigging, CPU fallback: Laplacian-diffused skinning weights (`sum==1.0`), exact `inverseBindMatrices`, procedural `Idle`/`Walk` clips | Spec-compliant skinned binary glTF 2.0 `.glb` + `rig_manifest.json` |
| [`game-3d-gltf-optimizer`](skills/game-3d-gltf-optimizer/SKILL.md) | Attribute-preserving vertex deduplication, Tom Forsyth post-transform vertex cache optimization (ACMR `-48%` to `-76%`), monotonic vertex fetch, 4×4 POT multi-material atlas merging | Single-draw-call `optimized.glb`, KTX2-ready POT `atlas_albedo.png`, `opt_manifest.json` |
| [`game-3d-collider-pipeline`](skills/game-3d-collider-pipeline/SKILL.md) | Cheapest-primitive fitting (OBB/AABB/Sphere/Capsule) + CoACD-inspired concavity-driven convex decomposition (`≤255` tris PhysX compliant) | Godot `-convcolonly` GLB, Unreal `UCX_` GLB, Unity compound `colliders.json` |
| [`game-3d-terrain-heightmap-splat`](skills/game-3d-terrain-heightmap-splat/SKILL.md) | Vectorized particle hydraulic & thermal erosion, 16-bit de-terracing, tangent Normal/AO baking, strictly normalized RGBA biome splatmaps (`R+G+B+A == 255`) | 16-bit PNG & `.r16` heightmaps, Normal/AO/Splatmap for Unity/Unreal/Godot Terrain3D |
| [`game-hdri-skybox-pipeline`](skills/game-hdri-skybox-pipeline/SKILL.md) | ±180° wrap seam repair, pole de-pinching, inverse sRGB + hotspot HDR expansion, 6-face cubemap projection, cosine-convolved diffuse irradiance IBL | Radiance `.hdr` (RGBE), 6 cubemap faces + cross, diffuse irradiance `.hdr`, Godot `.tres` |
| [`pbr-material-extractor`](skills/pbr-material-extractor/SKILL.md) | Log-luminance frequency-separation de-lighting (Albedo) + seamless wrap-safe Normal (OpenGL/DirectX), Height, Roughness, Metallic, Cavity AO | Albedo/Normal/Height/Roughness/Metallic/AO, glTF/Godot/Unreal `orm.png`, Unity `MaskMap`, Godot `.tres` |

### UI, Bilingual SDF Fonts, VFX & Color Grading
| Skill | What It Solves | Engine Outputs |
| :--- | :--- | :--- |
| [`game-ui-icon-pipeline`](skills/game-ui-icon-pipeline/SKILL.md) | Auto 9-slice margin detection + redundant center trimming; icon sheet slicing, border-BFS bg removal, optical visual-weight centering, EDT outline/shadow | Compact 9-slice PNG, Godot 4 `StyleBoxTexture` `.tres`, Unity `spriteBorder` JSON, normalized icon pack |
| [`game-sdf-font-atlas`](skills/game-sdf-font-atlas/SKILL.md) | Oversampled dual-EDT Signed Distance Field font atlas with `.ttc` font-index & bilingual `ascii+cjk-game` support + MaxRects POT packing | `font_sdf.png`, AngelCode BMFont `.fnt`, JSON metrics (Godot / Unity TMP / Phaser) |
| [`game-vfx-flipbook-pipeline`](skills/game-vfx-flipbook-pipeline/SKILL.md) | Black-background Unmult alpha extraction + RGB edge dilation (zero dark halos), SubUV centroid alignment & cosine loop crossfade, periodic 4-channel RGBA noise pack; original fixed-tick burst/ring with separate color/light buffers | Straight-alpha VFX PNG, looping SubUV sheet + Godot/Unity/Unreal JSON, RGBA shader noise pack, seeded dual atlases |
| [`game-color-lut-pipeline`](skills/game-color-lut-pipeline/SKILL.md) | Reinhard CIE Lab concept-art color transfer + 3-way lift/gamma/gain + ACES Narkowicz filmic curve baked into 3D LUTs for cross-asset art unification | Godot/Unreal `256×16` strip PNG, Unity `1024×32` strip & Adobe `.cube` 3D LUT |

### Audio, Adaptive Music & NPC Voice
| Skill | What It Solves | Engine Outputs |
| :--- | :--- | :--- |
| [`game-audio-sfx-pipeline`](skills/game-audio-sfx-pipeline/SKILL.md) | Leading/trailing silence trim, short-SFX RMS/peak matching, 3D mono downmix, equal-power crossfade ambient loops, BPM bar-grid cuts, micro-pitch SFX variations | Clean mono/stereo WAVs, seamless loops, randomized SFX variation sets |
| [`game-voice-dialogue-pipeline`](skills/game-voice-dialogue-pipeline/SKILL.md) | 80Hz rumble removal, adaptive soft noise gate, breath-padded trim, ITU-R BS.1770 loudness normalization, true-peak limiting, optional approximate 30fps Preston Blair viseme estimation | Broadcast-consistent mono dialogue WAVs + Rhubarb-compatible lip-sync JSON |
| [`game-adaptive-music-stems`](skills/game-adaptive-music-stems/SKILL.md) | Exact sample-accurate bar-grid loop slicing with equal-power wrap crossfade (`0` click), zero-phase LR4 vertical intensity stems, `-14 LUFS` / `-1.0 dBTP` mastering | Godot 4.3+ `AudioStreamInteractive` & `AudioStreamSynchronized` `.tres`, FMOD/Unity cue manifest |

## Quick Start

```bash
pip install -r requirements.txt

# Verify all 33 skills in one command
python3 scripts/run_all_self_tests.py

# Run the master orchestrator on any raw asset or mixed directory
python3 skills/game-asset-pipeline-orchestrator/scripts/asset_orchestrator.py run ./raw_assets --output-dir ./ready_assets
```

## License

MIT License © 2026 [DTXingFeng](https://github.com/DTXingFeng)
