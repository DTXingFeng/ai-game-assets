# AI Game Assets — Autonomous Game Asset Production Skills

> **Goal:** Enable AI agents to **fully autonomously produce engine-ready game assets of all types** (2D, 3D, Physics Colliders, PBR Materials, Rigging, UI, SDF Fonts, VFX, Color Grading LUTs, Audio, Voice, Parallax, Texture Atlases) for **Godot 4, Unity, Unreal Engine, Spine, and Phaser/PixiJS**.

Raw AI-generated assets (images, 3D meshes, SFX, TTS) almost always break in real game engines: mixels, broken 1px outlines, jittery sprite sheets, visible tile seams, baked lighting in albedo maps, floating 3D mesh debris, concave collider lag, dead-air audio latency, and inconsistent cross-asset color grading.

This repository packages **17 deterministic, self-tested engineering skills** following one autonomous closed-loop contract:

```text
AI Raw Master  ──▶  Deterministic Local Pipeline  ──▶  Automated QA Gate (PASS/FAIL)  ──▶  Engine-Ready Export
                            ▲                                       │
                            └──────── auto-route & repair ──────────┘
```

## Skill Catalog (17 Skills)

### 2D Sprites, Rigging, Scenes & Atlases
| Skill | What It Solves | Engine Outputs |
| :--- | :--- | :--- |
| [`seamless-terrain-tileset`](skills/seamless-terrain-tileset/SKILL.md) | Image Quilting DP seam carving, cross-seam inpainting masks & 16-tile Dual-Grid auto-tiling | Seamless PNG, 16-tile Dual-Grid sheet |
| [`ai-pixel-art-fixer`](skills/ai-pixel-art-fixer/SKILL.md) | Full-res border-BFS bg removal, FFT fractional-step phase locking, 2-stage reconstruction, foreground K-Means++ palette | Native 1×1 PNG, strict N-color / hex palette |
| [`ai-spritesheet-stabilizer`](skills/ai-spritesheet-stabilizer/SKILL.md) | Sheet slicing, border-BFS chroma-key (preserves green armor/cloaks), integer-pixel foot baseline locking | Stabilized PNG atlas, preview GIF, Godot 4 `SpriteFrames` `.tres`, Unity/Phaser JSON |
| [`game-2d-rig-part-cutter`](skills/game-2d-rig-part-cutter/SKILL.md) | Automatic anatomical silhouette cutting + circular joint-cap overlap padding (zero seam gaps at ±45° rotation) | Trimmed part PNGs, Spine `skeleton.json`, Godot 4 `Skeleton2D`/`Bone2D` `.tscn` |
| [`game-2d-parallax-pipeline`](skills/game-2d-parallax-pipeline/SKILL.md) | 1D horizontal Efros-Freeman DP seam carving (preserves horizon & alpha) + Beer-Lambert atmospheric depth grading | Seamless parallax strips, Godot 4 `Parallax2D` `.tscn`, Unity JSON |
| [`game-texture-atlas-packer`](skills/game-texture-atlas-packer/SKILL.md) | MaxRects BSSF bin packing, transparent trim with pivot preservation, 1–2px edge extrusion, POT sizing | POT `atlas.png`, TexturePacker JSON Hash, Godot 4 `AtlasTexture` `.tres`, Unity JSON |

### 3D Meshes, Physics Colliders & Materials
| Skill | What It Solves | Engine Outputs |
| :--- | :--- | :--- |
| [`ai-3d-mesh-pipeline`](skills/ai-3d-mesh-pipeline/SKILL.md) | Floating debris pruning, non-manifold/normal repair, `+Y` up / `-Z` forward, metric scaling, bottom-center pivot grounding, QEM LOD0–LOD2 | Cleaned `.glb`/`.obj`, LOD0/LOD1/LOD2 chains, Unity `LODGroup` bundle |
| [`game-3d-collider-pipeline`](skills/game-3d-collider-pipeline/SKILL.md) | Cheapest-primitive fitting (OBB/AABB/Sphere/Capsule) + CoACD-inspired concavity-driven convex decomposition (≤255 tris PhysX compliant) | Godot `-convcolonly` GLB, Unreal `UCX_` GLB, Unity compound `colliders.json` |
| [`pbr-material-extractor`](skills/pbr-material-extractor/SKILL.md) | Log-luminance frequency-separation de-lighting (Albedo) + seamless wrap-safe Normal (OpenGL/DirectX), Height, Roughness, Metallic, Cavity AO | Albedo/Normal/Height/Roughness/Metallic/AO, glTF/Godot/Unreal `orm.png`, Unity `MaskMap`, Godot `.tres` |
| [`sprite-normal-map-gen`](skills/sprite-normal-map-gen/SKILL.md) | Alpha-padded exact EDT quarter-circle bevel + luminance micro-detail tangent-space normal/height/specular maps with per-frame sheet isolation | 2D Normal, Height & Specular PNGs for Godot `CanvasTexture` / Unity URP 2D |

### UI, Fonts, VFX & Color Grading
| Skill | What It Solves | Engine Outputs |
| :--- | :--- | :--- |
| [`game-ui-icon-pipeline`](skills/game-ui-icon-pipeline/SKILL.md) | Auto 9-slice margin detection + redundant center trimming; icon sheet slicing, border-BFS bg removal, optical visual-weight centering, EDT outline/shadow | Compact 9-slice PNG, Godot 4 `StyleBoxTexture` `.tres`, Unity `spriteBorder` JSON, normalized icon pack |
| [`game-sdf-font-atlas`](skills/game-sdf-font-atlas/SKILL.md) | Oversampled dual-EDT Signed Distance Field font atlas + MaxRects POT packing + analytic 3× outline/shadow preview | `font_sdf.png`, AngelCode BMFont `.fnt`, JSON metrics (Godot / Unity TMP / Phaser) |
| [`game-vfx-flipbook-pipeline`](skills/game-vfx-flipbook-pipeline/SKILL.md) | Black-background Unmult alpha extraction + RGB edge dilation (zero dark halos), SubUV centroid alignment & cosine loop crossfade, periodic 4-channel RGBA noise pack | Straight-alpha VFX PNG, looping SubUV sheet + Godot/Unity/Unreal JSON, RGBA shader noise pack |
| [`game-color-lut-pipeline`](skills/game-color-lut-pipeline/SKILL.md) | Reinhard CIE Lab concept-art color transfer + 3-way lift/gamma/gain + ACES Narkowicz filmic curve baked into 3D LUTs for cross-asset art unification | Godot/Unreal `256×16` strip PNG, Unity `1024×32` strip & Adobe `.cube` 3D LUT |

### Audio, Music & NPC Voice
| Skill | What It Solves | Engine Outputs |
| :--- | :--- | :--- |
| [`game-audio-sfx-pipeline`](skills/game-audio-sfx-pipeline/SKILL.md) | Leading/trailing silence trim, short-SFX RMS/peak matching, 3D mono downmix, equal-power crossfade ambient loops, BPM bar-grid cuts, micro-pitch SFX variations | Clean mono/stereo WAVs, seamless loops, randomized SFX variation sets |
| [`game-voice-dialogue-pipeline`](skills/game-voice-dialogue-pipeline/SKILL.md) | 80Hz rumble removal, adaptive soft noise gate, breath-padded trim, ITU-R BS.1770 `-16 LUFS` normalization, `-1.0 dBTP` limiting, 30fps Preston Blair viseme estimation | Broadcast-consistent mono dialogue WAVs + Rhubarb-compatible lip-sync JSON |

### Autonomous QA Gate (Self-Healing Closed Loop)
| Skill | What It Solves | Engine Outputs |
| :--- | :--- | :--- |
| [`game-asset-qa-gate`](skills/game-asset-qa-gate/SKILL.md) | Cross-domain quantitative validation across 2D, pixel art, seamless tiles, normals, 3D GLB/OBJ meshes & WAV audio against Godot/Unity/Unreal/glTF specs | Structured `PASS/WARN/FAIL` JSON with exact `recommended_skill` & `repair_command` |

## Quick Start

```bash
pip install -r requirements.txt

# Verify all 17 skills in one command
python3 scripts/run_all_self_tests.py
```

## License

MIT License © 2026 [DTXingFeng](https://github.com/DTXingFeng)
