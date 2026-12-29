# Skill lifecycle and selection policy

The purpose of this repository is to make agents **better at delivering engine-ready assets**, not to maximize the number of skills. If a capable agent, native engine import, or maintained specialist tool already solves the problem reliably, do not add a tutorial-only skill or recreate the tool simply to increase the catalog count.

## Selection model

1. Inspect the input and the destination engine. Preserve valid source material, existing rigs, alpha, animations, and author-provided metadata.
2. Prefer available native capabilities or specialist models/tools for semantic decisions: identifying parts, materials, phonemes, desired style, or animation intent. Use their outputs as explicit structured inputs.
3. Use deterministic processing for transforms, standardized conversions, batch execution, and quantitative checks. Ask for or infer missing constraints without pretending ambiguous input is complete.
4. Use an approximate CPU fallback only when its assumptions hold and higher-quality input is unavailable. Identify the approximation in the result. Validate in the target engine; a successful CLI call is not a visual-quality certification.
5. Keep legacy interfaces working, but don't take historical defaults as mandatory design rules.

## Current registry (33 skills)

**Core**: reusable, deterministic operations/verification. **Conditional**: retain for a particular asset type or interoperability; prefer native capabilities if equivalent. **Hybrid**: preserve deterministic outputs and isolate approximate semantic inference as a fallback. No scripts or existing interfaces are being deleted.

| Skill | Class | Decision |
|---|---|---|
| ai-3d-mesh-pipeline | Core | Preserve topology, material, seam and pivot checks; avoid destructive assumptions. |
| ai-pixel-art-fixer | Core | Recover a known/recoverable pixel lattice and verify it; not general art conversion. |
| ai-spritesheet-stabilizer | Core | Batch alignment, independently annotated lossless registration, intentional-motion preservation and engine export. |
| character-variant-consistency | Core | Same-canvas variant comparison, explicit edit support, strict shared-pixel preservation and local color diagnostics. |
| comfyui-cloud-bridge | Conditional | Retain graph/API execution; don't replace a working native tool or prescribe model names. |
| game-2d-parallax-pipeline | Conditional | Retain alpha-aware horizontal seam processing; use engine-native scrolling setup when sufficient. |
| game-2d-scene-qa | Core | Verify independently declared contact surfaces, measured layer transforms and layer-local lighting; do not replace engine screenshots. |
| game-2d-rig-part-cutter | Hybrid | Preserve independent authored PNGs, explicit joint/pivot validation; retain masks and joint-cap; silhouette fallback only. |
| game-3d-collider-pipeline | Core | Geometry fitting and collision checks; use native/specialist decomposition when better. |
| game-3d-gltf-optimizer | Core | Preserve attributes and materials; evaluate real size and fidelity. |
| game-3d-humanoid-autorig | Hybrid | Prefer verified existing/specialist rig, retain CPU fallback and skinning checks. |
| game-3d-terrain-heightmap-splat | Conditional | Heightfield conversion/erosion and map packing for actual terrain; don't interpret photos as elevation. |
| game-3d-to-2d-impostor-baker | Conditional | Synchronized multi-angle captures; use a full renderer for complex materials/animation. |
| game-adaptive-music-stems | Hybrid | Beat/sample-grid and cue exports; frequency-band approximation is not instrument separation. |
| game-asset-pipeline-orchestrator | Core | Batch routing and QA composition; prefer explicit asset identity to filename guesses. |
| game-asset-qa-gate | Core | Objective checks, asset-specific thresholds; don't substitute visual review. |
| game-audio-sfx-pipeline | Core | Repeatable audio processing/loop-boundary checks; preserve intentional silence and dynamics. |
| game-balance-simulator | Conditional | Simulation measurements first; optional configurable legacy heuristics, never universal design gates. |
| game-color-lut-pipeline | Conditional | Exact LUT conversion, application and previews; style direction belongs to artist/agent. |
| game-hard-surface-csg | Conditional | External, separately licensed Sculta CLI for hard-surface generation; strict observation plus independent GLB export audit. |
| game-hdri-skybox-pipeline | Hybrid | Keep wrap repair/projection/irradiance. LDR-to-HDR is a synthetic estimate, not recovered radiance. |
| game-isometric-tile-pipeline | Conditional | Explicit projection/slicing and export; not general viewpoint inference. |
| game-motion-reference-pipeline | Conditional | Author or extract motion from native tools; validate explicit contact/length/camera and generate neutral fixed-view reference. |
| game-secondary-motion-qa | Core | Validate explicit baked motion against identical rigid action; use native solver and evaluated mesh sampling, no automated physics/rig inference. |
| game-sdf-font-atlas | Conditional | Use engine-native font/MSDF first; offline fixed charset or interchange on demand. |
| game-texture-atlas-packer | Core | Packing, extrusion, pivots and lossless reconstruction tests. |
| game-ui-icon-pipeline | Conditional | Batch normalization and validated 9-slice margins; use native import for straightforward assets. |
| game-vfx-flipbook-pipeline | Conditional | Deterministic alpha/loop/atlas processing and optional seeded color/light primitive generation with explicit blend model. |
| game-voice-dialogue-pipeline | Hybrid | Mastering is deterministic; prefer speech-aware timing, DSP approximation for drafts. |
| game-wfc-level-navmesh | Conditional | Seeded generation and connectivity checks; agent decides rules and actual engine validates traversal. |
| pbr-material-extractor | Hybrid | Prefer authored/model PBR maps; keep packing and optional CPU estimates with relighting checks. |
| seamless-terrain-tileset | Core | Seam preparation, quilting and transitions; verify actual wrap and engine tiles. |
| sprite-normal-map-gen | Hybrid | Stylized estimated normals, not inferred true geometry; prefer supplied good normal maps. |

## Admission and retirement

For each proposed distillation, compare against a baseline agent using its normal tools (same input, engine, and quality budget). Keep a candidate only when it improves reliability, quality, processing cost, or cross-engine interoperability with a reproducible test. Prefer extending an existing module over adding a near-duplicate skill. Record original source, limitations, fixture/license/hash, versions, measured results, and what remains untested in the [evidence register](validation/skill-evidence.md).

Revisit when a supported model/engine/tool can reliably perform the task. Remove redundant instructional prose, narrow selection cues, and replace obsolete inference before removing executable functionality. Deprecate only after callers, output contracts and regression tests have been checked; preserve a compatibility path. Do not delete something merely because an AI can write code for it on demand.

Related technical references: [Godot native MSDF](https://docs.godotengine.org/en/stable/tutorials/ui/gui_using_fonts.html), [Rhubarb speech-aware mouth cues](https://github.com/DanielSWolf/rhubarb-lip-sync), [Hunyuan3D-Paint PBR model](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1/tree/main/hy3dpaint). These are options to evaluate, not universal quality guarantees or mandatory new dependencies.

## Regression (2026-12-26)

- All 28 built-in self-tests passed after the selection-policy changes.
- Seeded CLI balance runs (60 requested, seed 7) produced identical Monte Carlo metrics in the new default metrics mode and legacy mode; metrics returned `NOT_EVALUATED` and null score rather than a design verdict. Legacy score was 76.7. The self-test additionally checks configurable gain and reversal thresholds.
- Orchestrator `--native-first` deferred a synthetic PBR input with WARN, no primary output or artifacts. A synthetic audio-signal voice run kept mastering and QA and omitted mouth-cue estimation. This tests routing, not real speech alignment or specialist model quality.
- No external inference, model downloads, dependency changes, or deletion of existing tools.

## Distillation follow-up (2026-12-27)

See [the four new production contracts](validation/douyin-distillation-2026-12-27.md); separate external Sculta dependency is optional, no vendored implementation or new mandatory Python dependencies. The VFX extension adds a separate self-test, so script count exceeds skill count.
