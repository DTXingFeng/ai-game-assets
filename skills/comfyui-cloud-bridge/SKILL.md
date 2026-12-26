---
name: comfyui-cloud-bridge
description: Agent-native upstream image and animation generation bridge replacing built-in cloud image generators (such as Nano Banana / Imagen) with local ComfyUI servers and optional cloud REST APIs for the ai-game-assets suite. Provides thin, zero-hardcoding runtime primitives for discovering installed ComfyUI models, nodes, local workflow JSONs, and configured cloud API env vars; inspecting and dynamically patching arbitrary ComfyUI API graphs; uploading reference images and inpainting masks; and executing sync or async cloud REST endpoints, paired with an image-asset workflow playbook. Use when replacing built-in AI image generation/editing/inpainting steps with local ComfyUI or a chosen cloud platform for character portraits, expression swaps, layout-guided UI, backgrounds, cross-seam terrain inpainting, VFX, pixel sprites, or I2V animation frames (ComfyUI桥接, 替换Banana生图, 本地ComfyUI调用, 云端生图平台适配, AI自主工作流编排, 动态改写工作流JSON, 十字接缝重绘, 换表情工作流).
---

# comfyui-cloud-bridge

For localized character variants, preserve a common master and separately declare generation context and actual edit support. Pass candidates to [character-variant-consistency](../character-variant-consistency/SKILL.md) for strict protected-pixel A/B verification and local patch composition; do not accept a newly generated full image merely because it looks similar.


Thin, zero-hardcoding upstream generation bridge that replaces built-in image generation/editing steps (e.g., Nano Banana) with **local ComfyUI** or **optional cloud generation APIs**. The script layer handles only discovery, graph inspection, media/mask upload, execution, and file download, while the playbook below guides the agent on **which workflow pattern to choose for each image/animation asset type** without locking into fixed model filenames or node IDs.

## When to Use

- Replacing any built-in AI image generation, image editing, or inpainting step with local ComfyUI (default) or an optional cloud API before downstream game asset processing.
- Discovering what checkpoints, diffusion models, LoRAs, matting nodes, inpaint/edit nodes, or user-tuned workflow JSONs are installed locally.
- Inspecting and dynamically patching an existing user ComfyUI API workflow (such as character expression swaps, layout-guided UI panels, cross-seam inpainting, or I2V loops) without hardcoding node IDs.
- Retrying upstream generation with adjusted prompts, seeds, or matting nodes when `game-asset-qa-gate` reports edge halos, enclosed background holes, or layout defects.

## Core Primitives (`scripts/gen_bridge.py`)

```bash
SCRIPT="skills/comfyui-cloud-bridge/scripts/gen_bridge.py"

# 1. Discover local ComfyUI models/nodes, existing workflow JSONs, optional catalog.json, and cloud env vars
python3 "$SCRIPT" discover --comfy-url http://127.0.0.1:8188 --workflows-dir ./workflows

# 2. Inspect any ComfyUI workflow JSON to see node IDs, class types, editable inputs, and links
python3 "$SCRIPT" inspect ./workflows/my_workflow_api.json

# 3. Upload a reference image or inpainting mask to ComfyUI before running img2img / edit / inpaint / i2v
python3 "$SCRIPT" upload ./refs/character.png --comfy-url http://127.0.0.1:8188

# 4. Dynamically patch and execute any ComfyUI API workflow, then download outputs + gen_manifest.json
python3 "$SCRIPT" run-comfy ./workflows/my_workflow_api.json \
  --output-dir ./raw_outputs \
  --set "2.inputs.text=happy expression, sunset light" \
  --set "3.inputs.steps=24" \
  --randomize-seeds

# 5. Execute any sync or async cloud generation REST API (secrets stay in env vars, never logged)
python3 "$SCRIPT" run-cloud \
  --url https://api.example.com/v1/generate \
  --auth-env MY_PROVIDER_API_KEY \
  --body-file ./request.json \
  --poll-url-template "https://api.example.com/v1/jobs/{id}" \
  --result-url-path "output.urls" \
  --output-dir ./raw_outputs

# 6. Verify all primitives offline via in-process mock HTTP server
python3 "$SCRIPT" self-test
```

## Image & Animation Asset-to-Workflow Guidance Matrix

Use this matrix wherever an asset pipeline needs image generation, editing, inpainting, or animation frame synthesis. Always check `--workflows-dir` (and `catalog.json`) first to reuse user-tuned workflows, then map to the best discovered local model or cloud endpoint.

| Asset Step (Replacing Built-In Image Gen) | Recommended Upstream Workflow Pattern | Generation Requirements | Downstream Skill Chain |
| :--- | :--- | :--- | :--- |
| **Character Portraits & Expression Swaps (立绘/换表情)** | Character T2I or user's **expression-swap / inpaint / edit workflow** -> append **Semantic Matting (BiRefNet / RMBG)** or **Native Alpha (LayerDiffuse)** in-graph | Lock framing, lighting, and pose across expressions; solve alpha matting in-graph to avoid white halos and enclosed holes | `game-2d-rig-part-cutter` (optional) -> `game-asset-qa-gate` |
| **Game UI Panels, Buttons, Icons & Title Logos (UI/图标/标题字)** | **Layout-guided & text-capable DiT workflow** (bounding-box layout + bilingual text rendering) or multi-ref Image Edit / Color-Depth Control -> Semantic Matting | Orthographic front view, flat uniform backdrop, consistent light direction and grid spacing | `game-ui-icon-pipeline` -> `game-texture-atlas-packer` -> `game-asset-qa-gate` |
| **Backgrounds, Concept Art & Parallax Layers (场景/视差层)** | Style-matched T2I workflow at target aspect ratio; generate sky, midground, and foreground separately with matting on midground/foreground | Consistent horizon height and atmospheric palette across layers | `game-2d-parallax-pipeline` + `game-color-lut-pipeline` -> `game-asset-qa-gate` |
| **Pixel Art & 2D Sprite Sheets (像素图/序列帧)** | Pixel-style T2I or **I2V / First-and-Last-Frame loop workflow** locked to character keyframe -> extract frames -> batch Semantic Matting | Fixed static camera, clean solid backdrop, matching start/end pose for loops | `ai-spritesheet-stabilizer` / `ai-pixel-art-fixer` -> `sprite-normal-map-gen` -> `game-asset-qa-gate` |
| **Seamless Terrain & Cross-Seam Inpainting (地表/十字重绘)** | Top-down flat-lit T2I for base tile; for structured bricks/stones, upload `*_shifted.png` + `*_mask.png` from `seamless-terrain-tileset cross-prepare` to a **ComfyUI Inpainting workflow** | Even diffuse lighting, zero cast shadows; inpaint only the masked center cross seam | `seamless-terrain-tileset` / `pbr-material-extractor` -> `game-asset-qa-gate` |
| **VFX Flipbooks (火焰/刀光/魔法特效)** | Pure black-background (`#000000`) T2I grid or fixed-camera I2V clip | Centered effect with margin around edges so glow never clips borders | `game-vfx-flipbook-pipeline` (Unmult alpha + loop crossfade) -> `game-asset-qa-gate` |
| **HDRI Sky Panoramas & Terrain Heightmaps (全景天空/高度图)** | 2:1 equirectangular panorama T2I (for skyboxes) or orthographic grayscale elevation T2I (for heightmaps) | Clean horizon wrap for 2:1 skies; smooth continuous elevation gradients for heightmaps | `game-hdri-skybox-pipeline` / `game-3d-terrain-heightmap-splat` |

## Optional User Workflow Catalog (`workflows/catalog.json`)

Users can optionally place a lightweight `catalog.json` inside `--workflows-dir` to declare preferred workflows for specific image/animation tasks without changing any code. `discover` automatically loads and returns it if present:

```json
{
  "expression_swap": {"workflow": "ill_expression_swap_api.json", "notes": "Keep denoise 0.45-0.55; append BiRefNet node"},
  "ui_panel": {"workflow": "moss_ui_layout_api.json", "notes": "Disable prompt enhancer when passing layout boxes"},
  "cross_inpaint": {"workflow": "inpaint_seam_api.json", "notes": "Use shifted tile + magenta cross mask"},
  "loop_anim": {"workflow": "minimax_h3_first_last_api.json", "notes": "Lock first and last frame to keyframe"}
}
```

## Autonomous Agent Workflow

1. **Discover first**: Run `discover` to inspect live ComfyUI models/nodes, existing workflow JSONs, optional `catalog.json`, and configured cloud API env vars.
2. **Match task to workflow**: Check `catalog.json` and local workflow filenames first; otherwise pick the workflow pattern from the matrix above and select the best available local model or cloud API.
3. **Inspect before patching**: Call `inspect` on any existing ComfyUI API JSON to verify exact node IDs and editable inputs, then patch via `--set` or `--patch-json` (preview complex edits with `--dry-run`).
4. **Hand off and close the QA loop**: Pass outputs in `--output-dir` to `game-asset-pipeline-orchestrator` or the target downstream skill, then validate with `game-asset-qa-gate`. On `FAIL`/`WARN`, decide whether to adjust upstream generation (seed, prompt, matting node, provider) or downstream post-processing.

## Gotchas

- **UI graph vs. API prompt JSON**: ComfyUI's default Save exports a UI graph JSON with a top-level `nodes` list, which `/prompt` cannot execute directly. `inspect` detects this format and warns you so you can ask the user to export API format (`File -> Export (API)`) or assemble an API prompt dict.
- **Never expose secrets**: Always pass cloud keys via `--auth-env ENV_VAR_NAME`. `discover` only reports variable names that are set and never prints secret values.
- **Keep matting upstream**: Whenever transparent cutouts are needed and semantic matting or native alpha nodes exist in ComfyUI, run them inside the generation graph to prevent white halos and enclosed holes on white clothing or hair.
