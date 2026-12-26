# Real-asset acceptance cases — 2026-12-26

Revision: d94ace0e3757b500bdecae2d58e2355ec9da162b. Linux, Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, Pillow 13.0.0, trimesh 5.2.6, fast-simplification 0.2.0, Godot 4.8.

**18 of 28 skills exercised with real content** (including partial/CLI smoke checks), ten still synthetic/mock only. All 28 built-in self-tests passed in the previous round. No cloud generation, paid API, music download or private fixture redistribution. Public fixture binaries are not checked into Git.

## Inputs and reproducibility

From the repository root, using an isolated Python environment with requirements.txt installed:

```bash
F="$PWD/validation-work/fixtures"
O="$PWD/validation-work/results"
mkdir -p "$O"
python scripts/fetch_validation_fixtures.py --out-dir "$F"
```

The [fixture manifest](fixtures.json) records ten CC0 files, credit, URL, size and SHA-256. A clean download and cached verification both passed.

- [Lantern GLB](https://github.com/KhronosGroup/glTF-Sample-Assets/blob/main/Models/Lantern/README.md): Microsoft (2017), Frank Galligan (2018), CC0.
- [Brick Wall 001](https://polyhaven.com/a/brick_wall_001) diffuse/displacement and [Kloofendal 43d Clear Pure Sky](https://polyhaven.com/a/kloofendal_43d_clear_puresky) tone-mapped panorama: Poly Haven, [CC0](https://polyhaven.com/about-contact).
- Six Kenney Abstract Platformer sprites (2016), CC0; [Godot Dodge the Creeps credit](https://github.com/godotengine/godot-demo-projects/blob/master/2d/dodge_the_creeps/README.md).
- SDF test uses locally installed DejaVu Sans ([project/license](https://dejavu-fonts.github.io/)); font not distributed here.
- Previously tested private AI sprite strips and still: private, not redistributed.

## 1. Spritesheet, normal map, QA, atlas and icon pipeline

Create a deliberately offset strip from two actual walking frames (a public proxy for frame misalignment, not AI art).

```bash
python - "$F" <<'PY'
from pathlib import Path
import sys
from PIL import Image
f = Path(sys.argv[1])
a, b = [Image.open(f / "kenney" / n).convert("RGBA")
        for n in ("playerGrey_walk1.png", "playerGrey_walk2.png")]
w = max(a.width, b.width) + 16
h = max(a.height, b.height) + 28
im = Image.new("RGBA", (2*w, h))
im.paste(a, (8, 8)); im.paste(b, (w+8, 13))
im.save(f / "kenney_walk_sheet.png")
PY
python skills/game-asset-pipeline-orchestrator/scripts/asset_orchestrator.py run "$F/kenney_walk_sheet.png" --output-dir "$O/public_sprite" --profile sprite
python skills/game-texture-atlas-packer/scripts/atlas_packer.py pack "$F/kenney" "$O/public_atlas" --name atlas --extrude 2 --padding 2 --pot
python skills/game-texture-atlas-packer/scripts/atlas_packer.py unpack "$O/public_atlas/atlas.png" "$O/public_atlas/atlas.json" "$O/public_unpacked"
python skills/game-ui-icon-pipeline/scripts/ui_icon_pipeline.py normalize-icons "$F/kenney" -o "$O/public_icons" --size 128 --padding 0.14
```

Actual: 248×153 sheet, 2 isolated normal frames, 0.0% alpha fringe, QA WARN solely NPOT. Atlas round-trip six of six original dimensions, alpha channels and visible RGBA byte-exact. Six icon proxies 128×128 nonempty RGBA; real UI art/optical alignment and 9-slice not yet tested.

```bash
python - "$F" "$O" <<'PY'
from pathlib import Path
import sys,json,numpy as np
from PIL import Image
f,o=map(Path,sys.argv[1:])
a=json.loads((o/"public_sprite/pipeline_report.json").read_text())["assets"][0]
n=next(x for x in a["stages"] if x["stage_id"]=="sprite_normals")
assert n["status"]=="PASS" and json.loads(n["stdout_tail"])["frames_processed"]==2
assert a["status"] in ("PASS","WARN") and a["qa_report"]["metrics"]["alpha_fringe_ring_pct"]==0
for p in sorted((f/"kenney").glob("*.png")):
    src=np.array(Image.open(p).convert("RGBA"))
    dst=np.array(Image.open(o/"public_unpacked"/p.name).convert("RGBA"))
    icon=np.array(Image.open(o/"public_icons"/p.name).convert("RGBA"))
    assert src.shape==dst.shape and np.array_equal(src[...,3],dst[...,3])
    assert np.array_equal(src[src[...,3]>0],dst[dst[...,3]>0])
    assert icon.shape==(128,128,4) and np.any(icon[...,3])
print("PASS real sprite, atlas and icon smoke checks")
PY
```

Private AI regression from previous round: fixed 192×208 idle foot bottoms [196,196,196,196,196,196]; jump [196,189,165,185,196] (31px instead of zero lift). Godot 4.8 playback advanced both animations. Normals processed six cells and alpha fringe reduced from 17.737% to 0.0%. Private still cutout produced skeletal parts this round; joint deformation not validated.

## 2. Static 3D prop, collider, optimizer, impostor and QA

```bash
python skills/ai-3d-mesh-pipeline/scripts/mesh_pipeline.py inspect "$F/lantern.glb" --up-axis y
python skills/ai-3d-mesh-pipeline/scripts/mesh_pipeline.py clean "$F/lantern.glb" "$O/lantern_clean.glb" --preset godot --min-island-ratio 0 --target-height 1.8 --pivot bottom-center > "$O/lantern-clean.json"
python skills/game-3d-gltf-optimizer/scripts/gltf_optimizer.py optimize "$F/lantern.glb" --output-dir "$O/gltf" --max-tex-size 1024 --pure-python
python skills/game-3d-collider-pipeline/scripts/collider_pipeline.py fit-primitives "$O/lantern_clean.glb" --primitive-threshold 0.65 --out-json "$O/collider.json" --export-glb "$O/collider.glb" --engine godot
python skills/game-3d-to-2d-impostor-baker/scripts/impostor_baker.py bake "$F/lantern.glb" -o "$O/impostor" --angles 8 --frame-size 96 --supersample 1
# Expected nonzero exit on this multipart asset. Inspect the rules.
python skills/game-asset-qa-gate/scripts/asset_qa_gate.py check-3d "$O/lantern_clean.glb"
```

| Check | Actual |
|---|---|
| Clean: scale, pivot, triangles | Height 25.664219 → 1.8m, pivot 3.827576 → 0.0m; 5394 triangles unchanged, vertices 4145 → 3767. |
| Hole fill | PARTIAL: ModuleNotFoundError (networkx) in stock requirements; step logged skip and returned exit 0. Surface remains open. |
| QA | FAIL MESH_FLOATING_ISLANDS (16 components); WARN MESH_NOT_WATERTIGHT. Lantern has legitimate disconnected construction. Do not blindly strip parts to make a counter green. |
| Optimize (no material merge) | ACMR 0.9904 → 0.8504 (14.13%), 5394 triangles unchanged; 9,564,264 → 1,419,852 bytes with 1024 texture limit. Not lossless: source material/image counts 1/4 vs optimized 3/3; require relit PBR/emissive fidelity checks. |
| Collider | OBB efficiency 24.464%, single convex hull 58.2859%; recommends decomposition. Fallback OBB export is not proof of collision clearance. |
| Impostor | Eight frames, 768×96 albedo/normal, alpha pixel-identical. Visual/material fidelity and engine 2D lighting pending. |
| Godot 4.8 headless import + instantiate | Original 3 mesh nodes; clean 1 mesh; optimized 3 meshes; collider 1 mesh + 1 CollisionShape3D; all loaded. |

Reproduce import in a blank Godot project: place the original, clean, optimized and collider GLBs in res://models/ (names lantern.glb, lantern_clean.glb, optimized.glb, collider.glb), copy [verify_glb.gd](verify_glb.gd) into the project root, run Godot headless editor import then run the script. This verifies instantiation, not rendering fidelity.

## 3. Real texture and displacement data

```bash
python skills/pbr-material-extractor/scripts/pbr_extractor.py extract "$F/brick.png" -o "$O/pbr" --preset stone --godot-tres --unity-mask
python skills/seamless-terrain-tileset/scripts/terrain_tools.py cross-prepare --input "$F/brick.png" --output "$O/brick_shifted.png" --mask-output "$O/brick_mask.png"
python skills/game-isometric-tile-pipeline/scripts/iso_tile_pipeline.py ground "$F/brick.png" "$O/brick_iso.png" --tile-width 128 --tile-height 64 --thickness-px 24 --preview "$O/brick_iso_preview.png"
python skills/game-3d-terrain-heightmap-splat/scripts/terrain_heightmap_splat.py process "$F/brick_displacement.png" --engine godot --size 257 --droplets 2000 --out-dir "$O/terrain"
```

- PBR eight image maps at 1024² (albedo, AO, height, metallic, normal, ORM, roughness, Unity mask), material.tres present. Need reference channel and relit comparison to validate estimates.
- Cross-shift and inpaint mask generated. Preparation only, not repaired seam. No inpaint API used.
- Isometric 128×88 output, 4096 diamond inside pixels, zero outside diamond bleed.
- Heightmap input uses real material displacement as a decoder proxy, not DEM landscape. PNG/R16 exact equality, 132,098 bytes, splat channel sum 255 everywhere. Actual engine landscape/erosion validation pending.

## 4. Sky, grading and font

```bash
python skills/game-hdri-skybox-pipeline/scripts/hdri_skybox_pipeline.py convert --input "$F/sky_ldr.jpg" --width 1024 --face-size 128 --irradiance-width 64 --output-dir "$O/hdri"
python skills/game-color-lut-pipeline/scripts/lut_pipeline.py match-style --reference "$F/sky_ldr.jpg" --source "$F/brick.png" --out-cube "$O/matched.cube" --preview-out "$O/brick_graded.png" --size 16
python skills/game-sdf-font-atlas/scripts/sdf_font_atlas.py generate --font /usr/share/fonts/truetype/dejavu/DejaVuSans.ttf --out-dir "$O/sdf" --font-size 48 --charset ascii
python skills/game-sdf-font-atlas/scripts/sdf_font_atlas.py preview --atlas-json "$O/sdf/font_sdf.json" --text 'LEVEL UP! 123' --out "$O/sdf_preview.png" --scale 3.0
```

- HDRI six faces + irradiance and .hdr, seam max difference 0.011765 → 0.0, cubemap edge mean diff 0.003024, estimated peak radiance 7.0. Measured radiance cannot be recovered from tone-mapped image.
- 16³ style LUT and full-size preview generated; color stats present, not an aesthetic judgment.
- DejaVu Sans ASCII 95 glyphs, 1024×512 SDF atlas and 3× preview, JSON and BMFont descriptors. CJK and engine shader not covered.

## New blockers and priorities

1. Mesh cleanup silently skips hole filling without networkx. Declare or explicitly report dependency/partial status; distinguish intentional open surfaces.
2. QA default one-island policy rejects legitimate multipart objects; implement asset-specific policy and distinguish UV seams/intentional pieces from actual debris.
3. Optimizer success on import does not prove shading preservation. Audit texture channel export and render comparison.
4. Keep the ten S-only skills and partial branches visible in [coverage matrix](skill-evidence.md). Prioritize actual mesh deformation, normal-map lighting, engine tile movement and local ComfyUI workflow. Record failure as failure, even when a CLI exits 0.

**Follow-up:** The three issues above were addressed and retested; see [3D regression results](mesh-fix-regression.md). This page preserves the original failed measurements for comparison.
