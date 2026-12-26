# 3D real-asset regression — 2026-12-26

Follow-up to the three issues in [the initial real-asset report](real-asset-cases.md). Same CC0 Lantern GLB fixture, Python 3.12, Pillow 13, trimesh 5.2.6, networkx 3.7, Godot 4.8.

## Hole filling and multipart QA

- Added networkx to requirements and a missing-face repair regression (watertight after repair). Missing dependency now raises a clear error rather than silently skipping the operation.
- On Lantern, actual hole fill would have added 128 faces and introduced 64 non-manifold edges. Cleanup now attempts repair on a copy and rejects damaging edits. All 5394 triangles and legitimate parts were retained; zero non-manifold edges; open boundaries remain honestly reported as WARN.
- QA now position-welds UV seam splits, counts components, and checks spatial proximity to substantial parts. Lantern: 16 components, zero suspected distant debris, WARN (open boundaries and multipart review) rather than a false FAIL. Explicit single-shell policy or explicit component limit still fails. Known multipart policy removes the count-only review warning, without hiding topology or possible debris.
- Added synthetic tests for attached small detail vs distant tiny debris, explicit single and multipart policies, and propagated cleanup partial status through orchestrator.

## PBR optimizer

Confirmed the previously suspected bug: original Lantern has base color, metallic/roughness, normal and emissive images and explicit tangent attributes. Previous optimized GLB lost all except base color and replaced the metallic/roughness factors. New default direct glTF path preserves the material/texture JSON and every vertex attribute, without reconstructing a diffuse-only material. Unsafe diffuse atlas merge is rejected.

| Property | Original / previous output | Fixed output, cap 2048 | Fixed output, cap 1024 |
|---|---|---|---|
| Material / images | 1 / 4 originally; old output 3 / 3 (diffuse only) | 1 / 4, JSON exact | 1 / 4, JSON exact |
| Embedded image payloads | Four 2048² maps | All four byte-exact | Four 1024² maps pixel-exact against intentional Lanczos resize |
| Triangle attribute values | 5394 triangles, 4145 vertices, including tangents | Exact triangle values and winding | Exact triangle values and winding |
| Vertex-cache ACMR | 0.9904 | 0.8511 (14.06% reduction) | 0.8511 (14.06% reduction) |
| File bytes | 9,564,264 originally | 9,564,852 (no image downsample) | 2,828,448 (70.43% smaller) |
| Godot 4.8 load | 3 surfaces | 3 surfaces, all five texture bindings (metal/roughness share an image) loaded | Same |

Use the direct optimizer on the original GLB when fidelity is important; separate geometry cleanup may rebuild mesh attributes. The data and engine import checks above are not rendered pixel comparisons. Resizing explicitly sacrifices spatial resolution. External compression companion files are not covered.

## Reproduce

From the repository root (with requirements installed), fetch the checked public fixtures using the earlier report, then:

```bash
F="$PWD/validation-work/fixtures"
O="$PWD/validation-work/fix3d"
mkdir -p "$O"
python skills/ai-3d-mesh-pipeline/scripts/mesh_pipeline.py clean "$F/lantern.glb" "$O/lantern_clean.glb" --preset godot --min-island-ratio 0.05 --target-height 1.8 --pivot bottom-center
python skills/game-asset-qa-gate/scripts/asset_qa_gate.py check-3d "$O/lantern_clean.glb"
python skills/game-3d-gltf-optimizer/scripts/gltf_optimizer.py optimize "$F/lantern.glb" --output-dir "$O/full" --max-tex-size 2048 --pure-python
python skills/game-3d-gltf-optimizer/scripts/gltf_optimizer.py optimize "$F/lantern.glb" --output-dir "$O/reduced" --max-tex-size 1024 --pure-python
python docs/validation/verify_materials.py "$F/lantern.glb" "$O/full/optimized.glb" --cap 2048
python docs/validation/verify_materials.py "$F/lantern.glb" "$O/reduced/optimized.glb" --cap 1024
python scripts/run_all_self_tests.py
```

For the Godot check, copy the original and both optimized GLBs into a blank project's res://models/ as original.glb, full.glb, reduced.glb; copy [verify_pbr_import.gd](verify_pbr_import.gd) to project root, run editor headless import and then the verification script. It checks all PBR bindings on each of the three surfaces.

Known limits: auto component classification is a heuristic (use explicit asset policy for ambiguous cases); unsafe hole fills remain warnings; direct optimizer explicitly rejects unknown compressed/extensions and records skipped primitives. Diffuse atlas merge rejects incompatible PBR inputs.
