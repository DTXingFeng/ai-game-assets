---
name: game-hard-surface-csg
description: Generate multipart hard-surface game props through an installed, version-pinned external Sculta (formerly Forma) CLI, strict CSG checks, independent seam-safe GLB topology and material audit, and atomic delivery. Use for mechanical housings, architecture, prop assemblies and exact parametric geometry, not organic character sculpting or automatic rigging. Requires explicitly available external Sculta, not an auto-installed dependency.
---

# Strict hard-surface CSG upstream

When the requested prop is describable in solid primitives, profiles, repeated parts, and relational dimensions, prefer a competent native modeling tool or use an independently installed Sculta CLI. This skill is a thin **MIT adapter** around a separate GPL tool, not a copy or replacement of its implementation. See [upstream project](https://github.com/wrong-nebula/sculta) and [release history](https://github.com/wrong-nebula/sculta/releases) for versions/licensing; the December 2026 Forma name now redirects to Sculta. Do not vendor GPL source/binaries into this repository or assume its license is MIT.

1. Use the installed tool's own `spec` and authored requirements. Use separate named parts and materials, semantic selectors, strict boolean operations and explicit units. Prefer a full DCC if sculpting, complex animation, texture painting, or high-fidelity PBR is needed.
2. Supply a reviewed, self-contained declarative source file; no third-party untrusted scripts and no implicit installation/download. Confirm the exact executable and version. The optional adapter runs it in a temporary output directory without a shell, requires strict results, audits exported GLB independently, and publishes only after all checks pass.
3. Inspect the actual preview (and in-engine imported GLB) for correct proportions and assembly. Watertight geometry is an engineering property, not proof of good art or clearances. Do not merge separate props merely to make a single connected mesh.
4. Route valid GLB to the existing [mesh](../ai-3d-mesh-pipeline/SKILL.md), [GLTF optimizer](../game-3d-gltf-optimizer/SKILL.md) or [collider](../game-3d-collider-pipeline/SKILL.md) pipelines only as needed; preserve original materials, normals and part hierarchy.

```bash
# External tool already acquired from its verified upstream release/package.
python scripts/hard_surface.py generate prop.sculta ready-prop --tool /path/to/sculta --version 0.5.1 --min-parts 3 --min-materials 2
# For an explicitly installed WASM CLI, pass its bin/sculta.mjs instead; a local Node runtime is required.
python scripts/hard_surface.py audit ready-prop/asset.glb --min-parts 3 --min-materials 2
python scripts/hard_surface.py self-test
```

The adapter expects the tested CLI contract (0.5.1): full `--scene --strict --json` observation, no approximate boolean, and one geometry per observed named solid. For complex instances/multiple primitives, count mismatch intentionally fails closed; use tool-native inspection/explicit assembly validation rather than weakening checks. Source units and GLB +Y-up are different coordinate conventions. Reports measure each geometry on a position-welded diagnostic copy (hard normal/UV split vertices retained in deliverable). Independent per-part checks do not certify assembly contact/clearance.

An original working example is [signal relay](references/relay.sculta). The upstream idea was located through [RepinSky's Forma video](https://www.douyin.com/video/7715797040608955690).
