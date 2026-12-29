# Baked secondary motion: an independent acceptance gate

## Motivation and evidence boundary

Character animation production benefits from using existing physics solvers and baking secondary motion offline rather than asking an image generator to redraw every pose. A private local experiment with a mature but license-uncertain character mesh demonstrated that hair roots could be fixed while spring-driven tips lagged and recovered. Proxy collision checks were insufficient; final posed meshes required explicit checks. Reducing abrupt frame-to-frame displacement by tuning damping and coupling also reduced expressive amplitude. This motivates the gate but the private mesh, its textures, render images and scripts are **not** included or redistributed, and do not count as a public reproducible character benchmark.

Technical sources: [Blender's rigid body baking and solver guidance](https://docs.blender.org/manual/en/5.2/physics/rigid_body/tips.html), [BVHTree overlap API](https://docs.blender.org/api/4.4/mathutils.bvhtree.html). Native Blender is used by the optional sampler, not reimplemented or bundled. The GPU and external inference are not required. The project intentionally does not claim automatic semantic strand grouping, full collision correction or robust simulation across unseen characters.

## Reproduction on original geometry

Fixture author: repository contributors; generated programmatically by `tools/make_fixture.py` under this repository's MIT terms. It creates two bones, two weighted box meshes and three independent saved .blend files: a rigid baseline, a smoothly keyframed secondary clip, and a deliberately snapping/intersecting clip. No commercial model, third-party assets, or simulated physics data required. This is a **native rig/mesh integration test**, not a physics solver benchmark or art-quality test.

Run from the repository root (requires Blender on PATH for this optional test, Python and NumPy as normal):

```bash
python docs/validation/verify_secondary_motion.py
```

Actual test: Blender 4.3.2, 30 FPS, 9 evaluated frames in each saved file, same main action. The sampler opens files with embedded script autoexecution disabled. Explicit test thresholds: root 0.1 mm, main position 0.01 mm, main rotation 0.1°, secondary step 8 mm/frame at 30 FPS, minimum nonzero motion 1 mm.

| Measurement | Smooth | Deliberately bad |
| --- | ---: | ---: |
| Protected position error | 0 mm | 0 mm |
| Protected orientation error | 0° | 0° |
| Root attachment error | 0 mm | 0 mm |
| Maximum secondary offset | 7.400 mm | 155.767 mm |
| Maximum adjacent sample displacement | 2.600 mm | 151.150 mm |
| Forbidden surface overlap | 0 frames | sample 4 (10 triangle pairs) |
| Result | PASS | FAIL |

The independent self-test also rejects no secondary motion, root drift, altered main poses, missing sample spacing and forbidden intersections, and returns WARN if no collision pairs are declared. These examples are intentionally fail-hard for the specified checks. No manual thresholds are inferred from appearance.

Remaining: measured collision depth and full containment, same-mesh internal collisions, fast between-sample contacts, native physics settings/automatic grouping and correction, real licensed characters with different hairstyles and clothing, full action loops and target-engine validation. Do not claim these from a PASS.
