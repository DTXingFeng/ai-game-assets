# Authored layered character: native export and explicit socket QA

Scope: extend the existing 2D rig part cutter, not a new skill or a claim of
automatic layer generation. Cutting a flattened image cannot recover hidden
parts. The previous combined pivot coverage check can falsely pass if only
one part supplies opacity. Independent layer export avoids that loss of
source art; new sampled socket checks gate actual pair overlap.

## Real fixture and reproduction

The official Godot cutout tutorial supplies GBot source parts:
[Godot tutorial](https://docs.godotengine.org/en/latest/tutorials/animation/cutout_animation.html),
[official archive](https://github.com/godotengine/godot-docs-project-starters/releases/download/latest-4.x/cutout_animation_assets.zip),
SHA-256 `81eb878a1fa28367a30278b83cc9167922da50d106015761f3c70c9ccbf2d0b6`.
GBot character copyright Andreas Esau, MIT, as documented by the
[Godot demo project](https://github.com/godotengine/godot-demo-projects/blob/master/2d/skeleton/README.md).
The repo does not redistribute source art or upstream rig code. It contains
only independently authored positions, pivots and pose contracts; the test
selectively reads 14 named PNG entries from the pinned archive. Rest positions
were measured against the source complete image and visually assembled;
far foot and pivots are hand-authored approximations, not the official rig.

```sh
python docs/validation/verify_authored_rig.py /path/to/cutout_animation_assets.zip /tmp/gbot-proof
godot --headless --editor --path /tmp/gbot-proof --import --quit
godot --headless --path /tmp/gbot-proof --script res://verify_layered_rig_runtime.gd
```

The two fixture manifests differ only at `arm_r` pivot [62,389] vs [91,389].
Initial placement used a visible shoulder point rather than the actual
parent socket; the second location sits within the physical overlap.
Four explicit test poses include rest, shoulder and elbow ± rotations, and a
multi-ancestor compound pose. Probe radii 6 and 7px respectively; opacity
threshold 0.95; test minima are not universal design requirements.

| Result | Wrong shoulder pivot | Corrected attachment pivot |
| --- | ---: | ---: |
| Shoulder combined opacity (all 4 sampled poses) | 100% | 100% |
| Shoulder pair overlap (all 4 sampled poses) | 0% | 100% |
| New shoulder gate | 0/4 | 4/4 |
| Elbow gate | 4/4 | 4/4 |
| All decoded PNG channels exactly preserved | 14/14 | 14/14 |

The packer preserves source layers even when partially or completely hidden,
including transparent RGB, and does not add synthetic cap pixels.
Godot 4.8.stable.official.6b1d9928d imported all 14 textures with the specified
draw order and executed the four poses. The independently generated
rest-coordinate FK oracle checked all bone origins and two attachment points
per part: **168/168 comparisons within 0.005px**, max discrepancy
0.00006115px. Headless execution is native transform/texture validation,
not GPU rasterization or a real animation-quality guarantee.

The contact tests are deliberately limited to the shoulder and elbow; other
joints, arbitrary rotations, color continuity, complete draw-order/occlusion
semantics, mesh deformation, IK and Spine runtime import remain unverified.
The negative result diagnoses the **specified opaque socket contract** and
does not prove a visible detached arm in every pose.

The self-test additionally rejects a disconnected child when a parent fully
covers the probe disk, preserves transparent RGB, and rejects cyclic parent
graphs, unsafe names, and ambiguous Z order.

Full repository regression: 33/33 script self-tests across 32 skills passed.
No new mandatory dependencies and no paid image/video inference were used.
