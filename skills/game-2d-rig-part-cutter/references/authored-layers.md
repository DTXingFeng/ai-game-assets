# Independently authored layers and pose checks

Prefer real independent transparent layers (including painted hidden parts) over
re-cutting a flattened character. Flattened masks cannot recover concealed art.
The `pack-layers` command packages already-generated RGBA PNGs; it does not
redraw edges, invent hidden geometry, or apply joint caps.

Create a manifest in the following coordinate convention: shared rest canvas,
pixel-edge coordinates, +X right, +Y down. A PNG's `origin` is its full image
top-left (including transparent padding); `pivot` and `tip` are absolute
rest-canvas joint positions. Negative origins are allowed for off-canvas art.
Use integers for origins, up to two decimal places for pivots/tips. Independent
draw orders must be unique, and parents can appear in any input order.

```json
{
  "canvas_size": [512, 512],
  "root_pivot": [256, 480],
  "parts": [
    {"name":"body","parent":"root","texture":"body.png",
     "origin":[165,145],"pivot":[256,350],"tip":[256,185],"draw_order":1},
    {"name":"arm","parent":"body","texture":"arm.png",
     "origin":[300,165],"pivot":[312,180],"tip":[378,240],"draw_order":0}
  ]
}
```

```sh
python scripts/rig_part_cutter.py pack-layers layers.json -o character_rig
```

Paths resolve relative to the manifest. Provide actual RGBA PNGs, not flattened
RGB or a contact sheet. No trimming or interpolation: all four decoded
channels are preserved, even transparent RGB and the area hidden by a parent
in the rest pose. Exported filenames are normalized part names, with a
Godot scene, Spine 4.1 region attachment JSON, and rig manifest. Put the folder
at the Godot resource prefix or pass `--res-prefix`. Inspect the source pose,
the planned layering, and the intended joints separately. Spine import is not
automatically tested by this operator.

## Authored socket checks

A combined opaque disk alone can be covered by one disconnected part. Check
both combined opacity and **parent-child intersection** before accepting an
authored joint. Declare probes only where the design requires an opaque
connection. A separated mechanical joint, intentional transparency, a loose
decorative layer or a joint that uses another connector layer may need a
different contract. Do not invent checks from the shape of the output itself.

For an explicit two-part elbow with a required opaque socket:

```json
{
  "joint_probes": [
    {"child":"arm","radius":6,"min_union":0.95,"min_overlap":0.25}
  ],
  "poses": [
    {"name":"rest","angles":{}},
    {"name":"left","angles":{"body":10,"arm":-45}},
    {"name":"right","angles":{"body":-10,"arm":45}}
  ]
}
```

```sh
python scripts/rig_part_cutter.py audit-joints character_rig/rig_manifest.json poses.json --report joints.json
```

The CPU sampler composes ancestor rotations in degrees (positive clockwise,
+Y down), bilinearly samples each layer's source alpha on a half-pixel disk,
and evaluates opaque (≥95% alpha) union coverage and pair overlap. Thresholds
are semantic, user-authored acceptance criteria, not universal defaults.
A failed contract exits nonzero; a pass proves only the named probes and
sampled poses. Reinspect pivots and layer overlap; do not lower the thresholds
merely to make the report pass. It does not judge anatomical correctness,
texture color/style, visible occlusion, full motion paths, IK, mesh deformation,
software-specific filtering or GPU blending. Verify actual target-engine
transforms and inspect the rendered poses at native resolution. Compare a
flattened target rest reference separately if exact visual matching is needed.
