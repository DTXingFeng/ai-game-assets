# Secondary motion trace, version 1

The optional Blender sampler accepts this explicit manifest:

```json
{
  "armature": "FixtureRig",
  "meters_per_blender_unit": 1.0,
  "start_frame": 1,
  "end_frame": 9,
  "samples_per_frame": 1,
  "stop_index": 3,
  "protected_bones": ["Head"],
  "strands": {
    "short_hair": {"anchor": "Head", "root_bone": "Hair", "tip_bone": "Hair"}
  },
  "surface_pairs": [{"id": "hair:face", "a": "HairMesh", "b": "Face"}]
}
```

State the real scale explicitly. The stop index is zero-based in the sampled sequence, not a scene frame number; it is the **declared** main-action stop, not an automatically detected stop. Both projects must use the same manifest, main action, shape/material state and expected scene scale. A strand's root is the specified first bone head and tip the specified last bone tail. Protect body/head/neck or other bones whose exact transforms must not be changed. Reference and candidate must share names, time grid, stop index, and pair IDs. Do not use a scaled/sheared bone transform as a rigid anchor; prepare a rigid frame or use a verified neutral socket.

The sampler reads pose bones from the evaluated armature, applies its world transform, converts to metres, and reads evaluated mesh vertices in world metres. It triangulates the evaluated polygons and uses Blender's BVH surface-overlap query. Each unordered forbidden pair must be declared once; pairs expected to touch or intersect by design should be documented separately, not mislabeled forbidden. This simple detector cannot establish volume containment, signed depth, a clearance tolerance or collision within unsampled intervals. Split meshes to check meaningful distinct pairs and use a specialist collision checker for continuous/closed-volume or internal self-intersection cases. Sampling baked files is not a simulation or cache bake; export from final saved animation, without running untrusted embedded scripts.

Trace JSON:
- `version: 1`, `units: "m"`, `fps` (actual samples per second), `stop_index`, `collision_pairs: ["hair:face"]`.
- `frames`: at least three consecutive uniformly sampled frames; each has `time_s`, `anchors` mapping name to a 4×4 row-major rigid world transform, `strands` mapping name to `{anchor, root:[x,y,z], tip:[x,y,z]}` in world metres, and `surface_overlap` containing every declared pair mapped to its observed overlapping triangle-pair count (integer >=0). No pair declaration means coverage NOT_EVALUATED; incomplete observations are invalid. Custom traces must identify genuine measured observations, not populate zero placeholders.
- Bone normal scale: transforms must be proper rotations (orthonormal, determinant +1) with translation and bottom row [0,0,0,1]. Protect actual transforms, not a reconstruction from inferred angles. Time increments must be 1/fps within floating-point tolerance.

The audit transforms each point into its own protected parent coordinate frame. With world position p and anchor (R,t), relative position = R^T(p-t). Difference of the candidate tip and rigid tip in that frame is the secondary offset. The report states the maximum offset magnitude, offset difference between adjacent samples, finite-difference acceleration, maximum after the declared stop and where it occurs, and final residual. These are samples rather than physical jerk or continuous collision bounds. Main action compares protected translations and geodesic rotation angle; verify every important main bone in the manifest. Root lock compares local roots to the rigid counterpart. A rigid baseline must have constant local root and tip within the root tolerance. A movement gate requires at least one declared strand to reach the supplied minimum offset, not every strand; inspect per-strand output to verify directions and phase. Thresholds apply at the declared sample rate; do not compare mm/frame across different rates.

Exit code 1 = FAIL, 0 = PASS or WARN (check JSON status), 2 = invalid input. Pass only speaks to supplied samples, markers, and forbidden pairs; manual multi-angle playback and target engine acceptance remain required.
