# Motion JSON

The portable guide uses Y-up, meters or any consistent world unit, and Z-depth. All poses have identical joint IDs. The single camera is an orthographic viewer with fixed pixel size, world-space target, pixels per unit and yaw; per-frame camera overrides are invalid. The camera yaw rotates about +Y. Rendered capsule radius is in world units. The model is neutral white/gray, on a dark neutral canvas with a fixed ground line; it isn't a greenscreen extraction or final art.

A complete example can be generated via `demo-input`. Minimal schema:

```json
{
  "fps": 12,
  "loop": true,
  "camera": {"size": [192,192], "pixels_per_unit": 80, "target": [0,0.5,0], "azimuth_deg": 30},
  "bones": [{"from": "foot", "to": "top", "radius": 0.08}],
  "spheres": [],
  "contact_markers": {"sole": {"joint": "foot", "offset": [0,-0.08,0]}},
  "ground_y": 0,
  "ground_tolerance": 0.015,
  "slip_tolerance": 0.015,
  "length_relative_tolerance": 0.025,
  "loop_tolerance": 0.0001,
  "contact_space": "world",
  "frames": [
    {"joints": {"foot": [0,0.08,0], "top": [0,0.88,0]}, "contacts": ["sole"]},
    {"joints": {"foot": [0,0.08,0], "top": [0,0.88,0]}, "contacts": ["sole"]}
  ]
}
```

In `root-motion-compensated` mode every frame must additionally provide a measured or authored `root_motion` vector. It is added to the contact marker position to assess world-space planted slip; the reference image still shows the supplied local poses. Root-relative walking animation often has intentional local foot motion, so don't declare it incorrectly as world space. `loop: true` uses a repeated final pose, tests the joint positions themselves, and retains the exact terminal reference frame for comparison. Exclude the duplicate terminal frame from periodic playback. No contacts declared means no evidence of planted contact. This tool has no appearance-matching, gait semantics, video inference, or automated joint recognition.

Sampling: all frames are at exact uniform `1/fps`; camera and joint positions in the manifest are authoritative. Contact gaps are signed world Y distances; sliding is horizontal distance only between adjacent samples with the same planted marker. A larger authored time interval can conceal instant slips, so choose a capture frame rate that matches the motion.
