# Manifest contract

All file paths resolve relative to the JSON manifest. World units for the examples are rendered pixels; use consistent units. The Y axis points down. Supported placement is a positive axis-aligned texture scale; transform rotated/skewed supports into a common scene-coordinate mask before using this tool. Specify the actual atlas source canvas, not the packed rect, or account for trim offsets and pivots.

```json
{
  "contacts": [{
    "id": "lantern-base",
    "surface_mask": "ground-mask.png",
    "surface_origin": [100, 400],
    "surface_size": [256, 96],
    "anchor_world": [180, 404],
    "band": [0.0, 0.25],
    "radius_px": 2,
    "alpha_threshold": 128,
    "tolerance": 1.0
  }],
  "parallax": [{
    "id": "scroll",
    "factors": {"far": [0.2, 0], "near": [0.7, 0]},
    "samples": [
      {"camera": [0, 0], "layers": {"far": [0, 0], "near": [0, 0]}},
      {"camera": [1.25, 0], "layers": {"far": [-0.25, 0], "near": [-0.875, 0]}},
      {"camera": [5, 0], "layers": {"far": [-1, 0], "near": [-3.5, 0]}}
    ],
    "tolerance": 0.075,
    "require_depth": true,
    "require_subpixel": true
  }],
  "rigidity": [{
    "id": "layer-light",
    "registered_frames": ["layer-local-0.png", "layer-local-1.png"],
    "unchanged_mask": "unchanged.png",
    "max_code_delta": 0
  }]
}
```

Contact reads topmost mask coverage above threshold in each nearby column within the independent band, then uses the median support height; empty/sparse coverage is incomplete. Tolerance applies to actual scene units. Ground physics and alpha coverage need a separate collision check.

Parallax measures observed origins against the initial origin minus driver displacement times each authored factor; it detects fractional movement collapsing to integer deltas when the subpixel policy is active. A fixed-camera game can use a declared, measured scrolling driver rather than moving the actual camera. For looping layers, unwrap positions using the engine's repeat width before providing the trace. This tool intentionally does not infer period, zoom, camera rotation, or viewport scaling. Capture at the presentation transform, not rounded screenshot coordinates if the intended contract is fractional movement. If all provided movement increments predict integer steps, evidence is incomplete for a subpixel requirement.

Rigidity requires registered layer-local PNGs, normalized color encoding, a mask that independently identifies persistent lit regions, and matching image dimensions. It ignores invisible RGB, includes alpha changes, reports exact code-value errors, and cannot distinguish intentional color changes from bugs without a correct mask. It does not perform optical flow or register arbitrary frames.
