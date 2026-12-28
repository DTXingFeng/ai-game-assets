# Lossless motion registration (2026-12-28)

The existing silhouette-centering mode is useful for fixed shapes, but can
translate a stable body when a wing, arm or held object changes the bounding
box. The new explicit `register` command is an extension of the existing
sprite stabilizer, not a new semantic tracking model or new skill. It accepts
a separately marked integer source anchor and authored trajectory for each
transparent cell, translates without resampling, and rejects clipping or
missing cells. It does not alter the legacy command.

## Real-asset regression

Uses the two original CC0 Kenney Abstract Platformer flying enemy frames
listed in [fixtures.json](fixtures.json), with verified original SHA-256:
`62da7d43b4a75a5ecc16e8d4e6c8e7c0d64492d06bfc1aac1b56529ca6215c2b`
and `bb754c99971c8f8c52002483ce9e5353a7c04807c4591cf6c70df01136af920a`.
The source texture has two distinct wing poses. Repeat them for four test
frames, add controlled input placement errors, and author anchor offsets
(0,0), (0,0), (12,-8), (-8,5) in source pixels. The red eye-disc center
is independently measured from the source, then rounded to the nearest
integer pixel-edge coordinate. This semantic region is only meaningful for
these fixtures. Compare the legacy centered silhouette with exact landmark
translation at the same 240×240 cell size. The separate white highlight
centroid is the measured control point.

| Frame | Legacy center error (px) | Explicit landmark error (px) |
|---|---:|---:|
| 1 | 18.028 | 0 |
| 2 | 2.000 | 0 |
| 3 | 10.817 | 0 |
| 4 | 8.544 | 0 |

In addition, the repository’s existing four-frame knight showcase GIF (SHA-256
`aeb6e78dc01d556dd8b53a37b74c6398f7a3ebd93646bdcf42da29f3d7e1d785`)
was decoded, deliberately shifted, then restored to its original authored motion.
4/4 frames preserve every nonzero-alpha RGBA pixel exactly relative to the
original common center; no new generation or pose improvement is claimed.

4/4 PNG atlas crops retain all original nonzero-alpha RGBA pixels exactly and
the original number of visible pixels; no interpolation. A synthetic regression
also checks alpha=1, changed silhouette, intentional displacement and invalid
input rejection. These are transport/registration measurements on real art
with controlled perturbations, not a benchmark of AI pose generation or a
claim that an image model can annotate arbitrary landmarks reliably.

Reproduce from a directory containing both pinned PNG files:

```sh
python docs/validation/verify_landmark_registration.py /path/to/kenney /tmp/landmark-proof
python skills/ai-spritesheet-stabilizer/scripts/spritesheet_stabilizer.py register \
    --input /tmp/landmark-proof/raw.png --grid 4x1 \
    --landmarks /tmp/landmark-proof/landmarks.json --cell-size 240x240 \
    --output /tmp/landmark-proof/registered.png --json-out /tmp/landmark-proof/registered.json \
    --godot-tres /tmp/landmark-proof/registered.tres --fps 5
```

## Engine evidence

Create a minimal Godot project; copy registered.png, registered.tres, and
[verify_registered_playback.gd](verify_registered_playback.gd) to the project root.
Run the editor headlessly to import, then execute the probe:

```sh
godot --headless --editor --path /path/to/project --import --quit
godot --headless --path /path/to/project --fixed-fps 60 --script res://verify_registered_playback.gd
```

Tested Godot 4.8.stable.official.6b1d9928d: four imported AtlasTexture regions
of the expected dimensions, all four frames visited during playback at a
common centered node origin. CLI output PNG byte-identical to the Python
test. This checks native resource binding and runtime playback, not GPU
raster capture. Final human-visible motion still depends on accurate semantic
landmarks, intended trajectory, consistent anatomy, timing and authored
contact; inspect final clips at native game resolution.

Full regression: 33/33 existing script self-tests across 32 skills passed with
Pillow 13.0.0, NumPy 2.3.5, SciPy 1.17.0, trimesh 5.2.6,
fast-simplification 0.2.0 and networkx 3.7; no new required dependencies.
