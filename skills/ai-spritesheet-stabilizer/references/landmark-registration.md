# Lossless registration using authored landmarks

Use on already-transparent, equal-cell, fixed-camera sprite sequences. A silhouette
center moves when the pose changes; a bottom edge can be a weapon, cape or lifted
foot rather than the intended ground. Height normalization can erase genuine squash
and stretch. Do not make either transform compulsory.

Choose a repeatable landmark relevant to the intended motion (a pelvis/root, rigid
joint, planted foot when contact is explicitly intended, or an eye/rigid center for
a hovering creature). Identify it independently on each original frame, using
artist annotations, rig data or semantic inspection. Do not derive the landmark
from the silhouette bounding box. Author its intended motion relative to a shared
origin separately. A moving pelvis is not a defect: preserve its intended offset.
If positions cannot be determined reliably, stop for visual inspection instead of
inventing them. One landmark removes translation only; it cannot fix scale,
rotation, inconsistent anatomy, timing, or hallucinated art.

Create a JSON list with one record per cell in row-major order:

```json
[
  {"index": 0, "source_anchor": [42, 64], "offset": [0, 0]},
  {"index": 1, "source_anchor": [46, 57], "offset": [3, -8]}
]
```

Integer pixel-edge coordinates (top left = 0,0; +x right, +y down), measured
relative to the full input cell, not a trimmed image. Coordinates may fall on
the cell's boundary. The second landmark intentionally moves right 3 and up 8.
Offsets default to [0,0]. Pixel-center measurements need rounding explicit in
the annotation. Do not infer an unknown offset from the observed drift.

```sh
python scripts/spritesheet_stabilizer.py register \
  --input transparent.png --grid 2x1 --landmarks poses.json \
  --output registered.png --json-out registered.json \
  --godot-tres registered.tres --gif-out preview.gif
```

The operator makes an even-sized common canvas centered on a single integer origin.
Optional fixed `--cell-size WxH` must be even and large enough; undersized
cells, missing/empty frames and non-integral anchors fail rather than rescale,
clamp or silently drop frames. Background removal is intentionally separate.
Every pixel with alpha > 0 is copied bit for bit, including low-alpha pixels;
RGB of fully transparent pixels outside the retained region is not guaranteed.
The manifest records source anchor, desired offset, target anchor and exact
translation; check the pixels independently, not just those numbers.

Place the PNG and TRES at the project root (the exporter references res://file.png).
With Godot AnimatedSprite2D centered=true and offset=Vector2.ZERO, the common
origin is at the node's position; Unity/Phaser use pivot (0.5,0.5). Use nearest
filtering for pixel art, not for every style. Check timing and contact in the
actual scene. The GIF is a convenient preview, not lossless evidence; verify
PNG atlas crops and actual engine playback. A fixed origin alone is not quality
certification or automatic mocap.
