"""Reproduce the explicit-registration test on two pinned CC0 Kenney sprites."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "stabilizer", ROOT / "skills/ai-spritesheet-stabilizer/scripts/spritesheet_stabilizer.py"
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def center(mask):
    yy, xx = np.where(mask)
    assert len(xx)
    return np.array([xx.mean() + 0.5, yy.mean() + 0.5])


def red_center(a):
    r, g, b, alpha = np.moveaxis(a.astype(np.int32), -1, 0)
    return center((alpha == 255) & (r > 150) & (r > g + 70) & (r > b + 70))


def highlight(a):
    r, g, b, alpha = np.moveaxis(a, -1, 0)
    return center((alpha == 255) & (r >= 248) & (g >= 248) & (b >= 248))


def main(fixture_dir, out):
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ROOT / "docs/validation/fixtures.json").read_text())
    source = []
    for suffix in ("enemyFlyingAlt_1.png", "enemyFlyingAlt_2.png"):
        rec = next(r for r in manifest["assets"] if r["path"].endswith(suffix))
        path = fixture_dir / suffix
        assert hashlib.sha256(path.read_bytes()).hexdigest() == rec["sha256"]
        source.append(np.array(Image.open(path).convert("RGBA")))

    # Deliberately inconsistent source cell positions, with two real poses
    # and independently authored hover and displacement phases.
    cell = 224
    offsets = [[0, 0], [0, 0], [12, -8], [-8, 5]]
    origins = [(9, 20), (27, 6), (43, 5), (13, 10)]
    raw = np.zeros((cell, 4*cell, 4), dtype=np.uint8)
    records = []
    for i, (ox, oy) in enumerate(origins):
        a = source[i % 2]
        h, w = a.shape[:2]
        raw[oy:oy+h, i*cell+ox:i*cell+ox+w] = a
        # Red eye disc is a semantic region, independent of the wing silhouette.
        landmark = np.rint(red_center(a) + [ox, oy]).astype(int).tolist()
        records.append({"index": i, "source_anchor": landmark, "offset": offsets[i]})

    raw_img = Image.fromarray(raw)
    raw_img.save(out / "raw.png")
    (out / "landmarks.json").write_text(json.dumps(records, indent=2))
    _, legacy, _ = mod.stabilize_spritesheet(
        raw_img, grid=(4, 1), remove_bg=False, anchor="center",
        cell_size=(240, 240), padding=4,
    )
    atlas, registered, meta = mod.register_spritesheet(
        raw_img, (4, 1), records, cell_size=(240, 240)
    )
    atlas.save(out / "registered.png")
    mod.write_godot_tres(str(out / "registered.tres"), "registered.png", meta, fps=5)
    (out / "registered.json").write_text(json.dumps(meta, indent=2))
    # Use a different feature (white highlight) as an independent check.
    # Preserve both original art and explicitly authored motion, rather than
    # checking the same red anchor that was used to build the transform.
    expected, old, new = [], [], []
    png_roundtrip = np.array(Image.open(out / "registered.png"))
    for i, rec in enumerate(records):
        src = raw[:, i*cell:(i+1)*cell]
        shift = np.array([120, 120]) + rec["offset"] - np.array(rec["source_anchor"])
        want = highlight(src) + shift
        expected.append(want.tolist())
        old.append(highlight(np.array(legacy[i])).tolist())
        new.append(highlight(np.array(registered[i])).tolist())
        yy, xx = np.where(src[...,3] > 0)
        b = png_roundtrip[:, i*240:(i+1)*240]
        assert np.count_nonzero(b[...,3]) == len(xx)
        assert np.array_equal(src[yy, xx], b[yy+shift[1], xx+shift[0]])
        assert np.array_equal(b, np.array(registered[i]))
        legacy[i].save(out / f"legacy-{i}.png")
        registered[i].save(out / f"registered-{i}.png")
    old_err = np.linalg.norm(np.array(old)-expected, axis=1)
    new_err = np.linalg.norm(np.array(new)-expected, axis=1)
    assert max(old_err) > 10 and max(new_err) < 1e-9
    # Recover existing repository showcase animation placement from artificially
    # shifted cells. Preserve its pose motion; don't "correct" it from a bbox.
    gif = ROOT / "docs/showcase/03_spritesheet_stabilized.gif"
    assert hashlib.sha256(gif.read_bytes()).hexdigest() == "aeb6e78dc01d556dd8b53a37b74c6398f7a3ebd93646bdcf42da29f3d7e1d785"
    knight = Image.open(gif)
    assert knight.n_frames == 4
    cells = np.zeros((128, 4 * 128, 4), dtype=np.uint8)
    annotated = []
    originals = []
    # Visor edge landmarks marked by inspecting enlarged original cells.
    # Here the original clip itself defines intended offsets relative to its
    # 66x86 center: preserve the one-pixel visor bob instead of flattening it.
    visor = [(36, 27), (36, 28), (36, 27), (36, 28)]
    for i, ((x, y), (ox, oy)) in enumerate(zip(visor, [(8, 10), (22, 4), (12, 21), (36, 13)])):
        knight.seek(i)
        a = np.array(knight.convert("RGBA"))
        h, w = a.shape[:2]
        originals.append(a)
        cells[oy:oy+h, 128*i+ox:128*i+ox+w] = a
        annotated.append({"index": i, "source_anchor": [x+ox, y+oy],
                          "offset": [x-w//2, y-h//2]})
    _, kframes, kmeta = mod.register_spritesheet(Image.fromarray(cells), (4,1),
                                              annotated, cell_size=(80,100))
    for a, frame in zip(originals, kframes):
        b = np.array(frame)
        x, y = 40-a.shape[1]//2, 50-a.shape[0]//2
        yy, xx = np.where(a[...,3] > 0)
        assert np.count_nonzero(b[...,3]) == len(xx)
        assert np.array_equal(b[y+yy, x+xx], a[yy,xx])
    assert kmeta["origin"] == [40,50]

    result = {
        "fixture": "Kenney CC0 enemyFlyingAlt_1/2 (two actual poses, repeated)",
        "source_cell": cell, "output_cell": [240, 240],
        "expected_white_highlight": expected,
        "legacy_white_highlight": old,
        "registered_white_highlight": new,
        "legacy_error_px": old_err.tolist(),
        "registered_error_px": new_err.tolist(),
        "exact_nonzero_alpha_rgba_frames": 4,
        "showcase_knight_exact_pose_recovery_frames": 4,
        "scope": "synthetic input offsets + authored motion on real art; not final AI animation quality"
    }
    (out / "result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
