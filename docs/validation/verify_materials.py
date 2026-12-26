#!/usr/bin/env python3
"""Compare a source GLB with a direct-optimized GLB (same source topology)."""
import argparse
import io
import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image

DTYPES = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def load(path):
    with Path(path).open("rb") as f:
        magic, version, _ = struct.unpack("<4sII", f.read(12))
        assert (magic, version) == (b"glTF", 2)
        n, kind = struct.unpack("<I4s", f.read(8))
        assert kind == b"JSON"
        doc = json.loads(f.read(n))
        n, kind = struct.unpack("<I4s", f.read(8))
        assert kind == b"BIN\0"
        blob = f.read(n)
    views = [blob[v.get("byteOffset", 0):v.get("byteOffset", 0)+v["byteLength"]] for v in doc["bufferViews"]]
    return doc, views


def accessor(doc, views, i):
    x = doc["accessors"][i]
    v = doc["bufferViews"][x["bufferView"]]
    dt = np.dtype(DTYPES[x["componentType"]])
    n = WIDTH[x["type"]]
    return np.ndarray((x["count"], n), dtype=dt, buffer=views[x["bufferView"]],
                      offset=x.get("byteOffset", 0),
                      strides=(v.get("byteStride", n*dt.itemsize), dt.itemsize)).copy()


def triangles(doc, views, p):
    idx = accessor(doc, views, p["indices"]).reshape(-1, 3)
    # Preserve attribute raw bytes (never coerce integer JOINTS etc into floats).
    arrays = [np.ascontiguousarray(accessor(doc, views, p["attributes"][key])[idx])
              for key in sorted(p["attributes"])]
    packed = np.hstack([a.view(np.uint8).reshape(len(idx), -1) for a in arrays])
    return sorted(bytes(row) for row in packed)


def verify(original, optimized, cap):
    a, av = load(original)
    b, bv = load(optimized)
    for key in ("materials", "textures", "samplers", "nodes", "scenes"):
        assert a.get(key) == b.get(key), f"{key} changed"
    assert len(a["images"]) == len(b["images"])
    for x, y in zip(a["images"], b["images"]):
        src, dst = av[x["bufferView"]], bv[y["bufferView"]]
        with Image.open(io.BytesIO(src)) as im:
            if max(im.size) <= cap:
                assert src == dst, "Original image bytes changed without resizing"
            else:
                factor = cap/max(im.size)
                dim = tuple(max(1, round(size*factor)) for size in im.size)
                expected = (im.convert("RGBA") if im.mode == "P" else im).resize(dim, Image.Resampling.LANCZOS)
                with Image.open(io.BytesIO(dst)) as out:
                    assert np.array_equal(np.array(expected), np.array(out)), "Resized channel data differs"
    assert len(a["meshes"]) == len(b["meshes"])
    for am, bm in zip(a["meshes"], b["meshes"]):
        assert len(am["primitives"]) == len(bm["primitives"])
        for x, y in zip(am["primitives"], bm["primitives"]):
            assert sorted(x["attributes"]) == sorted(y["attributes"])
            assert x.get("material") == y.get("material")
            assert triangles(a, av, x) == triangles(b, bv, y), "Triangle attribute values or winding changed"
    print(f"PASS material JSON, {len(a['images'])} images and every triangle attribute preserved (cap={cap})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("optimized", type=Path)
    parser.add_argument("--cap", type=int, required=True)
    args = parser.parse_args()
    verify(args.original, args.optimized, args.cap)
