#!/usr/bin/env python3
"""
AI Sprite Sheet Stabilizer

Fixes jittery, misaligned AI-generated sprite sheets:
1. Slices uniform grids (--grid COLSxROWS) or irregular gap-separated frames.
2. Border-seeded BFS flood-fill background removal + green/backdrop spill suppression
   (preserves interior pixels matching the backdrop color, e.g. green armor/leaves).
3. Optional uniform height normalization + integer-pixel foot-baseline locking (Y=94%)
   or preserve-vertical alignment for jump animations.
4. Exports packed uniform PNG sprite sheet, animated preview GIF, Godot 4 SpriteFrames
   (.tres), and Unity/Phaser JSON atlas metadata.
"""

import argparse
import collections
import json
import os
import tempfile
import numpy as np
from PIL import Image


def _estimate_border_bg(rgba: np.ndarray) -> np.ndarray:
    """Estimate exterior background RGB color from the 4 corners and border midpoints."""
    h, w, _ = rgba.shape
    pts = [
        rgba[0, 0, :3],
        rgba[0, w - 1, :3],
        rgba[h - 1, 0, :3],
        rgba[h - 1, w - 1, :3],
        rgba[0, w // 2, :3],
        rgba[h - 1, w // 2, :3],
        rgba[h // 2, 0, :3],
        rgba[h // 2, w - 1, :3],
    ]
    return np.median(np.array(pts, dtype=np.float64), axis=0)


def remove_bg_border_bfs(rgba: np.ndarray, tolerance: int = 32, despill: bool = True) -> np.ndarray:
    """
    Remove exterior background using 4-connected BFS seeded strictly from image borders,
    leaving interior colors (even if identical to backdrop) untouched.
    """
    out = rgba.copy()
    h, w, _ = out.shape
    bg_rgb = _estimate_border_bg(out)
    tol_sq = float(tolerance * tolerance * 3)

    visited = np.zeros((h, w), dtype=bool)
    queue: collections.deque[tuple[int, int]] = collections.deque()

    rgb_f = out[:, :, :3].astype(np.float64)
    diff = rgb_f - bg_rgb[None, None, :]
    dist_sq = np.sum(diff * diff, axis=2)
    is_bg_cand = (out[:, :, 3] < 128) | (dist_sq <= tol_sq)

    for x in range(w):
        for y in (0, h - 1):
            if is_bg_cand[y, x] and not visited[y, x]:
                visited[y, x] = True
                queue.append((y, x))
    for y in range(h):
        for x in (0, w - 1):
            if is_bg_cand[y, x] and not visited[y, x]:
                visited[y, x] = True
                queue.append((y, x))

    while queue:
        cy, cx = queue.popleft()
        out[cy, cx] = [0, 0, 0, 0]
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and is_bg_cand[ny, nx]:
                visited[ny, nx] = True
                queue.append((ny, nx))

    if despill:
        # Suppress backdrop color bleed strictly on 1px silhouette rim adjacent to transparent pixels
        opaque = out[:, :, 3] >= 128
        trans = ~opaque
        adj = np.zeros_like(opaque)
        adj[1:, :] |= trans[:-1, :]
        adj[:-1, :] |= trans[1:, :]
        adj[:, 1:] |= trans[:, :-1]
        adj[:, :-1] |= trans[:, 1:]
        rim = opaque & adj

        # Detect if backdrop is green-dominant (classic green screen)
        if bg_rgb[1] > bg_rgb[0] + 25 and bg_rgb[1] > bg_rgb[2] + 25:
            r = out[:, :, 0].astype(np.int32)
            g = out[:, :, 1].astype(np.int32)
            b = out[:, :, 2].astype(np.int32)
            max_rb = np.maximum(r, b)
            spill = rim & (g > max_rb + 12)
            out[:, :, 1] = np.where(spill, np.clip(max_rb + 6, 0, 255), out[:, :, 1]).astype(np.uint8)

    return out


def _tight_bbox(rgba: np.ndarray, alpha_thresh: int = 16) -> tuple[int, int, int, int] | None:
    """Return (x0, y0, x1, y1) exclusive bounding box of opaque pixels, or None if empty."""
    ys, xs = np.where(rgba[:, :, 3] >= alpha_thresh)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _slice_uniform_grid(rgba: np.ndarray, cols: int, rows: int) -> list[np.ndarray]:
    h, w, _ = rgba.shape
    x_edges = np.linspace(0, w, cols + 1, dtype=int)
    y_edges = np.linspace(0, h, rows + 1, dtype=int)
    frames = []
    for r in range(rows):
        for c in range(cols):
            frames.append(rgba[y_edges[r] : y_edges[r + 1], x_edges[c] : x_edges[c + 1]].copy())
    return frames


def _slice_auto_gaps(rgba: np.ndarray, min_gap: int = 2) -> list[np.ndarray]:
    """Slice frames automatically by finding empty transparent row bands then column bands."""
    alpha = rgba[:, :, 3] >= 16
    row_has = np.any(alpha, axis=1)

    def find_spans(mask: np.ndarray) -> list[tuple[int, int]]:
        spans = []
        in_span = False
        start = 0
        gap = 0
        for i, v in enumerate(mask):
            if v:
                if not in_span:
                    start = i
                    in_span = True
                gap = 0
            elif in_span:
                gap += 1
                if gap >= min_gap:
                    spans.append((start, i - gap + 1))
                    in_span = False
        if in_span:
            spans.append((start, len(mask)))
        return spans

    frames = []
    for y0, y1 in find_spans(row_has):
        band = rgba[y0:y1, :]
        col_has = np.any(band[:, :, 3] >= 16, axis=0)
        for x0, x1 in find_spans(col_has):
            frames.append(band[:, x0:x1].copy())
    return frames


def stabilize_spritesheet(
    img: Image.Image,
    grid: tuple[int, int] | None = None,
    remove_bg: bool = True,
    bg_tolerance: int = 32,
    despill: bool = True,
    anchor: str = "bottom-center",
    baseline_ratio: float = 0.94,
    normalize_height: bool = False,
    cell_size: tuple[int, int] | None = None,
    padding: int = 8,
    pixel_art: bool = False,
    out_cols: int | None = None,
) -> tuple[Image.Image, list[Image.Image], dict]:
    """
    Full stabilization pipeline returning (packed_sheet_img, frame_imgs, metadata).
    """
    rgba = np.array(img.convert("RGBA"), dtype=np.uint8)

    if grid is not None:
        raw_frames = _slice_uniform_grid(rgba, grid[0], grid[1])
        if remove_bg:
            raw_frames = [remove_bg_border_bfs(f, tolerance=bg_tolerance, despill=despill) for f in raw_frames]
    else:
        if remove_bg:
            rgba = remove_bg_border_bfs(rgba, tolerance=bg_tolerance, despill=despill)
        raw_frames = _slice_auto_gaps(rgba)

    # Extract tight subjects while tracking original vertical offsets (for preserve-vertical)
    subjects = []
    for f in raw_frames:
        bb = _tight_bbox(f)
        if bb is None:
            continue
        x0, y0, x1, y1 = bb
        crop = f[y0:y1, x0:x1]
        subjects.append({
            "crop": crop,
            "w": x1 - x0,
            "h": y1 - y0,
            "orig_y0": y0,
            "orig_y1": y1,
            "orig_cell_h": f.shape[0],
        })

    if not subjects:
        raise ValueError("No non-empty sprite frames found after slicing/background removal.")

    # Optional uniform height normalization (fixes AI scale drift between frames)
    if normalize_height:
        target_h = int(round(float(np.median([s["h"] for s in subjects]))))
        resample = Image.Resampling.NEAREST if pixel_art else Image.Resampling.LANCZOS
        for s in subjects:
            if s["h"] > 0 and s["h"] != target_h:
                scale = target_h / float(s["h"])
                new_w = max(1, int(round(s["w"] * scale)))
                pil_c = Image.fromarray(s["crop"], mode="RGBA").resize((new_w, target_h), resample=resample)
                s["crop"] = np.array(pil_c, dtype=np.uint8)
                s["w"], s["h"] = new_w, target_h

    if padding < 0 or not 0 < baseline_ratio <= 1:
        raise ValueError("padding must be non-negative and baseline_ratio in (0, 1].")
    if anchor not in ("bottom-center", "center", "preserve-vertical"):
        raise ValueError(f"Unsupported anchor mode: {anchor}")

    max_w = max(s["w"] for s in subjects)
    # The lowest original foot position is the ground reference. Include the
    # entire motion envelope (not just the tallest cropped frame) when fitting.
    ground = max(s["orig_y1"] for s in subjects)
    for s in subjects:
        s["lift"] = ground - s["orig_y1"] if anchor == "preserve-vertical" else 0
    extent_h = max(s["h"] + s["lift"] for s in subjects)

    if cell_size is not None:
        cw, ch = cell_size
    else:
        cw = max_w + padding * 2
        ch = extent_h + padding * 2
        if anchor != "center":
            ch = max(ch, int(np.ceil((extent_h + padding) / baseline_ratio)))

    if cw <= 2 * padding or ch <= 2 * padding:
        raise ValueError("Cell dimensions must leave a positive area inside padding.")
    baseline_y = (
        ch // 2 if anchor == "center"
        else min(ch - padding, max(padding + 1, int(round(ch * baseline_ratio))))
    )
    available_h = ch - 2 * padding if anchor == "center" else baseline_y - padding
    # One scale for the whole animation, including its original vertical
    # offsets. Independent per-frame resizing causes both scale and motion jitter.
    scale = min(1.0, (cw - 2 * padding) / max_w, available_h / extent_h)
    resample = Image.Resampling.NEAREST if pixel_art else Image.Resampling.LANCZOS
    aligned_frames: list[Image.Image] = []

    for s in subjects:
        canvas = np.zeros((ch, cw, 4), dtype=np.uint8)
        crop = s["crop"]
        sw = max(1, int(round(s["w"] * scale)))
        lift = int(round(s["lift"] * scale))
        # Round the two boundaries in the same coordinate system so their
        # combined displacement and height never exceed the fitted envelope.
        top = int(round((s["h"] + s["lift"]) * scale))
        sh = max(1, top - lift)
        if (sw, sh) != (s["w"], s["h"]):
            crop = np.array(Image.fromarray(crop).resize((sw, sh), resample=resample), dtype=np.uint8)

        px = (cw - sw) // 2
        if anchor == "center":
            py = (ch - sh) // 2
        else:
            py = baseline_y - lift - sh
        # A subpixel-size frame may round to zero height. Keep one pixel
        # inside the padded cell without clipping a visible frame.
        py = max(padding, py)
        canvas[py : py + sh, px : px + sw] = crop
        aligned_frames.append(Image.fromarray(canvas))

    n = len(aligned_frames)
    cols = out_cols if out_cols is not None else (grid[0] if grid is not None else n)
    cols = max(1, min(cols, n))
    rows = (n + cols - 1) // cols

    sheet = Image.new("RGBA", (cols * cw, rows * ch), (0, 0, 0, 0))
    frame_records = []
    for i, fr in enumerate(aligned_frames):
        r, c = divmod(i, cols)
        sheet.paste(fr, (c * cw, r * ch))
        frame_records.append({
            "index": i,
            "x": c * cw,
            "y": r * ch,
            "w": cw,
            "h": ch,
            "pivot": [0.5, baseline_y / ch if anchor != "center" else 0.5],
        })

    meta = {
        "frame_count": n,
        "columns": cols,
        "rows": rows,
        "cell_size": [cw, ch],
        "sheet_size": [cols * cw, rows * ch],
        "anchor": anchor,
        "baseline_y": baseline_y,
        "scale": scale,
        "frames": frame_records,
    }
    return sheet, aligned_frames, meta


def register_spritesheet(
    img: Image.Image,
    grid: tuple[int, int],
    landmarks: list[dict],
    cell_size: tuple[int, int] | None = None,
    padding: int = 4,
    out_cols: int | None = None,
) -> tuple[Image.Image, list[Image.Image], dict]:
    """Translate each already transparent frame using independent integer landmarks.

    Coordinates are pixel-edge units in the source cell (not tight crop).
    The target is the shared cell center plus the authored per-frame offset.
    RGBA of every nonzero-alpha pixel is copied without resampling.
    """
    def pair(value, label):
        if (not isinstance(value, (list, tuple)) or len(value) != 2
                or any(type(v) is not int for v in value)):
            raise ValueError(f"{label} must contain two integers.")
        return tuple(value)

    cols, rows = pair(grid, "grid")
    if min(cols, rows) < 1 or img.width % cols or img.height % rows:
        raise ValueError("Registration requires a positive grid with equal-sized source cells.")
    if type(padding) is not int or padding < 0:
        raise ValueError("padding must be a non-negative integer.")
    if out_cols is not None and (type(out_cols) is not int or out_cols < 1):
        raise ValueError("out_cols must be a positive integer.")
    if not isinstance(landmarks, list) or len(landmarks) != cols * rows:
        raise ValueError("Exactly one ordered landmark record is required per cell.")

    raw = _slice_uniform_grid(np.array(img.convert("RGBA")), cols, rows)
    parts = []
    need_x = need_y = 0
    for i, (frame, rec) in enumerate(zip(raw, landmarks)):
        if not isinstance(rec, dict) or type(rec.get("index")) is not int or rec["index"] != i:
            raise ValueError(f"Landmark record {i}: index missing or out of order.")
        ax, ay = pair(rec.get("source_anchor"), "source_anchor")
        dx, dy = pair(rec.get("offset", [0, 0]), "offset")
        h, w = frame.shape[:2]
        if not (0 <= ax <= w and 0 <= ay <= h):
            raise ValueError(f"Frame {i}: anchor outside source cell.")
        # Alpha=1 is still visible; do not use a threshold of 16 for cropping.
        bb = _tight_bbox(frame, alpha_thresh=1)
        if not bb:
            raise ValueError(f"Frame {i}: empty source cell; fix the grid or source.")
        x0, y0, x1, y1 = bb
        lx, ly = dx - ax + x0, dy - ay + y0
        rx, ry = lx + x1 - x0, ly + y1 - y0
        need_x = max(need_x, abs(lx), abs(rx), abs(dx))
        need_y = max(need_y, abs(ly), abs(ry), abs(dy))
        parts.append((frame[y0:y1, x0:x1].copy(), (lx, ly),
                      (ax, ay), (dx, dy), bb))

    # An even cell gives exact integer center in Godot's centered sprite.
    min_w, min_h = 2 * (need_x + padding), 2 * (need_y + padding)
    if cell_size is None:
        cw, ch = max(2, min_w), max(2, min_h)
    else:
        cw, ch = pair(cell_size, "cell_size")
        if cw % 2 or ch % 2 or cw < max(2, min_w) or ch < max(2, min_h):
            raise ValueError(f"Cell must be even and at least {max(2,min_w)}x{max(2,min_h)}; no scaling or clipping.")
    cx, cy = cw // 2, ch // 2
    n = len(parts)
    out_cols = min(out_cols or cols, n)
    out_rows = (n + out_cols - 1) // out_cols
    sheet = Image.new("RGBA", (cw * out_cols, ch * out_rows))
    frames, records = [], []
    for i, (crop, (lx, ly), (ax, ay), (dx, dy), bb) in enumerate(parts):
        x, y = cx + lx, cy + ly
        h, w = crop.shape[:2]
        canvas = np.zeros((ch, cw, 4), dtype=np.uint8)
        canvas[y:y+h, x:x+w] = crop
        fr = Image.fromarray(canvas)
        frames.append(fr)
        r, c = divmod(i, out_cols)
        sheet.paste(fr, (c*cw, r*ch))
        records.append({
            "index": i, "x": c*cw, "y": r*ch, "w": cw, "h": ch,
            "pivot": [0.5, 0.5], "source_anchor": [ax, ay],
            "offset": [dx, dy], "target_anchor": [cx+dx, cy+dy],
            "translation": [cx+dx-ax, cy+dy-ay],
            "source_visible_bbox": list(bb),
        })
    return sheet, frames, {
        "frame_count": n, "columns": out_cols, "rows": out_rows,
        "cell_size": [cw, ch], "sheet_size": list(sheet.size),
        "anchor": "landmarks", "origin": [cx, cy], "scale": 1.0,
        "frames": records,
    }


def write_godot_tres(tres_path: str, sheet_png_name: str, meta: dict, anim_name: str = "default", fps: float = 8.0) -> None:
    """Export a native Godot 4 SpriteFrames .tres resource referencing sheet_png_name."""
    lines = [
        f'[gd_resource type="SpriteFrames" load_steps={meta["frame_count"] + 2} format=3]',
        "",
        f'[ext_resource type="Texture2D" path="res://{sheet_png_name}" id="1_sheet"]',
        "",
    ]
    sub_ids = []
    for fr in meta["frames"]:
        sid = f'AtlasTexture_{fr["index"]}'
        sub_ids.append(sid)
        lines.extend([
            f'[sub_resource type="AtlasTexture" id="{sid}"]',
            'atlas = ExtResource("1_sheet")',
            f'region = Rect2({fr["x"]}, {fr["y"]}, {fr["w"]}, {fr["h"]})',
            "",
        ])

    frame_entries = ", ".join(
        f'{{"duration": 1.0, "texture": SubResource("{sid}")}}' for sid in sub_ids
    )
    lines.extend([
        "[resource]",
        "animations = [{",
        f'"frames": [{frame_entries}],',
        '"loop": true,',
        f'"name": &"{anim_name}",',
        f'"speed": {fps:.1f}',
        "}]",
        "",
    ])
    with open(tres_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def save_preview_gif(frames: list[Image.Image], gif_path: str, fps: float = 8.0) -> None:
    duration_ms = max(20, int(round(1000.0 / max(fps, 0.5))))
    frames[0].save(
        gif_path,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
        disposal=2,
    )


def _parse_pair(text: str | None) -> tuple[int, int] | None:
    if not text:
        return None
    parts = text.lower().split("x")
    if len(parts) != 2:
        raise ValueError(f"Expected WxH (e.g. 4x2), got '{text}'")
    return int(parts[0]), int(parts[1])


def self_test() -> None:
    """Verify BFS chroma-key (keeping green armor), scale normalization, foot locking, GIF & Godot .tres."""
    rng = np.random.default_rng(11)
    # Create a messy 4x1 sprite sheet (256x64) on noisy green screen
    sheet = np.zeros((64, 256, 4), dtype=np.uint8)
    sheet[:, :, :3] = np.clip([30, 210, 40] + rng.integers(-6, 7, size=(64, 256, 3)), 0, 255)
    sheet[:, :, 3] = 255

    # Draw 4 misaligned characters with varying heights & vertical float offsets
    # Each has a dark outline + INTERIOR GREEN TUNIC (tests BFS doesn't punch holes!)
    specs = [
        (0, 10, 6, 20, 32),   # Frame 0: floating high, shifted left
        (64, 26, 18, 18, 28), # Frame 1: smaller, shifted right
        (128, 16, 12, 22, 34),# Frame 2: taller
        (192, 20, 24, 20, 32),# Frame 3: low baseline
    ]
    for gx, ox, oy, bw, bh in specs:
        # Dark outline
        sheet[oy : oy + bh, gx + ox : gx + ox + bw] = [30, 30, 45, 255]
        # Interior green armor (identical to green screen!)
        sheet[oy + 4 : oy + bh - 4, gx + ox + 4 : gx + ox + bw - 4] = [30, 210, 40, 255]

    out_sheet, frames, meta = stabilize_spritesheet(
        Image.fromarray(sheet, mode="RGBA"),
        grid=(4, 1),
        remove_bg=True,
        bg_tolerance=32,
        anchor="bottom-center",
        baseline_ratio=0.94,
        normalize_height=True,
        pixel_art=True,
    )
    assert meta["frame_count"] == 4, f"Expected 4 frames, got {meta}"

    bottoms = []
    centers = []
    for fr in frames:
        arr = np.array(fr)
        # Outer corner must be transparent
        assert arr[0, 0, 3] == 0, "Background corner not removed!"
        bb = _tight_bbox(arr)
        assert bb is not None
        x0, y0, x1, y1 = bb
        bottoms.append(y1)
        centers.append((x0 + x1) / 2.0)
        # Interior green armor center pixel must remain 100% opaque!
        cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
        assert arr[cy, cx, 3] == 255, "BFS erroneously punched a hole in interior green armor!"

    assert max(bottoms) - min(bottoms) <= 1, f"Foot baseline jittered: {bottoms}"
    assert max(centers) - min(centers) <= 1.0, f"Horizontal center drifted: {centers}"

    # Fixed cells must reserve the entire jump envelope and keep the
    # reported baseline tied to the actual lowest foot, not a clamped edge.
    jump = np.zeros((96, 3 * 64, 4), dtype=np.uint8)
    for i, y in enumerate((35, 5, 35)):
        jump[y:y + 55, i * 64 + 12:i * 64 + 52] = [220, 40, 80, 255]
    for fixed in (None, (48, 64)):
        for mode in ("bottom-center", "preserve-vertical"):
            _, aligned, info = stabilize_spritesheet(
                Image.fromarray(jump), grid=(3, 1), remove_bg=False,
                anchor=mode, cell_size=fixed, padding=4, pixel_art=True,
            )
            bounds = [_tight_bbox(np.array(frame)) for frame in aligned]
            assert all(b[0] >= 4 and b[1] >= 4 and
                       b[2] <= info["cell_size"][0] - 4 and
                       b[3] <= info["cell_size"][1] - 4 for b in bounds)
            assert bounds[0][3] == bounds[2][3] == info["baseline_y"]
            expected_lift = round(30 * info["scale"]) if mode == "preserve-vertical" else 0
            assert bounds[0][3] - bounds[1][3] == expected_lift
            assert info["frames"][0]["pivot"][1] == info["baseline_y"] / info["cell_size"][1]

    # Independent torso reference: silhouette width and extremities change,
    # while intended body offset is explicitly authored. Preserve faint alpha.
    raw = np.zeros((48, 128, 4), dtype=np.uint8)
    raw[12:30, 20:32] = [30, 90, 190, 255]
    raw[12:30, 64+16:64+28] = [30, 90, 190, 255]
    raw[15:18, 32:52] = [200, 50, 70, 255]
    raw[30:41, 64+20:64+24] = [200, 50, 70, 255]
    raw[10, 19] = [1, 2, 3, 1]
    landmarks = [
        {"index": 0, "source_anchor": [26, 21], "offset": [0, 0]},
        {"index": 1, "source_anchor": [22, 21], "offset": [3, -7]},
    ]
    _, registered, evidence = register_spritesheet(Image.fromarray(raw), (2, 1), landmarks)
    cx, cy = evidence["origin"]
    for i, f in enumerate(registered):
        expected = np.zeros_like(np.array(f))
        src = raw[:, 64*i:64*(i+1)]
        yy, xx = np.where(src[...,3] > 0)
        ax, ay = landmarks[i]["source_anchor"]
        dx, dy = landmarks[i]["offset"]
        expected[yy+cy+dy-ay, xx+cx+dx-ax] = src[yy, xx]
        actual = np.array(f)
        assert np.array_equal(actual[...,3], expected[...,3])
        assert np.array_equal(actual[expected[...,3]>0], expected[expected[...,3]>0])
    # A spatially independent marker (torso color) checks intended motion.
    centers = []
    for f in registered:
        arr = np.array(f)
        yy, xx = np.where(np.all(arr == [30, 90, 190, 255], axis=2))
        centers.append([float(xx.mean()), float(yy.mean())])
    assert np.allclose(np.subtract(centers[1], centers[0]), [3, -7])
    for bad in (landmarks[:1], landmarks[::-1],
                [landmarks[0], {**landmarks[1], "source_anchor": [1.5, 21]}]):
        try:
            register_spritesheet(Image.fromarray(raw), (2, 1), bad)
        except ValueError:
            pass
        else:
            raise AssertionError("Bad landmarks silently accepted")
    for kwargs in ({"cell_size": (8, 8)}, {"cell_size": (101, 100)}, {"grid": (3, 1)}):
        try:
            register_spritesheet(Image.fromarray(raw), kwargs.pop("grid", (2, 1)), landmarks, **kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError("Unsafe cell or grid accepted")
    empty = raw.copy()
    empty[:, 64:] = 0
    try:
        register_spritesheet(Image.fromarray(empty), (2, 1), landmarks)
    except ValueError:
        pass
    else:
        raise AssertionError("Empty cell silently dropped")

    with tempfile.TemporaryDirectory() as tmp:
        png_p = os.path.join(tmp, "walk_clean.png")
        gif_p = os.path.join(tmp, "walk.gif")
        tres_p = os.path.join(tmp, "walk.tres")
        json_p = os.path.join(tmp, "walk.json")
        out_sheet.save(png_p)
        save_preview_gif(frames, gif_p, fps=8.0)
        write_godot_tres(tres_p, "walk_clean.png", meta, anim_name="walk", fps=8.0)
        with open(json_p, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        assert os.path.getsize(gif_p) > 0 and os.path.getsize(tres_p) > 0

    print(
        "SELF-TEST PASSED",
        json.dumps({"frames": meta["frame_count"], "cell_size": meta["cell_size"], "foot_bottoms": bottoms}),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="AI Sprite Sheet Stabilizer & Engine Exporter")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("stabilize", help="Slice, remove bg, stabilize, and export sprite sheet")
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--grid", default=None, help="Uniform input grid COLSxROWS (e.g. 4x2); omit for auto-slice")
    p.add_argument("--remove-bg", action="store_true")
    p.add_argument("--bg-tolerance", type=int, default=32)
    p.add_argument("--no-despill", action="store_true")
    p.add_argument("--anchor", choices=["bottom-center", "center", "preserve-vertical"], default="bottom-center")
    p.add_argument("--baseline-ratio", type=float, default=0.94)
    p.add_argument("--normalize-height", action="store_true")
    p.add_argument("--cell-size", default=None, help="Fixed output cell WxH (e.g. 128x128)")
    p.add_argument("--padding", type=int, default=8)
    p.add_argument("--pixel-art", action="store_true")
    p.add_argument("--out-cols", type=int, default=None)
    p.add_argument("--gif-out", default=None)
    p.add_argument("--godot-tres", default=None)
    p.add_argument("--json-out", default=None)
    p.add_argument("--anim-name", default="default")
    p.add_argument("--fps", type=float, default=8.0)

    r = sub.add_parser("register", help="Losslessly align transparent grid frames to independently supplied landmarks")
    r.add_argument("--input", required=True)
    r.add_argument("--output", required=True)
    r.add_argument("--grid", required=True)
    r.add_argument("--landmarks", required=True, help="JSON list of source_anchor/offset records in grid order")
    r.add_argument("--cell-size", default=None)
    r.add_argument("--padding", type=int, default=4)
    r.add_argument("--out-cols", type=int, default=None)
    r.add_argument("--gif-out", default=None)
    r.add_argument("--godot-tres", default=None)
    r.add_argument("--json-out", required=True)
    r.add_argument("--anim-name", default="default")
    r.add_argument("--fps", type=float, default=8.0)

    sub.add_parser("self-test", help="Run built-in verification test")

    args = parser.parse_args()
    if args.cmd == "self-test":
        self_test()
        return

    img = Image.open(args.input)
    if args.cmd == "register":
        if "A" not in img.getbands() and "transparency" not in img.info:
            parser.error("register requires transparency; remove background separately and inspect it.")
        with open(args.landmarks, encoding="utf-8") as f:
            landmarks = json.load(f)
        sheet, frames, meta = register_spritesheet(
            img, _parse_pair(args.grid), landmarks,
            cell_size=_parse_pair(args.cell_size), padding=args.padding,
            out_cols=args.out_cols,
        )
    else:
        sheet, frames, meta = stabilize_spritesheet(
            img,
            grid=_parse_pair(args.grid),
            remove_bg=args.remove_bg,
            bg_tolerance=args.bg_tolerance,
            despill=not args.no_despill,
            anchor=args.anchor,
            baseline_ratio=args.baseline_ratio,
            normalize_height=args.normalize_height,
            cell_size=_parse_pair(args.cell_size),
            padding=args.padding,
            pixel_art=args.pixel_art,
            out_cols=args.out_cols,
        )
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    sheet.save(args.output)

    if args.gif_out:
        save_preview_gif(frames, args.gif_out, fps=args.fps)
    if args.godot_tres:
        write_godot_tres(args.godot_tres, os.path.basename(args.output), meta, anim_name=args.anim_name, fps=args.fps)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
