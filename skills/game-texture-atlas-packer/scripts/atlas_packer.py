#!/usr/bin/env python3
"""
Game Texture Atlas Packer (MaxRects BSSF + Trim + Edge Extrusion + Multi-Engine Export)

Packs a folder of RGBA PNG sprites into a GPU-ready texture atlas using Jukka Jylanki's
MaxRects Best-Short-Side-Fit (BSSF) bin packing algorithm with:
  - Transparent bounding-box trimming with exact spriteSourceSize / sourceSize preservation
  - 1-2px (configurable) edge pixel extrusion (edges + corners) to prevent bilinear/mipmap bleeding
  - Power-of-Two (POT) or tight auto-sizing
  - TexturePacker JSON Hash export (Phaser 3/4 & PixiJS v7/v8 compatible)
  - Optional Godot 4 AtlasTexture (.tres) export with region, margin, and filter_clip
  - Optional Unity SpriteSheet JSON export with bottom-left coordinates and trim-adjusted pivots
  - Lossless round-trip unpack verification and built-in self-test suite
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------

@dataclass
class Rect:
    x: int
    y: int
    w: int
    h: int

    @property
    def right(self) -> int:
        return self.x + self.w

    @property
    def bottom(self) -> int:
        return self.y + self.h

    def intersects(self, other: "Rect") -> bool:
        return not (
            self.x >= other.right
            or self.right <= other.x
            or self.y >= other.bottom
            or self.bottom <= other.y
        )

    def is_contained_in(self, other: "Rect") -> bool:
        return (
            self.x >= other.x
            and self.y >= other.y
            and self.right <= other.right
            and self.bottom <= other.bottom
        )


@dataclass
class SpriteInput:
    name: str
    stem: str
    orig_w: int
    orig_h: int
    trim_x: int
    trim_y: int
    trim_w: int
    trim_h: int
    trimmed: bool
    rgba: np.ndarray  # shape (trim_h, trim_w, 4), uint8


@dataclass
class PackedSprite:
    sprite: SpriteInput
    frame_x: int
    frame_y: int
    frame_w: int
    frame_h: int
    slot_x: int
    slot_y: int
    slot_w: int
    slot_h: int


# ---------------------------------------------------------------------------
# MaxRects Bin Packer (Jukka Jylanki, Best-Short-Side-Fit)
# ---------------------------------------------------------------------------

class MaxRectsBinPacker:
    """
    MaxRects 2D rectangular bin packer using Best-Short-Side-Fit (BSSF).
    Reference: Jukka Jylanki, "A Thousand Ways to Pack the Bin" / juj/RectangleBinPack.
    """

    def __init__(self, width: int, height: int) -> None:
        self.bin_width = width
        self.bin_height = height
        self.free_rects: List[Rect] = [Rect(0, 0, width, height)]
        self.used_rects: List[Rect] = []

    def insert_bssf(self, width: int, height: int) -> Optional[Rect]:
        best_node: Optional[Rect] = None
        best_short = sys.maxsize
        best_long = sys.maxsize

        for fr in self.free_rects:
            if fr.w >= width and fr.h >= height:
                leftover_h = abs(fr.w - width)
                leftover_v = abs(fr.h - height)
                short_side = min(leftover_h, leftover_v)
                long_side = max(leftover_h, leftover_v)

                if (
                    short_side < best_short
                    or (short_side == best_short and long_side < best_long)
                    or (
                        short_side == best_short
                        and long_side == best_long
                        and best_node is not None
                        and (fr.y < best_node.y or (fr.y == best_node.y and fr.x < best_node.x))
                    )
                ):
                    best_node = Rect(fr.x, fr.y, width, height)
                    best_short = short_side
                    best_long = long_side

        if best_node is None:
            return None

        self._place_rect(best_node)
        return best_node

    def _place_rect(self, node: Rect) -> None:
        new_free: List[Rect] = []
        for fr in self.free_rects:
            if not fr.intersects(node):
                new_free.append(fr)
                continue

            # Split horizontally (top / bottom)
            if node.x < fr.right and node.right > fr.x:
                if node.y > fr.y and node.y < fr.bottom:
                    new_free.append(Rect(fr.x, fr.y, fr.w, node.y - fr.y))
                if node.bottom < fr.bottom:
                    new_free.append(Rect(fr.x, node.bottom, fr.w, fr.bottom - node.bottom))

            # Split vertically (left / right)
            if node.y < fr.bottom and node.bottom > fr.y:
                if node.x > fr.x and node.x < fr.right:
                    new_free.append(Rect(fr.x, fr.y, node.x - fr.x, fr.h))
                if node.right < fr.right:
                    new_free.append(Rect(node.right, fr.y, fr.right - node.right, fr.h))

        self.free_rects = self._prune_free_list(new_free)
        self.used_rects.append(node)

    @staticmethod
    def _prune_free_list(rects: List[Rect]) -> List[Rect]:
        n = len(rects)
        keep = [True] * n
        for i in range(n):
            if not keep[i]:
                continue
            ri = rects[i]
            for j in range(i + 1, n):
                if not keep[j]:
                    continue
                rj = rects[j]
                if ri.is_contained_in(rj):
                    keep[i] = False
                    break
                if rj.is_contained_in(ri):
                    keep[j] = False
        return [rects[i] for i in range(n) if keep[i]]


# ---------------------------------------------------------------------------
# Image Trimming & Edge Extrusion
# ---------------------------------------------------------------------------

def trim_rgba(
    img: Image.Image,
    name: str,
    stem: str,
    allow_trim: bool = True,
    alpha_threshold: int = 0,
) -> SpriteInput:
    rgba_img = img.convert("RGBA")
    arr = np.asarray(rgba_img, dtype=np.uint8)
    orig_h, orig_w = arr.shape[:2]

    if not allow_trim:
        return SpriteInput(
            name=name,
            stem=stem,
            orig_w=orig_w,
            orig_h=orig_h,
            trim_x=0,
            trim_y=0,
            trim_w=orig_w,
            trim_h=orig_h,
            trimmed=False,
            rgba=arr.copy(),
        )

    alpha = arr[:, :, 3]
    ys, xs = np.nonzero(alpha > alpha_threshold)

    if len(xs) == 0:
        # Fully transparent sprite: retain a 1x1 transparent cell at (0, 0)
        return SpriteInput(
            name=name,
            stem=stem,
            orig_w=orig_w,
            orig_h=orig_h,
            trim_x=0,
            trim_y=0,
            trim_w=1,
            trim_h=1,
            trimmed=(orig_w != 1 or orig_h != 1),
            rgba=np.zeros((1, 1, 4), dtype=np.uint8),
        )

    min_x = int(xs.min())
    max_x = int(xs.max())
    min_y = int(ys.min())
    max_y = int(ys.max())
    trim_w = max_x - min_x + 1
    trim_h = max_y - min_y + 1
    trimmed = not (min_x == 0 and min_y == 0 and trim_w == orig_w and trim_h == orig_h)
    cropped = arr[min_y : max_y + 1, min_x : max_x + 1].copy()

    return SpriteInput(
        name=name,
        stem=stem,
        orig_w=orig_w,
        orig_h=orig_h,
        trim_x=min_x,
        trim_y=min_y,
        trim_w=trim_w,
        trim_h=trim_h,
        trimmed=trimmed,
        rgba=cropped,
    )


def blit_with_extrusion(
    canvas: np.ndarray,
    sprite_rgba: np.ndarray,
    frame_x: int,
    frame_y: int,
    extrude: int,
) -> None:
    """Blits trimmed sprite into canvas at (frame_x, frame_y) and extrudes outer edges & corners."""
    h, w = sprite_rgba.shape[:2]
    canvas[frame_y : frame_y + h, frame_x : frame_x + w] = sprite_rgba

    if extrude <= 0:
        return

    e = extrude
    # Top and bottom edge strips
    canvas[frame_y - e : frame_y, frame_x : frame_x + w] = sprite_rgba[0:1, :, :]
    canvas[frame_y + h : frame_y + h + e, frame_x : frame_x + w] = sprite_rgba[h - 1 : h, :, :]

    # Left and right edge strips
    canvas[frame_y : frame_y + h, frame_x - e : frame_x] = sprite_rgba[:, 0:1, :]
    canvas[frame_y : frame_y + h, frame_x + w : frame_x + w + e] = sprite_rgba[:, w - 1 : w, :]

    # Four corner blocks
    canvas[frame_y - e : frame_y, frame_x - e : frame_x] = sprite_rgba[0, 0]
    canvas[frame_y - e : frame_y, frame_x + w : frame_x + w + e] = sprite_rgba[0, w - 1]
    canvas[frame_y + h : frame_y + h + e, frame_x - e : frame_x] = sprite_rgba[h - 1, 0]
    canvas[frame_y + h : frame_y + h + e, frame_x + w : frame_x + w + e] = sprite_rgba[h - 1, w - 1]


# ---------------------------------------------------------------------------
# Bin Size Search & Packing Orchestration
# ---------------------------------------------------------------------------

def is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def next_power_of_two(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _try_pack_into_bin(
    sprites: List[SpriteInput],
    bin_w: int,
    bin_h: int,
    extrude: int,
    padding: int,
    border_padding: int,
) -> Optional[List[PackedSprite]]:
    usable_w = bin_w - 2 * border_padding
    usable_h = bin_h - 2 * border_padding
    if usable_w <= 0 or usable_h <= 0:
        return None

    # Allow the last sprite on the right/bottom edge not to require trailing shape padding
    packer = MaxRectsBinPacker(usable_w + padding, usable_h + padding)
    packed: List[PackedSprite] = []

    for sp in sprites:
        ext_w = sp.trim_w + 2 * extrude
        ext_h = sp.trim_h + 2 * extrude
        slot_w = ext_w + padding
        slot_h = ext_h + padding

        rect = packer.insert_bssf(slot_w, slot_h)
        if rect is None:
            return None

        abs_slot_x = border_padding + rect.x
        abs_slot_y = border_padding + rect.y
        frame_x = abs_slot_x + extrude
        frame_y = abs_slot_y + extrude

        # Ensure full extruded bounds stay strictly within [border_padding, bin - border_padding]
        if (
            abs_slot_x + ext_w > bin_w - border_padding
            or abs_slot_y + ext_h > bin_h - border_padding
        ):
            return None

        packed.append(
            PackedSprite(
                sprite=sp,
                frame_x=frame_x,
                frame_y=frame_y,
                frame_w=sp.trim_w,
                frame_h=sp.trim_h,
                slot_x=abs_slot_x,
                slot_y=abs_slot_y,
                slot_w=ext_w,
                slot_h=ext_h,
            )
        )

    return packed


def pack_sprites(
    sprites: List[SpriteInput],
    extrude: int = 2,
    padding: int = 2,
    border_padding: int = 0,
    pot: bool = True,
    max_size: int = 4096,
) -> Tuple[int, int, List[PackedSprite]]:
    if not sprites:
        raise ValueError("No sprites provided to pack.")

    # Sort descending by max side, then area, then name for optimal BSSF packing & determinism
    ordered = sorted(
        sprites,
        key=lambda s: (max(s.trim_w, s.trim_h), s.trim_w * s.trim_h, s.name),
        reverse=True,
    )

    min_w = max(s.trim_w + 2 * extrude for s in ordered) + 2 * border_padding
    min_h = max(s.trim_h + 2 * extrude for s in ordered) + 2 * border_padding
    total_ext_area = sum((s.trim_w + 2 * extrude) * (s.trim_h + 2 * extrude) for s in ordered)

    if pot:
        pot_vals = []
        v = 16
        while v <= max_size:
            pot_vals.append(v)
            v *= 2

        candidates: List[Tuple[int, int]] = []
        for w in pot_vals:
            if w < min_w:
                continue
            for h in pot_vals:
                if h < min_h:
                    continue
                if w * h < total_ext_area:
                    continue
                candidates.append((w, h))

        # Prefer smallest area, then closest to square, then smaller max dimension
        candidates.sort(key=lambda wh: (wh[0] * wh[1], abs(wh[0] - wh[1]), max(wh[0], wh[1])))

        for w, h in candidates:
            result = _try_pack_into_bin(ordered, w, h, extrude, padding, border_padding)
            if result is not None:
                return w, h, result

        raise RuntimeError(
            f"Sprites do not fit within max POT atlas size {max_size}x{max_size}."
        )

    # Tight non-POT packing: evaluate candidate widths around sqrt(area) and crop to exact used bounds
    side_est = max(min_w, int(math.ceil(math.sqrt(total_ext_area * 1.15))))
    width_candidates = sorted(
        {
            min(max_size, max(min_w, int(side_est * mult)))
            for mult in (0.75, 0.9, 1.0, 1.15, 1.35, 1.6, 2.0)
        }
        | {min(max_size, next_power_of_two(side_est))}
    )

    best_pack: Optional[Tuple[int, int, List[PackedSprite]]] = None
    for cand_w in width_candidates:
        result = _try_pack_into_bin(ordered, cand_w, max_size, extrude, padding, border_padding)
        if result is None:
            continue
        used_w = max(p.slot_x + p.slot_w for p in result) + border_padding
        used_h = max(p.slot_y + p.slot_h for p in result) + border_padding
        if best_pack is None or (used_w * used_h, abs(used_w - used_h)) < (
            best_pack[0] * best_pack[1],
            abs(best_pack[0] - best_pack[1]),
        ):
            best_pack = (used_w, used_h, result)

    if best_pack is None:
        raise RuntimeError(f"Sprites do not fit within max atlas size {max_size}x{max_size}.")

    return best_pack


# ---------------------------------------------------------------------------
# Exporters (TexturePacker JSON Hash, Godot 4 .tres, Unity SpriteSheet JSON)
# ---------------------------------------------------------------------------

def build_texturepacker_json(
    atlas_w: int,
    atlas_h: int,
    packed: List[PackedSprite],
    image_filename: str,
    extrude: int,
    padding: int,
    pot: bool,
) -> Dict:
    frames: Dict[str, Dict] = {}
    for p in sorted(packed, key=lambda x: x.sprite.name):
        sp = p.sprite
        frames[sp.name] = {
            "frame": {"x": p.frame_x, "y": p.frame_y, "w": p.frame_w, "h": p.frame_h},
            "rotated": False,
            "trimmed": sp.trimmed,
            "spriteSourceSize": {
                "x": sp.trim_x,
                "y": sp.trim_y,
                "w": sp.trim_w,
                "h": sp.trim_h,
            },
            "sourceSize": {"w": sp.orig_w, "h": sp.orig_h},
            "pivot": {"x": 0.5, "y": 0.5},
        }

    return {
        "frames": frames,
        "meta": {
            "app": "game-texture-atlas-packer",
            "version": "1.0.0",
            "image": image_filename,
            "format": "RGBA8888",
            "size": {"w": atlas_w, "h": atlas_h},
            "scale": "1",
            "extrude": extrude,
            "padding": padding,
            "pot": pot,
        },
    }


def export_godot_tres(
    packed: List[PackedSprite],
    godot_dir: Path,
    atlas_res_path: str,
    filter_clip: bool = True,
) -> List[Path]:
    """
    Exports one Godot 4 AtlasTexture (.tres) file per sprite.
    Godot 4 AtlasTexture.margin = Rect2(left_margin, top_margin, orig_w - trim_w, orig_h - trim_h).
    """
    godot_dir.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []

    for p in sorted(packed, key=lambda x: x.sprite.name):
        sp = p.sprite
        safe_stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", sp.stem)
        out_path = godot_dir / f"{safe_stem}.tres"

        margin_w = sp.orig_w - sp.trim_w
        margin_h = sp.orig_h - sp.trim_h

        lines = [
            '[gd_resource type="AtlasTexture" load_steps=2 format=3]',
            "",
            f'[ext_resource type="Texture2D" path="{atlas_res_path}" id="1_atlas"]',
            "",
            "[resource]",
            'atlas = ExtResource("1_atlas")',
            f"region = Rect2({p.frame_x}, {p.frame_y}, {p.frame_w}, {p.frame_h})",
        ]
        if sp.trimmed:
            lines.append(
                f"margin = Rect2({sp.trim_x}, {sp.trim_y}, {margin_w}, {margin_h})"
            )
        if filter_clip:
            lines.append("filter_clip = true")
        lines.append("")

        out_path.write_text("\n".join(lines), encoding="utf-8")
        written.append(out_path)

    return written


def build_unity_spritesheet_json(
    atlas_w: int,
    atlas_h: int,
    packed: List[PackedSprite],
    image_filename: str,
) -> Dict:
    """
    Exports Unity 2D SpriteSheet JSON with bottom-left Y-up rects and trim-adjusted
    normalized pivots (preserving original center pivot (0.5, 0.5) in untrimmed space).
    """
    sprites_out = []
    for p in sorted(packed, key=lambda x: x.sprite.name):
        sp = p.sprite
        unity_y = atlas_h - (p.frame_y + p.frame_h)
        # Preserve original center (0.5, 0.5) in trimmed coordinates
        pivot_x = (sp.orig_w * 0.5 - sp.trim_x) / sp.trim_w if sp.trim_w > 0 else 0.5
        trim_bottom = sp.orig_h - (sp.trim_y + sp.trim_h)
        pivot_y = (sp.orig_h * 0.5 - trim_bottom) / sp.trim_h if sp.trim_h > 0 else 0.5

        sprites_out.append(
            {
                "name": sp.stem,
                "rect": {"x": p.frame_x, "y": unity_y, "width": p.frame_w, "height": p.frame_h},
                "pivot": {"x": round(pivot_x, 6), "y": round(pivot_y, 6)},
                "sourceSize": {"width": sp.orig_w, "height": sp.orig_h},
                "trimmed": sp.trimmed,
            }
        )

    return {
        "texture": image_filename,
        "size": {"width": atlas_w, "height": atlas_h},
        "sprites": sprites_out,
    }


# ---------------------------------------------------------------------------
# Pack & Unpack Commands
# ---------------------------------------------------------------------------

def run_pack(
    input_dir: Path,
    output_dir: Path,
    atlas_name: str = "atlas",
    extrude: int = 2,
    padding: int = 2,
    border_padding: int = 0,
    pot: bool = True,
    allow_trim: bool = True,
    alpha_threshold: int = 0,
    max_size: int = 4096,
    godot_dir: Optional[Path] = None,
    godot_res_path: Optional[str] = None,
    unity_json: Optional[Path] = None,
) -> Dict:
    png_files = sorted(
        p for p in input_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".png"
    )
    if not png_files:
        raise FileNotFoundError(f"No PNG files found in {input_dir}")

    sprites: List[SpriteInput] = []
    for path in png_files:
        rel = path.relative_to(input_dir).as_posix()
        stem = path.relative_to(input_dir).with_suffix("").as_posix().replace("/", "_")
        with Image.open(path) as img:
            sprites.append(
                trim_rgba(
                    img,
                    name=rel,
                    stem=stem,
                    allow_trim=allow_trim,
                    alpha_threshold=alpha_threshold,
                )
            )

    atlas_w, atlas_h, packed = pack_sprites(
        sprites,
        extrude=extrude,
        padding=padding,
        border_padding=border_padding,
        pot=pot,
        max_size=max_size,
    )

    canvas = np.zeros((atlas_h, atlas_w, 4), dtype=np.uint8)
    for p in packed:
        blit_with_extrusion(canvas, p.sprite.rgba, p.frame_x, p.frame_y, extrude)

    output_dir.mkdir(parents=True, exist_ok=True)
    atlas_png_name = f"{atlas_name}.png"
    atlas_png_path = output_dir / atlas_png_name
    atlas_json_path = output_dir / f"{atlas_name}.json"

    Image.fromarray(canvas, mode="RGBA").save(atlas_png_path, format="PNG")

    tp_data = build_texturepacker_json(
        atlas_w=atlas_w,
        atlas_h=atlas_h,
        packed=packed,
        image_filename=atlas_png_name,
        extrude=extrude,
        padding=padding,
        pot=pot,
    )
    atlas_json_path.write_text(json.dumps(tp_data, indent=2), encoding="utf-8")

    tres_files: List[str] = []
    if godot_dir is not None:
        res_path = godot_res_path or f"res://{atlas_png_name}"
        written_tres = export_godot_tres(packed, godot_dir, res_path)
        tres_files = [str(p) for p in written_tres]

    if unity_json is not None:
        unity_json.parent.mkdir(parents=True, exist_ok=True)
        unity_data = build_unity_spritesheet_json(atlas_w, atlas_h, packed, atlas_png_name)
        unity_json.write_text(json.dumps(unity_data, indent=2), encoding="utf-8")

    atlas_area = atlas_w * atlas_h
    trimmed_area = sum(p.frame_w * p.frame_h for p in packed)
    extruded_area = sum(p.slot_w * p.slot_h for p in packed)
    orig_area = sum(p.sprite.orig_w * p.sprite.orig_h for p in packed)

    return {
        "atlas_png": str(atlas_png_path),
        "atlas_json": str(atlas_json_path),
        "sprite_count": len(packed),
        "atlas_size": [atlas_w, atlas_h],
        "is_pot": is_power_of_two(atlas_w) and is_power_of_two(atlas_h),
        "extrude": extrude,
        "padding": padding,
        "packing_efficiency_trimmed_pct": round(100.0 * trimmed_area / atlas_area, 2),
        "packing_efficiency_extruded_pct": round(100.0 * extruded_area / atlas_area, 2),
        "trim_area_savings_pct": round(100.0 * (1.0 - trimmed_area / max(1, orig_area)), 2),
        "godot_tres_count": len(tres_files),
        "unity_json": str(unity_json) if unity_json else None,
    }


def run_unpack(atlas_png: Path, atlas_json: Path, output_dir: Path) -> Dict:
    data = json.loads(atlas_json.read_text(encoding="utf-8"))
    frames = data["frames"]
    with Image.open(atlas_png) as img:
        atlas_arr = np.asarray(img.convert("RGBA"), dtype=np.uint8)

    output_dir.mkdir(parents=True, exist_ok=True)
    extracted = 0

    for name, info in frames.items():
        fr = info["frame"]
        sss = info["spriteSourceSize"]
        src = info["sourceSize"]

        fx, fy, fw, fh = int(fr["x"]), int(fr["y"]), int(fr["w"]), int(fr["h"])
        sx, sy, sw, sh = int(sss["x"]), int(sss["y"]), int(sss["w"]), int(sss["h"])
        orig_w, orig_h = int(src["w"]), int(src["h"])

        if fw != sw or fh != sh:
            raise ValueError(
                f"Frame size ({fw}x{fh}) != spriteSourceSize ({sw}x{sh}) for {name}"
            )

        crop = atlas_arr[fy : fy + fh, fx : fx + fw]
        out_canvas = np.zeros((orig_h, orig_w, 4), dtype=np.uint8)
        out_canvas[sy : sy + sh, sx : sx + sw] = crop

        out_path = output_dir / name
        if out_path.suffix.lower() != ".png":
            out_path = out_path.with_suffix(".png")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(out_canvas, mode="RGBA").save(out_path, format="PNG")
        extracted += 1

    return {
        "unpacked_count": extracted,
        "output_dir": str(output_dir),
    }


# ---------------------------------------------------------------------------
# Self-Test Suite
# ---------------------------------------------------------------------------

def _make_synthetic_sprite(
    seed: int,
    orig_w: int,
    orig_h: int,
    margin_l: int,
    margin_t: int,
    margin_r: int,
    margin_b: int,
) -> np.ndarray:
    """Creates a deterministic RGBA sprite with distinct edge/corner colors and transparent margins."""
    canvas = np.zeros((orig_h, orig_w, 4), dtype=np.uint8)
    inner_w = orig_w - margin_l - margin_r
    inner_h = orig_h - margin_t - margin_b
    assert inner_w > 0 and inner_h > 0

    yy, xx = np.mgrid[0:inner_h, 0:inner_w]
    r = ((xx * 7 + seed * 37) % 200 + 40).astype(np.uint8)
    g = ((yy * 11 + seed * 53) % 200 + 40).astype(np.uint8)
    b = (((xx + yy) * 5 + seed * 71) % 200 + 40).astype(np.uint8)
    a = np.full((inner_h, inner_w), 255, dtype=np.uint8)

    patch = np.stack([r, g, b, a], axis=-1)
    # Stamp distinct high-contrast colors on the 4 corners to strictly test corner extrusion
    patch[0, 0] = [255, (seed * 20) % 256, 10, 255]
    patch[0, inner_w - 1] = [10, 255, (seed * 20) % 256, 255]
    patch[inner_h - 1, 0] = [(seed * 20) % 256, 10, 255, 255]
    patch[inner_h - 1, inner_w - 1] = [255, 255, (seed * 20) % 256, 255]

    canvas[margin_t : margin_t + inner_h, margin_l : margin_l + inner_w] = patch
    return canvas


def run_self_test() -> int:
    specs = [
        # (name, orig_w, orig_h, ml, mt, mr, mb)
        ("hero_idle.png", 64, 64, 10, 6, 12, 4),
        ("hero_run_01.png", 64, 64, 8, 8, 6, 2),
        ("boss_slam.png", 128, 96, 14, 10, 16, 8),
        ("potion_red.png", 32, 32, 6, 4, 6, 5),
        ("sword_slash.png", 96, 48, 4, 7, 10, 9),
        ("shield_iron.png", 48, 56, 5, 5, 7, 6),
        ("coin_spin.png", 24, 24, 3, 2, 4, 3),
        ("ui_banner.png", 120, 40, 8, 6, 8, 6),
        ("fireball_vfx.png", 56, 56, 9, 11, 7, 5),
        ("tree_pine.png", 72, 104, 12, 8, 10, 4),
        ("gem_blue.png", 36, 44, 6, 8, 6, 4),
        ("crate_wood.png", 44, 44, 4, 4, 4, 4),
    ]

    extrude = 2
    padding = 2

    with tempfile.TemporaryDirectory(prefix="atlas_packer_selftest_") as tmp:
        tmp_path = Path(tmp)
        in_dir = tmp_path / "sprites"
        out_dir = tmp_path / "packed"
        godot_dir = out_dir / "godot_tres"
        unity_json = out_dir / "unity_spritesheet.json"
        unpack_dir = tmp_path / "unpacked"
        in_dir.mkdir(parents=True, exist_ok=True)

        originals: Dict[str, np.ndarray] = {}
        for idx, (name, ow, oh, ml, mt, mr, mb) in enumerate(specs, start=1):
            arr = _make_synthetic_sprite(idx, ow, oh, ml, mt, mr, mb)
            originals[name] = arr
            Image.fromarray(arr, mode="RGBA").save(in_dir / name, format="PNG")

        pack_metrics = run_pack(
            input_dir=in_dir,
            output_dir=out_dir,
            atlas_name="atlas",
            extrude=extrude,
            padding=padding,
            border_padding=0,
            pot=True,
            allow_trim=True,
            godot_dir=godot_dir,
            godot_res_path="res://assets/atlas.png",
            unity_json=unity_json,
        )

        atlas_png = Path(pack_metrics["atlas_png"])
        atlas_json = Path(pack_metrics["atlas_json"])
        atlas_arr = np.asarray(Image.open(atlas_png).convert("RGBA"), dtype=np.uint8)
        atlas_h, atlas_w = atlas_arr.shape[:2]

        # 1. Verify POT dimensions
        assert is_power_of_two(atlas_w) and is_power_of_two(atlas_h), (
            f"Atlas dimensions {atlas_w}x{atlas_h} are not Power-of-Two"
        )

        # 2. Validate JSON Hash schema & zero overlaps (including extruded borders)
        meta_json = json.loads(atlas_json.read_text(encoding="utf-8"))
        assert "frames" in meta_json and "meta" in meta_json
        assert len(meta_json["frames"]) == len(specs)

        ext_rects: List[Tuple[str, Rect]] = []
        for name, info in meta_json["frames"].items():
            fr = info["frame"]
            fx, fy, fw, fh = fr["x"], fr["y"], fr["w"], fr["h"]
            er = Rect(fx - extrude, fy - extrude, fw + 2 * extrude, fh + 2 * extrude)
            assert er.x >= 0 and er.y >= 0 and er.right <= atlas_w and er.bottom <= atlas_h, (
                f"Extruded rect for {name} out of atlas bounds"
            )
            ext_rects.append((name, er))

        overlap_count = 0
        for i in range(len(ext_rects)):
            for j in range(i + 1, len(ext_rects)):
                if ext_rects[i][1].intersects(ext_rects[j][1]):
                    overlap_count += 1
        assert overlap_count == 0, f"Detected {overlap_count} overlapping rectangles!"

        # 3. Verify exact extruded border & corner pixels for every sprite
        extruded_pixels_checked = 0
        for name, info in meta_json["frames"].items():
            fr = info["frame"]
            fx, fy, fw, fh = fr["x"], fr["y"], fr["w"], fr["h"]
            core = atlas_arr[fy : fy + fh, fx : fx + fw]

            # Top, bottom, left, right strips
            assert np.array_equal(
                atlas_arr[fy - extrude : fy, fx : fx + fw],
                np.repeat(core[0:1, :, :], extrude, axis=0),
            ), f"Top extrusion mismatch for {name}"
            assert np.array_equal(
                atlas_arr[fy + fh : fy + fh + extrude, fx : fx + fw],
                np.repeat(core[fh - 1 : fh, :, :], extrude, axis=0),
            ), f"Bottom extrusion mismatch for {name}"
            assert np.array_equal(
                atlas_arr[fy : fy + fh, fx - extrude : fx],
                np.repeat(core[:, 0:1, :], extrude, axis=1),
            ), f"Left extrusion mismatch for {name}"
            assert np.array_equal(
                atlas_arr[fy : fy + fh, fx + fw : fx + fw + extrude],
                np.repeat(core[:, fw - 1 : fw, :], extrude, axis=1),
            ), f"Right extrusion mismatch for {name}"

            # 4 corners
            assert np.all(atlas_arr[fy - extrude : fy, fx - extrude : fx] == core[0, 0])
            assert np.all(atlas_arr[fy - extrude : fy, fx + fw : fx + fw + extrude] == core[0, fw - 1])
            assert np.all(atlas_arr[fy + fh : fy + fh + extrude, fx - extrude : fx] == core[fh - 1, 0])
            assert np.all(
                atlas_arr[fy + fh : fy + fh + extrude, fx + fw : fx + fw + extrude]
                == core[fh - 1, fw - 1]
            )
            extruded_pixels_checked += 2 * extrude * (fw + fh) + 4 * extrude * extrude

        # 4. Verify exact round-trip unpack pixel recovery
        unpack_metrics = run_unpack(atlas_png, atlas_json, unpack_dir)
        assert unpack_metrics["unpacked_count"] == len(specs)
        for name, orig_arr in originals.items():
            unpacked_arr = np.asarray(
                Image.open(unpack_dir / name).convert("RGBA"), dtype=np.uint8
            )
            assert orig_arr.shape == unpacked_arr.shape, f"Shape mismatch for {name}"
            assert np.array_equal(orig_arr, unpacked_arr), f"Pixel mismatch after unpack for {name}"

        # 5. Verify Godot 4 AtlasTexture .tres files & Unity JSON
        tres_files = sorted(godot_dir.glob("*.tres"))
        assert len(tres_files) == len(specs), f"Expected {len(specs)} .tres files, got {len(tres_files)}"
        for tf in tres_files:
            content = tf.read_text(encoding="utf-8")
            assert '[gd_resource type="AtlasTexture" load_steps=2 format=3]' in content
            assert 'path="res://assets/atlas.png"' in content
            assert "region = Rect2(" in content
            assert "margin = Rect2(" in content
            assert "filter_clip = true" in content

        unity_data = json.loads(unity_json.read_text(encoding="utf-8"))
        assert len(unity_data["sprites"]) == len(specs)
        assert unity_data["size"] == {"width": atlas_w, "height": atlas_h}

        report = {
            "status": "PASSED",
            "sprites_tested": len(specs),
            "atlas_size": [atlas_w, atlas_h],
            "is_pot": True,
            "extrude_px": extrude,
            "padding_px": padding,
            "overlaps": overlap_count,
            "extruded_pixels_verified": extruded_pixels_checked,
            "round_trip_exact_match": True,
            "packing_efficiency_trimmed_pct": pack_metrics["packing_efficiency_trimmed_pct"],
            "packing_efficiency_extruded_pct": pack_metrics["packing_efficiency_extruded_pct"],
            "trim_area_savings_pct": pack_metrics["trim_area_savings_pct"],
            "godot_tres_verified": len(tres_files),
            "unity_sprites_verified": len(unity_data["sprites"]),
        }
        print("SELF-TEST PASSED")
        print(json.dumps(report, indent=2))
        return 0


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="MaxRects BSSF Texture Atlas Packer with Trim, Edge Extrusion & Multi-Engine Export"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_pack = sub.add_parser("pack", help="Pack a folder of PNG sprites into a texture atlas.")
    p_pack.add_argument("input_dir", type=Path, help="Directory containing input PNG sprites.")
    p_pack.add_argument("output_dir", type=Path, help="Output directory for atlas.png & atlas.json.")
    p_pack.add_argument("--name", default="atlas", help="Base name for atlas files (default: atlas).")
    p_pack.add_argument("--extrude", type=int, default=2, help="Edge extrusion in pixels (default: 2).")
    p_pack.add_argument("--padding", type=int, default=2, help="Gutter padding between extruded sprites (default: 2).")
    p_pack.add_argument("--border-padding", type=int, default=0, help="Outer atlas border padding (default: 0).")
    p_pack.add_argument("--pot", action="store_true", help="Force Power-of-Two atlas dimensions.")
    p_pack.add_argument("--no-trim", action="store_true", help="Disable transparent bounding-box trimming.")
    p_pack.add_argument("--alpha-threshold", type=int, default=0, help="Alpha trim threshold 0-254 (default: 0).")
    p_pack.add_argument("--max-size", type=int, default=4096, help="Maximum atlas dimension (default: 4096).")
    p_pack.add_argument("--godot-dir", type=Path, default=None, help="Export Godot 4 AtlasTexture .tres files here.")
    p_pack.add_argument(
        "--godot-res-path",
        default=None,
        help="Godot res:// path for atlas PNG (e.g. res://assets/atlas.png).",
    )
    p_pack.add_argument("--unity-json", type=Path, default=None, help="Export Unity SpriteSheet JSON to this path.")

    p_unpack = sub.add_parser("unpack", help="Unpack an atlas back into full-size untrimmed PNG sprites.")
    p_unpack.add_argument("atlas_png", type=Path, help="Path to atlas.png.")
    p_unpack.add_argument("atlas_json", type=Path, help="Path to atlas.json (TexturePacker JSON Hash).")
    p_unpack.add_argument("output_dir", type=Path, help="Directory to write reconstructed PNGs.")

    sub.add_parser("self-test", help="Run built-in verification test suite.")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "pack":
        metrics = run_pack(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            atlas_name=args.name,
            extrude=args.extrude,
            padding=args.padding,
            border_padding=args.border_padding,
            pot=args.pot,
            allow_trim=not args.no_trim,
            alpha_threshold=args.alpha_threshold,
            max_size=args.max_size,
            godot_dir=args.godot_dir,
            godot_res_path=args.godot_res_path,
            unity_json=args.unity_json,
        )
        print(json.dumps(metrics, indent=2))
        return 0

    if args.command == "unpack":
        metrics = run_unpack(args.atlas_png, args.atlas_json, args.output_dir)
        print(json.dumps(metrics, indent=2))
        return 0

    if args.command == "self-test":
        return run_self_test()

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
