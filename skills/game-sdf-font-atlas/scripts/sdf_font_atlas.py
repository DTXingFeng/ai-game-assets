#!/usr/bin/env python3
"""
Signed Distance Field (SDF) Font Atlas Generator & BMFont/JSON Exporter.

Generates resolution-independent single-channel SDF font atlases from TrueType/OpenType
fonts using oversampled rasterization and exact dual Euclidean Distance Transforms
(Chris Green, Valve SIGGRAPH 2007), packed into Power-of-Two (POT) atlases via
MaxRects Best-Short-Side-Fit (BSSF).

Exports:
  - <name>.png  (8-bit grayscale SDF atlas, 128 = exact glyph edge)
  - <name>.fnt  (AngelCode BMFont text format for Godot 4, Phaser, Cocos, LibGDX)
  - <name>.json (Engine-agnostic metrics with top-left & OpenGL UVs, bearings, kerning)

Subcommands:
  generate   Build an SDF font atlas from a .ttf/.otf (or auto-discovered system font)
  preview    Render sample text at 3x+ scale with AA threshold, outline, and drop shadow
  self-test  Run end-to-end verification suite and print JSON metrics
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import distance_transform_edt


# ---------------------------------------------------------------------------
# System font discovery
# ---------------------------------------------------------------------------

PREFERRED_FONT_NAMES = (
    "LiberationSans-Regular.ttf",
    "DejaVuSans.ttf",
    "NotoSans-Regular.ttf",
    "Ubuntu-R.ttf",
    "FreeSans.ttf",
    "Arial.ttf",
    "Helvetica.ttf",
    "LiberationMono-Regular.ttf",
    "DejaVuSansMono.ttf",
)

EXCLUDED_FONT_KEYWORDS = (
    "emoji",
    "symbol",
    "dingbat",
    "wingding",
    "webding",
    "math",
    "arabic",
    "hebrew",
    "thai",
    "devanagari",
)

FONT_SEARCH_DIRS = (
    "/usr/share/fonts",
    "/usr/local/share/fonts",
    os.path.expanduser("~/.local/share/fonts"),
    os.path.expanduser("~/.fonts"),
    "/System/Library/Fonts",
    "/Library/Fonts",
    "C:/Windows/Fonts",
)


def discover_system_font() -> str:
    """Locate a clean Latin TrueType/OpenType font installed on the host OS."""
    found: List[Path] = []
    for base in FONT_SEARCH_DIRS:
        if not os.path.isdir(base):
            continue
        for root, _, files in os.walk(base):
            for fname in files:
                low = fname.lower()
                if not (low.endswith(".ttf") or low.endswith(".otf")):
                    continue
                if any(bad in low for bad in EXCLUDED_FONT_KEYWORDS):
                    continue
                found.append(Path(root) / fname)

    if not found:
        raise FileNotFoundError(
            "No system TrueType/OpenType fonts found. Pass --font /path/to/font.ttf."
        )

    by_name = {p.name: p for p in found}
    for pref in PREFERRED_FONT_NAMES:
        if pref in by_name:
            return str(by_name[pref])

    # Fall back to first regular Latin-looking TTF
    found.sort(key=lambda p: (0 if "regular" in p.name.lower() else 1, len(p.name), str(p)))
    for candidate in found:
        try:
            f = ImageFont.truetype(str(candidate), 32)
            if f.getbbox("A") is not None:
                return str(candidate)
        except Exception:
            continue

    raise FileNotFoundError(
        "Found font files, but none could be loaded with Latin glyphs. Pass --font explicitly."
    )


# ---------------------------------------------------------------------------
# MaxRects Best-Short-Side-Fit (BSSF) bin packer
# ---------------------------------------------------------------------------

@dataclass
class Rect:
    x: int
    y: int
    w: int
    h: int


class MaxRectsBSSF:
    """MaxRects rectangle bin packer using Best-Short-Side-Fit heuristic."""

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self.free_rects: List[Rect] = [Rect(0, 0, width, height)]
        self.used_rects: List[Rect] = []

    def insert(self, w: int, h: int) -> Optional[Rect]:
        best_node: Optional[Rect] = None
        best_short = 1 << 30
        best_long = 1 << 30

        for fr in self.free_rects:
            if fr.w >= w and fr.h >= h:
                leftover_h = abs(fr.w - w)
                leftover_v = abs(fr.h - h)
                short_side = min(leftover_h, leftover_v)
                long_side = max(leftover_h, leftover_v)
                if short_side < best_short or (
                    short_side == best_short and long_side < best_long
                ):
                    best_node = Rect(fr.x, fr.y, w, h)
                    best_short = short_side
                    best_long = long_side

        if best_node is None:
            return None

        self._place_rect(best_node)
        return best_node

    def _place_rect(self, node: Rect) -> None:
        new_free: List[Rect] = []
        for fr in self.free_rects:
            if not self._intersects(fr, node):
                new_free.append(fr)
                continue
            # Split horizontally/vertically around placed node
            if node.x < fr.x + fr.w and node.x + node.w > fr.x:
                if node.y > fr.y and node.y < fr.y + fr.h:
                    new_free.append(Rect(fr.x, fr.y, fr.w, node.y - fr.y))
                if node.y + node.h < fr.y + fr.h:
                    new_free.append(
                        Rect(fr.x, node.y + node.h, fr.w, fr.y + fr.h - (node.y + node.h))
                    )
            if node.y < fr.y + fr.h and node.y + node.h > fr.y:
                if node.x > fr.x and node.x < fr.x + fr.w:
                    new_free.append(Rect(fr.x, fr.y, node.x - fr.x, fr.h))
                if node.x + node.w < fr.x + fr.w:
                    new_free.append(
                        Rect(node.x + node.w, fr.y, fr.x + fr.w - (node.x + node.w), fr.h)
                    )

        self.free_rects = self._prune_contained(new_free)
        self.used_rects.append(node)

    @staticmethod
    def _intersects(a: Rect, b: Rect) -> bool:
        return not (
            a.x >= b.x + b.w
            or a.x + a.w <= b.x
            or a.y >= b.y + b.h
            or a.y + a.h <= b.y
        )

    @staticmethod
    def _is_contained_in(a: Rect, b: Rect) -> bool:
        return (
            a.x >= b.x
            and a.y >= b.y
            and a.x + a.w <= b.x + b.w
            and a.y + a.h <= b.y + b.h
        )

    @classmethod
    def _prune_contained(cls, rects: List[Rect]) -> List[Rect]:
        pruned: List[Rect] = []
        n = len(rects)
        for i in range(n):
            ri = rects[i]
            if ri.w <= 0 or ri.h <= 0:
                continue
            contained = False
            for j in range(n):
                if i == j:
                    continue
                if cls._is_contained_in(ri, rects[j]):
                    # Break exact-duplicate ties deterministically
                    if rects[j] == ri and j > i:
                        continue
                    contained = True
                    break
            if not contained:
                pruned.append(ri)
        return pruned


def is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def pot_candidates(min_dim: int = 64, max_dim: int = 4096) -> List[Tuple[int, int]]:
    """Return (w, h) Power-of-Two pairs sorted by area, then closest to square."""
    dims = []
    d = min_dim
    while d <= max_dim:
        dims.append(d)
        d *= 2
    pairs = [(w, h) for w in dims for h in dims]
    pairs.sort(key=lambda wh: (wh[0] * wh[1], max(wh[0], wh[1]) / min(wh[0], wh[1]), wh[1]))
    return pairs


def pack_pot_atlas(
    items: Sequence[Tuple[int, int, int]],
    padding: int,
    max_size: int = 4096,
) -> Tuple[int, int, Dict[int, Rect]]:
    """
    Pack (glyph_id, w, h) items into the smallest Power-of-Two atlas using MaxRects BSSF.
    Each placed item reserves `padding` gutter pixels on right/bottom (and atlas keeps a
    `padding` outer border so glyphs never touch texture edges).
    """
    # Sort descending by longest side, then area for optimal BSSF packing
    ordered = sorted(items, key=lambda it: (max(it[1], it[2]), it[1] * it[2]), reverse=True)
    total_area = sum((w + padding) * (h + padding) for _, w, h in ordered)

    for aw, ah in pot_candidates(64, max_size):
        if aw * ah < total_area:
            continue
        inner_w = aw - padding
        inner_h = ah - padding
        if inner_w <= 0 or inner_h <= 0:
            continue
        packer = MaxRectsBSSF(inner_w, inner_h)
        placements: Dict[int, Rect] = {}
        ok = True
        for gid, w, h in ordered:
            placed = packer.insert(w + padding, h + padding)
            if placed is None:
                ok = False
                break
            placements[gid] = Rect(placed.x + padding, placed.y + padding, w, h)
        if ok:
            return aw, ah, placements

    raise RuntimeError(
        f"Failed to pack {len(items)} glyphs into max POT atlas {max_size}x{max_size}. "
        "Reduce --font-size, --spread, or increase --max-size."
    )


# ---------------------------------------------------------------------------
# Signed Distance Field glyph computation
# ---------------------------------------------------------------------------

@dataclass
class GlyphRecord:
    char: str
    codepoint: int
    sdf: Optional[np.ndarray]  # uint8 (H, W) or None for whitespace
    width: int
    height: int
    xoffset: float
    yoffset: float
    xadvance: float
    bearing_x: float
    bearing_y: float
    atlas_x: int = 0
    atlas_y: int = 0


CJK_GAME_UI_CHARS = (
    "一二三四五六七八九十百千万亿零"
    "暴击伤害生命魔法攻击防御等级经验金币任务背包装备技能地图设置"
    "开始继续退出胜利失败骑士法师弓箭手战士刺客牧师剑盾弓杖甲靴盔"
    "血量蓝量冷却连击闪避格挡治疗复活商店合成强化成就排行榜单人联机"
    "中文测试你好世界游戏字体渲染描边投影无锯齿高清像素骨骼调色碰撞"
    "确定取消返回加载存档读档剧情对话副本首领奖励掉落稀有史诗传说"
    "普通困难地狱速度力量敏捷智力体力护甲抗性火焰冰霜雷电暗影神圣"
    "自然剧毒风暴水流大地光明黑暗新版本更新完成进行中已解锁未解锁"
    "主线支线日常限时活动商城充值抽奖领取使用出售丢弃锁定分解进阶"
    "升级突破觉醒天赋符文宝石药水卷轴钥匙宝箱材料道具消耗品收藏品"
    "当前最大最小总计剩余时间倒计时分数波次关卡章节大厅好友公会聊天"
    "系统提示警告错误成功是否开启关闭音效音乐画质帧率语言按键操作"
    "上下左右前后进退跳跃冲刺翻滚潜行交互拾取瞄准射击释放蓄力格斗"
    "的了是在我有和就不人都一个上也很到说要去你会着没有看好好看"
    "这那来大中小多好快慢强弱高低温冷热红橙黄绿青蓝紫黑白灰金银"
    "！，。？：；（）【】《》“”‘’、·—…"
)

def parse_charset(spec: str, charset_file: Optional[str] = None) -> str:
    """Resolve preset charset names, custom string, and optional UTF-8 charset file."""
    if spec == "ascii":
        raw = "".join(chr(c) for c in range(32, 127))
    elif spec == "ascii-upper":
        raw = " " + "".join(chr(c) for c in range(33, 97))
    elif spec == "ascii+cjk-game":
        raw = "".join(chr(c) for c in range(32, 127)) + CJK_GAME_UI_CHARS
    else:
        raw = spec
    if charset_file:
        extra = Path(charset_file).read_text(encoding="utf-8")
        raw = raw + extra
    seen = set()
    out = []
    for ch in raw:
        if ord(ch) in (9, 10, 13):
            continue
        if ch not in seen:
            seen.add(ch)
            out.append(ch)
    return "".join(out)


def compute_glyph_sdf(
    ch: str,
    hi_font: ImageFont.FreeTypeFont,
    oversample: int,
    spread: float,
    ascent: float,
) -> GlyphRecord:
    """
    Render a single glyph at `oversample`x resolution, compute exact Signed Distance Field
    via dual `scipy.ndimage.distance_transform_edt`, downsample by box-averaging, and
    normalize by `spread` into uint8 [0, 255] with 128 = exact edge.
    """
    codepoint = ord(ch)
    xadvance = float(hi_font.getlength(ch)) / float(oversample)
    bbox = hi_font.getbbox(ch)

    if bbox is None:
        return GlyphRecord(
            char=ch,
            codepoint=codepoint,
            sdf=None,
            width=0,
            height=0,
            xoffset=0.0,
            yoffset=0.0,
            xadvance=xadvance,
            bearing_x=0.0,
            bearing_y=0.0,
        )

    l_hi, t_hi, r_hi, b_hi = bbox
    glyph_w_hi = r_hi - l_hi
    glyph_h_hi = b_hi - t_hi
    if glyph_w_hi <= 0 or glyph_h_hi <= 0:
        return GlyphRecord(
            char=ch,
            codepoint=codepoint,
            sdf=None,
            width=0,
            height=0,
            xoffset=0.0,
            yoffset=0.0,
            xadvance=xadvance,
            bearing_x=0.0,
            bearing_y=0.0,
        )

    spread_px = int(math.ceil(spread))
    # Snap output cell to integer atlas pixels aligned to oversample grid
    l_lo = int(math.floor(l_hi / oversample)) - spread_px
    t_lo = int(math.floor(t_hi / oversample)) - spread_px
    r_lo = int(math.ceil(r_hi / oversample)) + spread_px
    b_lo = int(math.ceil(b_hi / oversample)) + spread_px

    out_w = r_lo - l_lo
    out_h = b_lo - t_lo

    # Extra EDT guard band so outside distance never clips at canvas border
    guard_hi = int(math.ceil(spread * oversample)) + oversample * 2
    canvas_w = out_w * oversample + 2 * guard_hi
    canvas_h = out_h * oversample + 2 * guard_hi

    img = Image.new("L", (canvas_w, canvas_h), 0)
    draw = ImageDraw.Draw(img)
    # Draw glyph so that pixel (l_lo * oversample, t_lo * oversample) maps to (guard_hi, guard_hi)
    draw_x = guard_hi - l_lo * oversample
    draw_y = guard_hi - t_lo * oversample
    draw.text((draw_x, draw_y), ch, fill=255, font=hi_font)

    hi_arr = np.asarray(img, dtype=np.uint8)
    inside = hi_arr >= 128

    if not np.any(inside):
        return GlyphRecord(
            char=ch,
            codepoint=codepoint,
            sdf=None,
            width=0,
            height=0,
            xoffset=0.0,
            yoffset=0.0,
            xadvance=xadvance,
            bearing_x=0.0,
            bearing_y=0.0,
        )

    # Exact dual Euclidean Distance Transform:
    # Subtract 0.5px so the 0.0 zero-crossing sits cleanly on the boundary between
    # inside and outside pixels with unit slope (no 2-pixel jump across the edge).
    inside_dist = distance_transform_edt(inside)
    outside_dist = distance_transform_edt(~inside)
    sd_hi = np.where(inside, inside_dist - 0.5, -(outside_dist - 0.5))

    # Crop out the guard band to exact (out_h * oversample, out_w * oversample)
    sd_crop = sd_hi[
        guard_hi : guard_hi + out_h * oversample,
        guard_hi : guard_hi + out_w * oversample,
    ]

    # Box-average downsample to target atlas resolution and convert to atlas-pixel units
    sd_lo = (
        sd_crop.reshape(out_h, oversample, out_w, oversample).mean(axis=(1, 3))
        / float(oversample)
    )

    # Normalize by spread to [-1, +1] and encode to [0, 255] with 128 = exact edge (sd == 0)
    norm = np.clip(sd_lo / float(spread), -1.0, 1.0)
    encoded = np.where(norm >= 0.0, 128.0 + norm * 127.0, 128.0 + norm * 128.0)
    sdf_u8 = np.clip(np.round(encoded), 0, 255).astype(np.uint8)

    bearing_x = l_hi / float(oversample)
    bearing_y = ascent - (t_hi / float(oversample))

    return GlyphRecord(
        char=ch,
        codepoint=codepoint,
        sdf=sdf_u8,
        width=out_w,
        height=out_h,
        xoffset=float(l_lo),
        yoffset=float(t_lo),
        xadvance=xadvance,
        bearing_x=bearing_x,
        bearing_y=bearing_y,
    )


def extract_kerning_pairs(
    charset: str,
    hi_font: ImageFont.FreeTypeFont,
    oversample: int,
) -> List[Tuple[int, int, int]]:
    """Extract non-zero kerning pairs using FreeType/HarfBuzz pair advance deltas."""
    # Only test printable non-space pairs to keep runtime fast
    chars = [c for c in charset if not c.isspace() and ord(c) < 0x0370]
    single_adv = {c: float(hi_font.getlength(c)) for c in chars}
    pairs: List[Tuple[int, int, int]] = []
    for a in chars:
        adv_a = single_adv[a]
        for b in chars:
            pair_adv = float(hi_font.getlength(a + b))
            delta = (pair_adv - (adv_a + single_adv[b])) / float(oversample)
            amt = int(round(delta))
            if amt != 0:
                pairs.append((ord(a), ord(b), amt))
    return pairs


# ---------------------------------------------------------------------------
# Exporters: AngelCode BMFont (.fnt) & Engine JSON (.json)
# ---------------------------------------------------------------------------

def write_bmfont_fnt(
    fnt_path: Path,
    face_name: str,
    font_size: int,
    oversample: int,
    spread_px: int,
    padding: int,
    line_height: int,
    base: int,
    atlas_w: int,
    atlas_h: int,
    image_filename: str,
    glyphs: Sequence[GlyphRecord],
    kernings: Sequence[Tuple[int, int, int]],
) -> None:
    """Write standard AngelCode BMFont text format (.fnt)."""
    safe_face = face_name.replace('"', "'")
    lines: List[str] = [
        (
            f'info face="{safe_face}" size={font_size} bold=0 italic=0 charset="" '
            f"unicode=1 stretchH=100 smooth=1 aa={oversample} "
            f"padding={spread_px},{spread_px},{spread_px},{spread_px} "
            f"spacing={padding},{padding} outline=0"
        ),
        (
            f"common lineHeight={line_height} base={base} scaleW={atlas_w} scaleH={atlas_h} "
            f"pages=1 packed=0 alphaChnl=0 redChnl=0 greenChnl=0 blueChnl=0"
        ),
        f'page id=0 file="{image_filename}"',
        f"chars count={len(glyphs)}",
    ]

    for g in sorted(glyphs, key=lambda x: x.codepoint):
        lines.append(
            f"char id={g.codepoint:<4d} x={g.atlas_x:<4d} y={g.atlas_y:<4d} "
            f"width={g.width:<3d} height={g.height:<3d} "
            f"xoffset={int(round(g.xoffset)):<4d} yoffset={int(round(g.yoffset)):<4d} "
            f"xadvance={int(round(g.xadvance)):<4d} page=0  chnl=15"
        )

    lines.append(f"kernings count={len(kernings)}")
    for first, second, amount in kernings:
        lines.append(f"kerning first={first} second={second} amount={amount}")

    fnt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_metrics_json(
    json_path: Path,
    face_name: str,
    font_path: str,
    font_size: int,
    oversample: int,
    spread: float,
    padding: int,
    line_height: int,
    base: int,
    ascent: float,
    descent: float,
    atlas_w: int,
    atlas_h: int,
    image_filename: str,
    fnt_filename: str,
    glyphs: Sequence[GlyphRecord],
    kernings: Sequence[Tuple[int, int, int]],
) -> dict:
    """Write engine-friendly JSON descriptor with UV, bearing, and advance metrics."""
    glyph_map: Dict[str, dict] = {}
    for g in sorted(glyphs, key=lambda x: x.codepoint):
        u0 = g.atlas_x / float(atlas_w)
        v0 = g.atlas_y / float(atlas_h)
        u1 = (g.atlas_x + g.width) / float(atlas_w)
        v1 = (g.atlas_y + g.height) / float(atlas_h)
        glyph_map[g.char] = {
            "id": g.codepoint,
            "char": g.char,
            "x": g.atlas_x,
            "y": g.atlas_y,
            "width": g.width,
            "height": g.height,
            "xoffset": round(g.xoffset, 4),
            "yoffset": round(g.yoffset, 4),
            "xadvance": round(g.xadvance, 4),
            "bearing_x": round(g.bearing_x, 4),
            "bearing_y": round(g.bearing_y, 4),
            "u0": round(u0, 6),
            "v0": round(v0, 6),
            "u1": round(u1, 6),
            "v1": round(v1, 6),
            # Bottom-left origin UVs (Unity / OpenGL convention)
            "u0_gl": round(u0, 6),
            "v0_gl": round(1.0 - v1, 6),
            "u1_gl": round(u1, 6),
            "v1_gl": round(1.0 - v0, 6),
        }

    payload = {
        "meta": {
            "format": "sdf-font-atlas/v1",
            "face": face_name,
            "font_file": os.path.basename(font_path),
            "font_size": font_size,
            "oversample": oversample,
            "spread": spread,
            "edge_value": 128,
            "padding": padding,
            "atlas_width": atlas_w,
            "atlas_height": atlas_h,
            "is_pot": is_power_of_two(atlas_w) and is_power_of_two(atlas_h),
            "line_height": line_height,
            "base": base,
            "ascent": round(ascent, 4),
            "descent": round(descent, 4),
            "glyph_count": len(glyphs),
            "kerning_count": len(kernings),
            "atlas_image": image_filename,
            "bmfont_file": fnt_filename,
        },
        "glyphs": glyph_map,
        "kernings": [
            {"first": f, "second": s, "amount": a} for f, s, a in kernings
        ],
    }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


# ---------------------------------------------------------------------------
# Subcommand: generate
# ---------------------------------------------------------------------------

def generate_sdf_atlas(
    font_path: Optional[str],
    out_dir: str,
    name: str = "font_sdf",
    font_size: int = 48,
    oversample: int = 4,
    spread: float = 8.0,
    padding: int = 2,
    charset_spec: str = "ascii",
    max_size: int = 4096,
    font_index: int = 0,
    charset_file: Optional[str] = None,
) -> dict:
    resolved_font = font_path if font_path else discover_system_font()
    if not os.path.isfile(resolved_font):
        raise FileNotFoundError(f"Font file not found: {resolved_font}")

    charset = parse_charset(charset_spec, charset_file=charset_file)
    hi_font = ImageFont.truetype(resolved_font, int(round(font_size * oversample)), index=font_index)
    ascent_hi, descent_hi = hi_font.getmetrics()
    ascent = ascent_hi / float(oversample)
    descent = descent_hi / float(oversample)
    line_height = int(math.ceil(ascent + descent))
    base = int(round(ascent))

    family, style = hi_font.getname()
    face_name = f"{family} {style}".strip() if style and style.lower() != "regular" else family

    glyphs: List[GlyphRecord] = []
    pack_items: List[Tuple[int, int, int]] = []
    for ch in charset:
        g = compute_glyph_sdf(ch, hi_font, oversample, spread, ascent)
        glyphs.append(g)
        if g.sdf is not None and g.width > 0 and g.height > 0:
            pack_items.append((g.codepoint, g.width, g.height))

    atlas_w, atlas_h, placements = pack_pot_atlas(pack_items, padding=padding, max_size=max_size)
    atlas = np.zeros((atlas_h, atlas_w), dtype=np.uint8)

    for g in glyphs:
        if g.codepoint in placements and g.sdf is not None:
            rect = placements[g.codepoint]
            g.atlas_x = rect.x
            g.atlas_y = rect.y
            atlas[rect.y : rect.y + g.height, rect.x : rect.x + g.width] = g.sdf

    kernings = extract_kerning_pairs(charset, hi_font, oversample)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    png_name = f"{name}.png"
    fnt_name = f"{name}.fnt"
    json_name = f"{name}.json"

    png_path = out_path / png_name
    fnt_path = out_path / fnt_name
    json_path = out_path / json_name

    Image.fromarray(atlas, mode="L").save(png_path)
    write_bmfont_fnt(
        fnt_path=fnt_path,
        face_name=face_name,
        font_size=font_size,
        oversample=oversample,
        spread_px=int(math.ceil(spread)),
        padding=padding,
        line_height=line_height,
        base=base,
        atlas_w=atlas_w,
        atlas_h=atlas_h,
        image_filename=png_name,
        glyphs=glyphs,
        kernings=kernings,
    )
    meta_payload = write_metrics_json(
        json_path=json_path,
        face_name=face_name,
        font_path=resolved_font,
        font_size=font_size,
        oversample=oversample,
        spread=spread,
        padding=padding,
        line_height=line_height,
        base=base,
        ascent=ascent,
        descent=descent,
        atlas_w=atlas_w,
        atlas_h=atlas_h,
        image_filename=png_name,
        fnt_filename=fnt_name,
        glyphs=glyphs,
        kernings=kernings,
    )

    return {
        "png_path": str(png_path),
        "fnt_path": str(fnt_path),
        "json_path": str(json_path),
        "meta": meta_payload["meta"],
    }


# ---------------------------------------------------------------------------
# Subcommand: preview (3x SDF shader renderer with AA, outline & drop shadow)
# ---------------------------------------------------------------------------

def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def render_sdf_preview(
    atlas_json_path: str,
    text: str,
    out_png: str,
    scale: float = 3.0,
    outline_px: float = 2.0,
    shadow_offset: Tuple[float, float] = (3.5, 4.0),
    shadow_softness: float = 2.5,
) -> dict:
    """
    Render sample text from an SDF font atlas at arbitrary magnification (default 3x)
    using bilinear SDF sampling + smoothstep AA + outline + soft drop shadow.
    """
    json_p = Path(atlas_json_path)
    data = json.loads(json_p.read_text(encoding="utf-8"))
    meta = data["meta"]
    glyphs = data["glyphs"]
    kern_map = {
        (k["first"], k["second"]): k["amount"] for k in data.get("kernings", [])
    }

    atlas_img_path = json_p.parent / meta["atlas_image"]
    atlas_img = Image.open(atlas_img_path).convert("L")

    spread = float(meta["spread"])
    line_height = float(meta["line_height"])
    edge_val = float(meta.get("edge_value", 128)) / 255.0

    # Measure layout in atlas-space pixels
    lines = text.splitlines() or [text]
    line_widths: List[float] = []
    for line in lines:
        cx = 0.0
        prev_id: Optional[int] = None
        for ch in line:
            g = glyphs.get(ch)
            if g is None:
                continue
            if prev_id is not None:
                cx += kern_map.get((prev_id, g["id"]), 0)
            cx += float(g["xadvance"])
            prev_id = g["id"]
        line_widths.append(cx)

    margin_px = int(math.ceil(max(spread, outline_px + abs(shadow_offset[0]) + shadow_softness) * scale)) + 24
    content_w = int(math.ceil(max(line_widths, default=64.0) * scale))
    content_h = int(math.ceil(len(lines) * line_height * scale))
    canvas_w = max(content_w + 2 * margin_px, 64)
    canvas_h = max(content_h + 2 * margin_px, 64)

    # Composite SDF field onto full-resolution float buffer via bilinear scaling of each glyph
    sdf_buffer = np.zeros((canvas_h, canvas_w), dtype=np.float32)

    for line_idx, line in enumerate(lines):
        cursor_x = 0.0
        line_y = line_idx * line_height
        prev_id = None
        for ch in line:
            g = glyphs.get(ch)
            if g is None:
                continue
            if prev_id is not None:
                cursor_x += kern_map.get((prev_id, g["id"]), 0)
            gw, gh = int(g["width"]), int(g["height"])
            if gw > 0 and gh > 0:
                crop = atlas_img.crop((g["x"], g["y"], g["x"] + gw, g["y"] + gh))
                scaled_w = max(1, int(round(gw * scale)))
                scaled_h = max(1, int(round(gh * scale)))
                # Bilinear magnification mirrors GPU hardware texture sampling
                scaled_crop = crop.resize((scaled_w, scaled_h), resample=Image.Resampling.BILINEAR)
                patch = np.asarray(scaled_crop, dtype=np.float32) / 255.0

                dst_x = int(round(margin_px + (cursor_x + float(g["xoffset"])) * scale))
                dst_y = int(round(margin_px + (line_y + float(g["yoffset"])) * scale))

                # Clip to canvas
                x0 = max(0, dst_x)
                y0 = max(0, dst_y)
                x1 = min(canvas_w, dst_x + scaled_w)
                y1 = min(canvas_h, dst_y + scaled_h)
                if x1 > x0 and y1 > y0:
                    px0 = x0 - dst_x
                    py0 = y0 - dst_y
                    px1 = px0 + (x1 - x0)
                    py1 = py0 + (y1 - y0)
                    # Union of glyph SDFs via element-wise maximum
                    sdf_buffer[y0:y1, x0:x1] = np.maximum(
                        sdf_buffer[y0:y1, x0:x1], patch[py0:py1, px0:px1]
                    )

            cursor_x += float(g["xadvance"])
            prev_id = g["id"]

    # Analytic SDF shading (Valve SIGGRAPH 2007 style):
    # Convert normalized [0,1] SDF to signed distance in output pixels
    # For normalized value v: v=edge_val -> 0; v=1 -> +spread; v=0 -> -spread
    signed_px = np.where(
        sdf_buffer >= edge_val,
        (sdf_buffer - edge_val) / max(1.0 - edge_val, 1e-6) * spread * scale,
        (sdf_buffer - edge_val) / max(edge_val, 1e-6) * spread * scale,
    )

    # Anti-aliasing smoothing half-width (~0.75 screen pixels)
    aa_half = 0.75
    fill_alpha = smoothstep(-aa_half, aa_half, signed_px)

    # Crisp outer outline (in output pixels)
    outline_screen_px = outline_px * scale
    outline_alpha = smoothstep(-outline_screen_px - aa_half, -outline_screen_px + aa_half, signed_px)

    # Soft drop shadow (shifted SDF)
    sdx = int(round(shadow_offset[0] * scale))
    sdy = int(round(shadow_offset[1] * scale))
    shadow_sd = np.full_like(signed_px, -spread * scale)
    src_y0 = max(0, -sdy)
    src_y1 = min(canvas_h, canvas_h - sdy)
    src_x0 = max(0, -sdx)
    src_x1 = min(canvas_w, canvas_w - sdx)
    dst_y0 = max(0, sdy)
    dst_y1 = dst_y0 + (src_y1 - src_y0)
    dst_x0 = max(0, sdx)
    dst_x1 = dst_x0 + (src_x1 - src_x0)
    if dst_y1 > dst_y0 and dst_x1 > dst_x0:
        shadow_sd[dst_y0:dst_y1, dst_x0:dst_x1] = signed_px[src_y0:src_y1, src_x0:src_x1]

    shadow_blur_px = max(1.0, shadow_softness * scale)
    shadow_alpha = smoothstep(-outline_screen_px - shadow_blur_px, -outline_screen_px + shadow_blur_px, shadow_sd) * 0.65

    # Composite layers over dark slate background: bg -> shadow -> outline -> fill
    bg = np.array([22.0, 26.0, 34.0], dtype=np.float32)
    shadow_col = np.array([5.0, 7.0, 12.0], dtype=np.float32)
    outline_col = np.array([25.0, 95.0, 185.0], dtype=np.float32)
    fill_col = np.array([245.0, 248.0, 255.0], dtype=np.float32)

    rgb = np.broadcast_to(bg, (canvas_h, canvas_w, 3)).copy()
    rgb = rgb * (1.0 - shadow_alpha[..., None]) + shadow_col * shadow_alpha[..., None]
    rgb = rgb * (1.0 - outline_alpha[..., None]) + outline_col * outline_alpha[..., None]
    rgb = rgb * (1.0 - fill_alpha[..., None]) + fill_col * fill_alpha[..., None]

    out_img = Image.fromarray(np.clip(np.round(rgb), 0, 255).astype(np.uint8), mode="RGB")
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    out_img.save(out_png)

    return {
        "preview_path": str(out_png),
        "width": canvas_w,
        "height": canvas_h,
        "scale": scale,
        "fill_pixels": int(np.sum(fill_alpha > 0.5)),
        "outline_pixels": int(np.sum((outline_alpha > 0.5) & (fill_alpha <= 0.5))),
        "shadow_pixels": int(np.sum((shadow_alpha > 0.1) & (outline_alpha <= 0.5))),
    }


# ---------------------------------------------------------------------------
# Verification helpers & Subcommand: self-test
# ---------------------------------------------------------------------------

def validate_bmfont_schema(fnt_path: Path, expected_char_count: int) -> dict:
    """Parse and strictly validate AngelCode BMFont text format (.fnt)."""
    text = fnt_path.read_text(encoding="utf-8")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]

    has_info = False
    has_common = False
    has_page = False
    declared_chars = -1
    declared_kernings = -1
    char_lines = 0
    kerning_lines = 0

    required_info = {"face", "size", "unicode", "padding", "spacing"}
    required_common = {"lineHeight", "base", "scaleW", "scaleH", "pages"}
    required_char = {"id", "x", "y", "width", "height", "xoffset", "yoffset", "xadvance", "page", "chnl"}

    kv_re = re.compile(r'(\w+)=(".*?"|\S+)')

    for ln in lines:
        tag = ln.split(None, 1)[0]
        kv = dict(kv_re.findall(ln))
        if tag == "info":
            assert required_info.issubset(kv.keys()), f"Missing info keys: {required_info - set(kv.keys())}"
            has_info = True
        elif tag == "common":
            assert required_common.issubset(kv.keys()), f"Missing common keys: {required_common - set(kv.keys())}"
            has_common = True
        elif tag == "page":
            assert "id" in kv and "file" in kv, "Malformed page tag"
            has_page = True
        elif tag == "chars":
            declared_chars = int(kv["count"])
        elif tag == "char":
            assert required_char.issubset(kv.keys()), f"Missing char keys: {required_char - set(kv.keys())}"
            char_lines += 1
        elif tag == "kernings":
            declared_kernings = int(kv["count"])
        elif tag == "kerning":
            assert {"first", "second", "amount"}.issubset(kv.keys()), "Malformed kerning tag"
            kerning_lines += 1

    assert has_info, "Missing info tag in .fnt"
    assert has_common, "Missing common tag in .fnt"
    assert has_page, "Missing page tag in .fnt"
    assert declared_chars == expected_char_count, (
        f"chars count={declared_chars} != expected {expected_char_count}"
    )
    assert char_lines == declared_chars, f"char lines={char_lines} != declared {declared_chars}"
    assert declared_kernings == kerning_lines, (
        f"kerning lines={kerning_lines} != declared {declared_kernings}"
    )

    return {
        "valid": True,
        "char_count": char_lines,
        "kerning_count": kerning_lines,
    }


def verify_no_overlaps(glyphs: Dict[str, dict], atlas_w: int, atlas_h: int) -> int:
    """Verify zero pairwise overlaps and strict in-bounds placement for all glyphs."""
    rects = [
        (g["id"], g["x"], g["y"], g["width"], g["height"])
        for g in glyphs.values()
        if g["width"] > 0 and g["height"] > 0
    ]
    for gid, x, y, w, h in rects:
        assert 0 <= x and 0 <= y and x + w <= atlas_w and y + h <= atlas_h, (
            f"Glyph {gid} out of atlas bounds"
        )

    overlaps = 0
    n = len(rects)
    for i in range(n):
        _, ax, ay, aw, ah = rects[i]
        for j in range(i + 1, n):
            _, bx, by, bw, bh = rects[j]
            if not (ax + aw <= bx or bx + bw <= ax or ay + ah <= by or by + bh <= ay):
                overlaps += 1
    assert overlaps == 0, f"Detected {overlaps} overlapping glyph rectangles"
    return len(rects)


def verify_sdf_properties(atlas: np.ndarray, glyphs: Dict[str, dict]) -> dict:
    """
    Verify SDF mathematical integrity:
      1. Edge value ~= 128 along the glyph contour (zero-crossing between inside & outside).
      2. Monotonic distance gradient from exterior spread boundary up to stroke center.
    """
    probe_char = "I" if "I" in glyphs and glyphs["I"]["width"] > 0 else "H"
    g = glyphs[probe_char]
    patch = atlas[g["y"] : g["y"] + g["height"], g["x"] : g["x"] + g["width"]].astype(np.float64)

    # Horizontal scanline through vertical center of glyph
    mid_y = patch.shape[0] // 2
    row = patch[mid_y, :]
    peak_idx = int(np.argmax(row))
    peak_val = float(row[peak_idx])
    min_val = float(row.min())

    assert peak_val > 150.0, f"Expected strong interior SDF peak >150, got {peak_val}"
    assert min_val < 40.0, f"Expected low exterior SDF <40, got {min_val}"

    # Left ramp (0 -> peak_idx) must be monotonically non-decreasing (allow 1 LSB quantization)
    left_ramp = row[: peak_idx + 1]
    left_diffs = np.diff(left_ramp)
    left_monotonic = bool(np.all(left_diffs >= -1.0))
    assert left_monotonic, f"Left SDF gradient non-monotonic: min diff {left_diffs.min()}"

    # Right ramp (peak_idx -> end) must be monotonically non-increasing
    right_ramp = row[peak_idx:]
    right_diffs = np.diff(right_ramp)
    right_monotonic = bool(np.all(right_diffs <= 1.0))
    assert right_monotonic, f"Right SDF gradient non-monotonic: max diff {right_diffs.max()}"

    # Measure interpolated contour value across all inside/outside 4-neighbor transitions on 'O' or probe_char
    contour_char = "O" if "O" in glyphs and glyphs["O"]["width"] > 0 else probe_char
    gc = glyphs[contour_char]
    cpatch = atlas[gc["y"] : gc["y"] + gc["height"], gc["x"] : gc["x"] + gc["width"]].astype(np.float64)
    inside_mask = cpatch >= 128.0
    # Pairs of horizontally adjacent pixels straddling the edge
    straddle = inside_mask[:, :-1] != inside_mask[:, 1:]
    assert np.any(straddle), "No contour transitions found on glyph"
    mid_vals = 0.5 * (cpatch[:, :-1][straddle] + cpatch[:, 1:][straddle])
    mean_edge = float(np.mean(mid_vals))
    assert 122.0 <= mean_edge <= 134.0, f"Mean contour edge value {mean_edge:.2f} too far from 128"

    return {
        "probe_glyph": probe_char,
        "contour_glyph": contour_char,
        "mean_contour_edge_value": round(mean_edge, 2),
        "interior_peak_value": round(peak_val, 2),
        "exterior_min_value": round(min_val, 2),
        "left_gradient_monotonic": left_monotonic,
        "right_gradient_monotonic": right_monotonic,
    }


def run_self_test(font_path: Optional[str] = None, keep_dir: Optional[str] = None) -> dict:
    work_dir = keep_dir if keep_dir else tempfile.mkdtemp(prefix="sdf_font_selftest_")
    try:
        gen_res = generate_sdf_atlas(
            font_path=font_path,
            out_dir=work_dir,
            name="font_sdf",
            font_size=48,
            oversample=4,
            spread=8.0,
            padding=2,
            charset_spec="ascii",
            max_size=2048,
        )
        meta = gen_res["meta"]
        atlas_w = int(meta["atlas_width"])
        atlas_h = int(meta["atlas_height"])
        assert is_power_of_two(atlas_w) and is_power_of_two(atlas_h), (
            f"Atlas dimensions {atlas_w}x{atlas_h} are not Power-of-Two"
        )

        json_data = json.loads(Path(gen_res["json_path"]).read_text(encoding="utf-8"))
        placed_count = verify_no_overlaps(json_data["glyphs"], atlas_w, atlas_h)

        atlas_arr = np.asarray(Image.open(gen_res["png_path"]).convert("L"), dtype=np.uint8)
        assert atlas_arr.shape == (atlas_h, atlas_w), "Atlas PNG shape mismatch"

        sdf_metrics = verify_sdf_properties(atlas_arr, json_data["glyphs"])
        fnt_metrics = validate_bmfont_schema(Path(gen_res["fnt_path"]), expected_char_count=95)

        preview_png = str(Path(work_dir) / "preview_3x.png")
        prev_res = render_sdf_preview(
            atlas_json_path=gen_res["json_path"],
            text="SDF Atlas 3x! @#&",
            out_png=preview_png,
            scale=3.0,
            outline_px=2.0,
            shadow_offset=(3.5, 4.0),
            shadow_softness=2.5,
        )
        assert os.path.isfile(preview_png), "Preview PNG was not written"
        assert prev_res["fill_pixels"] > 0, "Preview has zero fill pixels"
        assert prev_res["outline_pixels"] > 0, "Preview has zero outline pixels"
        assert prev_res["shadow_pixels"] > 0, "Preview has zero shadow pixels"

        report = {
            "status": "PASSED",
            "font_face": meta["face"],
            "font_file": meta["font_file"],
            "atlas_width": atlas_w,
            "atlas_height": atlas_h,
            "is_pot": True,
            "glyphs_total": meta["glyph_count"],
            "glyphs_packed": placed_count,
            "overlaps": 0,
            "sdf_verification": sdf_metrics,
            "bmfont_validation": fnt_metrics,
            "preview_3x": {
                "width": prev_res["width"],
                "height": prev_res["height"],
                "scale": prev_res["scale"],
                "fill_pixels": prev_res["fill_pixels"],
                "outline_pixels": prev_res["outline_pixels"],
                "shadow_pixels": prev_res["shadow_pixels"],
            },
        }
        return report
    finally:
        if not keep_dir and os.path.isdir(work_dir):
            shutil.rmtree(work_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Signed Distance Field (SDF) Font Atlas Generator & BMFont/JSON Exporter"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_gen = sub.add_parser("generate", help="Generate SDF atlas PNG, BMFont .fnt, and JSON metrics")
    p_gen.add_argument("--font", default=None, help="Path to .ttf/.otf font (auto-discovers system TTF if omitted)")
    p_gen.add_argument("--out-dir", default="./sdf_font_out", help="Output directory")
    p_gen.add_argument("--name", default="font_sdf", help="Output base filename (default: font_sdf)")
    p_gen.add_argument("--font-size", type=int, default=48, help="Target glyph size in atlas px (default: 48)")
    p_gen.add_argument("--oversample", type=int, default=4, help="Rasterization oversampling factor (default: 4)")
    p_gen.add_argument("--spread", type=float, default=8.0, help="SDF spread radius in atlas px (default: 8.0)")
    p_gen.add_argument("--padding", type=int, default=2, help="Atlas packing gutter in px (default: 2)")
    p_gen.add_argument("--charset", default="ascii", help="Character set string or preset ('ascii', 'ascii-upper', 'ascii+cjk-game')")
    p_gen.add_argument("--charset-file", default=None, help="Optional UTF-8 text file whose unique characters are merged into charset")
    p_gen.add_argument("--font-index", type=int, default=0, help="Font face index inside .ttc collections (e.g. 2 for NotoSansCJK SC)")
    p_gen.add_argument("--max-size", type=int, default=4096, help="Max POT atlas dimension (default: 4096)")

    p_prev = sub.add_parser("preview", help="Render 3x magnified text preview with AA, outline, and drop shadow")
    p_prev.add_argument("--atlas-json", required=True, help="Path to generated font_sdf.json")
    p_prev.add_argument("--text", default="SDF Font 3x!", help="Sample text string to render")
    p_prev.add_argument("--out", default="./sdf_preview.png", help="Output preview PNG path")
    p_prev.add_argument("--scale", type=float, default=3.0, help="Magnification scale factor (default: 3.0)")
    p_prev.add_argument("--outline", type=float, default=2.0, help="Outline width in atlas px (default: 2.0)")
    p_prev.add_argument("--shadow-dx", type=float, default=3.5, help="Drop shadow X offset in atlas px")
    p_prev.add_argument("--shadow-dy", type=float, default=4.0, help="Drop shadow Y offset in atlas px")
    p_prev.add_argument("--shadow-softness", type=float, default=2.5, help="Drop shadow softness in atlas px")

    p_test = sub.add_parser("self-test", help="Run automated SDF atlas verification suite")
    p_test.add_argument("--font", default=None, help="Optional .ttf/.otf font path for self-test")
    p_test.add_argument("--keep-dir", default=None, help="Optional directory to keep test outputs")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "generate":
        res = generate_sdf_atlas(
            font_path=args.font,
            out_dir=args.out_dir,
            name=args.name,
            font_size=args.font_size,
            oversample=args.oversample,
            spread=args.spread,
            padding=args.padding,
            charset_spec=args.charset,
            max_size=args.max_size,
            font_index=args.font_index,
            charset_file=args.charset_file,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.command == "preview":
        res = render_sdf_preview(
            atlas_json_path=args.atlas_json,
            text=args.text,
            out_png=args.out,
            scale=args.scale,
            outline_px=args.outline,
            shadow_offset=(args.shadow_dx, args.shadow_dy),
            shadow_softness=args.shadow_softness,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.command == "self-test":
        report = run_self_test(font_path=args.font, keep_dir=args.keep_dir)
        print("SELF-TEST PASSED")
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
