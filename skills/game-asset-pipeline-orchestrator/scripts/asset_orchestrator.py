#!/usr/bin/env python3
"""
Master Cross-Skill Game Asset Pipeline Orchestrator.

Automatically classifies raw 2D, 3D, HDRI, PBR, UI, VFX, and Audio game assets,
builds deterministic multi-stage execution plans chaining sibling skills under
`skills/`, executes them sequentially, runs `game-asset-qa-gate` at the end,
and emits `pipeline_report.json` + `pipeline_summary.md`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from scipy import ndimage

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tga"}
MESH_EXTS = {".glb", ".gltf", ".obj", ".stl", ".ply"}
AUDIO_EXTS = {".wav", ".mp3", ".ogg", ".flac"}
SUPPORTED_EXTS = IMAGE_EXTS | MESH_EXTS | AUDIO_EXTS

VALID_PROFILES = (
    "auto",
    "pixel",
    "sprite",
    "terrain",
    "pbr",
    "ui",
    "vfx",
    "mesh3d",
    "hdri",
    "sfx",
    "voice",
    "music",
)

# Canonical mapping from sibling skill folder -> primary CLI script relative path
KNOWN_SKILL_SCRIPTS: Dict[str, str] = {
    "ai-pixel-art-fixer": "scripts/pixel_fixer.py",
    "sprite-normal-map-gen": "scripts/sprite_normals.py",
    "ai-spritesheet-stabilizer": "scripts/spritesheet_stabilizer.py",
    "seamless-terrain-tileset": "scripts/terrain_tools.py",
    "pbr-material-extractor": "scripts/pbr_extractor.py",
    "game-ui-icon-pipeline": "scripts/ui_icon_pipeline.py",
    "game-vfx-flipbook-pipeline": "scripts/vfx_pipeline.py",
    "ai-3d-mesh-pipeline": "scripts/mesh_pipeline.py",
    "game-3d-collider-pipeline": "scripts/collider_pipeline.py",
    "game-3d-gltf-optimizer": "scripts/gltf_optimizer.py",
    "game-hdri-skybox-pipeline": "scripts/hdri_skybox_pipeline.py",
    "game-audio-sfx-pipeline": "scripts/game_audio_tools.py",
    "game-voice-dialogue-pipeline": "scripts/voice_pipeline.py",
    "game-asset-qa-gate": "scripts/asset_qa_gate.py",
}


def default_skills_root() -> Path:
    """Locate sibling `skills/` directory relative to this script."""
    return Path(__file__).resolve().parent.parent.parent


def discover_skills(skills_root: Path) -> Dict[str, str]:
    """Auto-discover available sibling skill scripts under `skills_root`."""
    discovered: Dict[str, str] = {}
    if not skills_root.exists():
        return discovered

    for skill_name, rel_script in KNOWN_SKILL_SCRIPTS.items():
        candidate = skills_root / skill_name / rel_script
        if candidate.is_file():
            discovered[skill_name] = str(candidate)

    # Also discover any additional sibling skills with a Python script under scripts/
    for child in sorted(skills_root.iterdir()):
        if not child.is_dir() or child.name in discovered or child.name.startswith("."):
            continue
        scripts_dir = child / "scripts"
        if scripts_dir.is_dir():
            py_files = sorted(
                p for p in scripts_dir.glob("*.py") if not p.name.startswith("_")
            )
            if py_files:
                discovered[child.name] = str(py_files[0])
    return discovered


def collect_assets(input_path: Path) -> List[Path]:
    """Collect supported asset files from a single file or directory."""
    if input_path.is_file():
        return [input_path.resolve()]
    if not input_path.is_dir():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    assets: List[Path] = []
    for root, dirs, files in os.walk(input_path):
        dirs[:] = sorted(
            d for d in dirs if not d.startswith(".") and d not in {"__pycache__"}
        )
        for fname in sorted(files):
            if fname.startswith("."):
                continue
            p = Path(root) / fname
            if p.suffix.lower() in SUPPORTED_EXTS:
                assets.append(p.resolve())
    return assets


def _path_tokens(path: Path) -> List[str]:
    """Extract lowercase alphanumeric tokens from filename and parent folder names."""
    parts = [path.stem] + [p.name for p in list(path.parents)[:2]]
    raw = " ".join(parts).lower()
    return [tok for tok in re.split(r"[^a-z0-9]+", raw) if tok]


def _has_any_cue(tokens: List[str], full_lower: str, cues: Tuple[str, ...]) -> Optional[str]:
    tok_set = set(tokens)
    for cue in cues:
        if cue in tok_set or (len(cue) >= 4 and cue in full_lower):
            return cue
    return None


def _analyze_image(path: Path) -> Dict[str, Any]:
    """Inspect image dimensions, alpha channel, border darkness, and color complexity."""
    with Image.open(path) as img:
        w, h = img.size
        mode = img.mode
        rgba = img.convert("RGBA")
        arr = np.asarray(rgba, dtype=np.uint8)

    alpha = arr[:, :, 3]
    transparent_ratio = float(np.mean(alpha < 250))
    has_alpha = transparent_ratio > 0.01

    rgb = arr[:, :, :3].astype(np.float32)
    luma = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]

    # Sample 4px border luma and center luma for black-BG VFX detection
    bw = max(1, min(4, w // 16, h // 16))
    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[:bw, :] = True
    border_mask[-bw:, :] = True
    border_mask[:, :bw] = True
    border_mask[:, -bw:] = True
    border_luma = float(np.mean(luma[border_mask]))
    center_p95_luma = float(np.percentile(luma[~border_mask], 95)) if np.any(~border_mask) else 0.0

    # Downsampled unique color count to detect retro/pixel palettes
    small = rgba.resize((min(w, 64), min(h, 64)), Image.Resampling.NEAREST)
    small_rgb = np.asarray(small, dtype=np.uint8)[:, :, :3].reshape(-1, 3)
    quant = (small_rgb // 8).astype(np.uint8)
    unique_colors = int(np.unique(quant, axis=0).shape[0])

    return {
        "width": int(w),
        "height": int(h),
        "mode": mode,
        "aspect_ratio": round(w / max(h, 1), 4),
        "has_alpha": has_alpha,
        "transparent_ratio": round(transparent_ratio, 4),
        "border_luma": round(border_luma, 2),
        "center_p95_luma": round(center_p95_luma, 2),
        "unique_quant_colors": unique_colors,
    }


def alpha_bleed_png(path: Path) -> None:
    """Repair transparent border RGB using the same two-pixel ring and
    alpha > 12 reference as the QA gate. Never alter visible pixels or alpha.
    """
    with Image.open(path) as img:
        if img.mode != "RGBA":
            return
        arr = np.array(img, dtype=np.uint8)
    opaque = arr[..., 3] > 12
    ring = ndimage.binary_dilation(opaque, iterations=2) & (arr[..., 3] == 0)
    if np.any(ring):
        nearest = ndimage.distance_transform_edt(~opaque, return_distances=False, return_indices=True)
        arr[ring, :3] = arr[nearest[0][ring], nearest[1][ring], :3]
        Image.fromarray(arr).save(path)


def classify_asset(path: Path, profile_override: str = "auto") -> Dict[str, Any]:
    """Classify a raw asset into a canonical pipeline profile + metadata."""
    ext = path.suffix.lower()
    tokens = _path_tokens(path)
    full_lower = f"{path.parent.name}_{path.stem}".lower()
    reasons: List[str] = []
    meta: Dict[str, Any] = {
        "path": str(path),
        "filename": path.name,
        "extension": ext,
    }

    if ext in IMAGE_EXTS:
        try:
            meta["image"] = _analyze_image(path)
        except Exception as exc:
            meta["image_error"] = str(exc)

    if profile_override != "auto":
        sub_type = profile_override
        if profile_override == "sprite":
            cue = _has_any_cue(tokens, full_lower, ("sheet", "spritesheet", "walk", "run", "idle", "anim"))
            ar = meta.get("image", {}).get("aspect_ratio", 1.0)
            if cue or ar >= 2.5:
                sub_type = "spritesheet"
        elif profile_override == "ui":
            cue = _has_any_cue(tokens, full_lower, ("icon", "icons", "item", "potion", "badge"))
            sub_type = "icon" if cue else "nine_slice"
        reasons.append(f"explicit --profile {profile_override}")
        meta["profile"] = profile_override
        meta["sub_type"] = sub_type
        meta["reasons"] = reasons
        return meta

    # 1. 3D Meshes
    if ext in MESH_EXTS:
        reasons.append(f"3D mesh extension {ext}")
        meta["profile"] = "mesh3d"
        meta["sub_type"] = ext.lstrip(".")
        meta["reasons"] = reasons
        return meta

    # 2. Audio
    if ext in AUDIO_EXTS:
        voice_cue = _has_any_cue(
            tokens, full_lower, ("voice", "npc", "dialogue", "dialog", "speech", "vo", "line", "talk")
        )
        if voice_cue:
            reasons.append(f"audio extension {ext} + voice cue '{voice_cue}'")
            meta["profile"] = "voice"
            meta["sub_type"] = "dialogue"
            meta["reasons"] = reasons
            return meta

        music_cue = _has_any_cue(
            tokens, full_lower, ("bgm", "music", "loop", "ambient", "ambience", "theme", "soundtrack")
        )
        if music_cue:
            reasons.append(f"audio extension {ext} + music/loop cue '{music_cue}'")
            meta["profile"] = "music"
            meta["sub_type"] = "loop"
            meta["reasons"] = reasons
            return meta

        reasons.append(f"audio extension {ext} (default SFX)")
        meta["profile"] = "sfx"
        meta["sub_type"] = "sfx"
        meta["reasons"] = reasons
        return meta

    # 3. Images
    if ext in IMAGE_EXTS:
        img = meta.get("image", {})
        w = img.get("width", 0)
        h = img.get("height", 0)
        ar = img.get("aspect_ratio", 1.0)
        has_alpha = img.get("has_alpha", False)
        border_luma = img.get("border_luma", 128.0)
        center_p95 = img.get("center_p95_luma", 0.0)
        unique_colors = img.get("unique_quant_colors", 999)

        # Cue-based classification (high precision)
        hdri_cue = _has_any_cue(tokens, full_lower, ("hdri", "skybox", "sky", "pano", "panorama", "equirect"))
        if hdri_cue:
            reasons.append(f"image cue '{hdri_cue}'")
            meta.update({"profile": "hdri", "sub_type": "equirectangular", "reasons": reasons})
            return meta

        vfx_cue = _has_any_cue(
            tokens, full_lower, ("vfx", "fx", "fire", "flame", "smoke", "spark", "explosion", "magic", "slash", "particle", "flipbook")
        )
        if vfx_cue:
            reasons.append(f"image cue '{vfx_cue}'")
            meta.update({"profile": "vfx", "sub_type": "black_bg_vfx", "reasons": reasons})
            return meta

        ui_cue = _has_any_cue(
            tokens, full_lower, ("ui", "panel", "button", "btn", "frame", "window", "hud", "9slice", "nine_slice", "icon")
        )
        if ui_cue:
            sub = "icon" if ui_cue == "icon" else "nine_slice"
            reasons.append(f"image cue '{ui_cue}'")
            meta.update({"profile": "ui", "sub_type": sub, "reasons": reasons})
            return meta

        pbr_cue = _has_any_cue(
            tokens, full_lower, ("pbr", "material", "metal", "wood", "brick", "cobble", "plaster", "fabric", "rock", "stone")
        )
        if pbr_cue:
            reasons.append(f"image cue '{pbr_cue}'")
            meta.update({"profile": "pbr", "sub_type": "surface", "reasons": reasons})
            return meta

        terrain_cue = _has_any_cue(
            tokens, full_lower, ("terrain", "tile", "ground", "grass", "dirt", "sand", "gravel", "floor", "seamless")
        )
        if terrain_cue:
            reasons.append(f"image cue '{terrain_cue}'")
            meta.update({"profile": "terrain", "sub_type": "seamless_tile", "reasons": reasons})
            return meta

        sheet_cue = _has_any_cue(
            tokens, full_lower, ("sheet", "spritesheet", "walk", "run", "idle", "attack", "anim")
        )
        if sheet_cue:
            reasons.append(f"image cue '{sheet_cue}'")
            meta.update({"profile": "sprite", "sub_type": "spritesheet", "reasons": reasons})
            return meta

        pixel_cue = _has_any_cue(tokens, full_lower, ("pixel", "pix", "8bit", "16bit", "retro"))
        if pixel_cue:
            reasons.append(f"image cue '{pixel_cue}'")
            meta.update({"profile": "pixel", "sub_type": "pixel_sprite", "reasons": reasons})
            return meta

        # Heuristic fallback when filename is generic
        if not has_alpha and w >= 512 and abs(ar - 2.0) <= 0.05:
            reasons.append(f"opaque 2:1 panorama geometry ({w}x{h})")
            meta.update({"profile": "hdri", "sub_type": "equirectangular", "reasons": reasons})
            return meta

        if ar >= 2.5:
            reasons.append(f"wide horizontal strip aspect ratio ({ar})")
            meta.update({"profile": "sprite", "sub_type": "spritesheet", "reasons": reasons})
            return meta

        if not has_alpha and border_luma < 12.0 and center_p95 > 110.0:
            reasons.append(f"opaque black border (luma={border_luma}) with bright core ({center_p95})")
            meta.update({"profile": "vfx", "sub_type": "black_bg_vfx", "reasons": reasons})
            return meta

        if max(w, h) <= 256 and unique_colors <= 64:
            reasons.append(f"compact sprite ({w}x{h}) with low color count ({unique_colors})")
            meta.update({"profile": "pixel", "sub_type": "pixel_sprite", "reasons": reasons})
            return meta

        if has_alpha:
            reasons.append(f"transparent RGBA image ({w}x{h})")
            meta.update({"profile": "sprite", "sub_type": "single_sprite", "reasons": reasons})
            return meta

        reasons.append(f"opaque texture ({w}x{h}) defaulting to seamless terrain")
        meta.update({"profile": "terrain", "sub_type": "seamless_tile", "reasons": reasons})
        return meta

    reasons.append(f"unsupported extension {ext}")
    meta.update({"profile": "unknown", "sub_type": "unknown", "reasons": reasons})
    return meta


def _make_slug(path: Path, used_slugs: set) -> str:
    base = re.sub(r"[^a-zA-Z0-9_-]+", "_", path.stem).strip("_") or "asset"
    slug = base
    idx = 2
    while slug in used_slugs:
        slug = f"{base}_{idx}"
        idx += 1
    used_slugs.add(slug)
    return slug


def build_asset_plan(
    asset_info: Dict[str, Any],
    asset_out_dir: Path,
    skills: Dict[str, str],
    skip_qa: bool = False,
    native_first: bool = False,
) -> Dict[str, Any]:
    """Build deterministic multi-stage CLI execution plan for one classified asset."""
    py = sys.executable
    src = Path(asset_info["path"])
    stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", src.stem).strip("_") or "asset"
    profile = asset_info["profile"]
    sub_type = asset_info.get("sub_type", profile)

    stages: List[Dict[str, Any]] = []
    missing_skills: List[str] = []
    primary_output: Optional[str] = None
    qa_stage: Optional[Dict[str, Any]] = None
    selection_notes: List[str] = []
    deferred_reason = None
    if profile == "pbr":
        selection_notes.append("Single-image material extraction is an estimate, not measured PBR.")
    if profile == "voice":
        selection_notes.append("Voice mastering is independent of mouth cues; DSP mouth cues are approximate, not speech alignment.")

    def add_stage(
        stage_id: str,
        skill: str,
        args_tail: List[str],
        expected_output: Optional[Path] = None,
        optional: bool = False,
        is_qa: bool = False,
        post_alpha_bleed: bool = False,
    ) -> Optional[Dict[str, Any]]:
        script = skills.get(skill)
        if not script:
            if not optional:
                missing_skills.append(skill)
            return None
        stage = {
            "stage_id": stage_id,
            "skill": skill,
            "script": script,
            "command": [py, script] + args_tail,
            "expected_output": str(expected_output) if expected_output else None,
            "optional": optional,
            "is_qa": is_qa,
            "post_alpha_bleed": post_alpha_bleed,
        }
        stages.append(stage)
        return stage

    if profile == "pixel":
        fixed_png = asset_out_dir / f"{stem}_fixed.png"
        normal_png = asset_out_dir / f"{stem}_normal.png"
        height_png = asset_out_dir / f"{stem}_height.png"
        add_stage(
            "pixel_fix",
            "ai-pixel-art-fixer",
            ["fix", "--input", str(src), "--output", str(fixed_png), "--transparent-bg"],
            expected_output=fixed_png,
            post_alpha_bleed=True,
        )
        add_stage(
            "sprite_normals",
            "sprite-normal-map-gen",
            [
                "generate",
                "--input",
                str(fixed_png),
                "--output",
                str(normal_png),
                "--height-out",
                str(height_png),
            ],
            expected_output=normal_png,
            optional=True,
        )
        primary_output = str(fixed_png)
        if not skip_qa:
            qa_stage = add_stage(
                "qa_gate",
                "game-asset-qa-gate",
                ["check-2d", str(fixed_png), "--asset-hint", "pixel_art", "--pot-policy", "warn"],
                is_qa=True,
            )

    elif profile == "sprite":
        if sub_type == "spritesheet":
            sheet_png = asset_out_dir / f"{stem}_sheet.png"
            gif_out = asset_out_dir / f"{stem}_preview.gif"
            json_out = asset_out_dir / f"{stem}_sheet.json"
            normal_png = asset_out_dir / f"{stem}_normal.png"
            add_stage(
                "spritesheet_stabilize",
                "ai-spritesheet-stabilizer",
                [
                    "stabilize",
                    "--input",
                    str(src),
                    "--output",
                    str(sheet_png),
                    "--remove-bg",
                    "--gif-out",
                    str(gif_out),
                    "--json-out",
                    str(json_out),
                ],
                expected_output=sheet_png,
                post_alpha_bleed=True,
            )
            normal_stage = add_stage(
                "sprite_normals",
                "sprite-normal-map-gen",
                ["generate", "--input", str(sheet_png), "--output", str(normal_png)],
                expected_output=normal_png,
                optional=True,
            )
            if normal_stage:
                normal_stage["frame_metadata"] = str(json_out)
            primary_output = str(sheet_png)
            if not skip_qa:
                qa_stage = add_stage(
                    "qa_gate",
                    "game-asset-qa-gate",
                    ["check-2d", str(sheet_png), "--asset-hint", "spritesheet", "--pot-policy", "warn"],
                    is_qa=True,
                )
        else:
            normal_png = asset_out_dir / f"{stem}_normal.png"
            height_png = asset_out_dir / f"{stem}_height.png"
            spec_png = asset_out_dir / f"{stem}_specular.png"
            add_stage(
                "sprite_normals",
                "sprite-normal-map-gen",
                [
                    "generate",
                    "--input",
                    str(src),
                    "--output",
                    str(normal_png),
                    "--height-out",
                    str(height_png),
                    "--specular-out",
                    str(spec_png),
                ],
                expected_output=normal_png,
            )
            primary_output = str(normal_png)
            if not skip_qa:
                qa_stage = add_stage(
                    "qa_gate",
                    "game-asset-qa-gate",
                    ["check-2d", str(src), "--asset-hint", "sprite", "--pot-policy", "warn"],
                    is_qa=True,
                )

    elif profile == "terrain":
        seamless_png = asset_out_dir / f"{stem}_seamless.png"
        add_stage(
            "terrain_quilt",
            "seamless-terrain-tileset",
            ["quilt", "--input", str(src), "--output", str(seamless_png)],
            expected_output=seamless_png,
        )
        primary_output = str(seamless_png)
        if not skip_qa:
            qa_stage = add_stage(
                "qa_gate",
                "game-asset-qa-gate",
                ["check-2d", str(seamless_png), "--seamless", "--asset-hint", "terrain", "--pot-policy", "warn"],
                is_qa=True,
            )

    elif profile == "pbr" and native_first:
        deferred_reason = "PBR estimation deferred: supply validated material maps or use a specialist tool. No output generated."
    elif profile == "pbr":
        pbr_dir = asset_out_dir / "pbr"
        normal_png = pbr_dir / "normal.png"
        add_stage(
            "pbr_extract",
            "pbr-material-extractor",
            ["extract", str(src), "-o", str(pbr_dir), "--godot-tres", "--unity-mask", "--json"],
            expected_output=pbr_dir,
        )
        primary_output = str(pbr_dir)
        if not skip_qa:
            qa_stage = add_stage(
                "qa_gate",
                "game-asset-qa-gate",
                ["check-2d", str(normal_png), "--normal-map", "--asset-hint", "normal", "--pot-policy", "warn"],
                is_qa=True,
            )

    elif profile == "ui":
        ui_dir = asset_out_dir / "ui"
        if sub_type == "icon":
            add_stage(
                "ui_normalize_icon",
                "game-ui-icon-pipeline",
                ["normalize-icons", str(src), "-o", str(ui_dir)],
                expected_output=ui_dir,
            )
            primary_output = str(ui_dir)
        else:
            panel_png = ui_dir / f"{stem}_9slice.png"
            add_stage(
                "ui_nine_slice",
                "game-ui-icon-pipeline",
                ["nine-slice", str(src), "-o", str(ui_dir), "--name", stem],
                expected_output=panel_png,
            )
            primary_output = str(panel_png)
            if not skip_qa:
                qa_stage = add_stage(
                    "qa_gate",
                    "game-asset-qa-gate",
                    ["check-2d", str(panel_png), "--asset-hint", "ui", "--pot-policy", "ignore"],
                    is_qa=True,
                )

    elif profile == "vfx":
        vfx_png = asset_out_dir / f"{stem}_vfx.png"
        add_stage(
            "vfx_extract_alpha",
            "game-vfx-flipbook-pipeline",
            ["extract-alpha", "--input", str(src), "--output", str(vfx_png)],
            expected_output=vfx_png,
        )
        primary_output = str(vfx_png)
        if not skip_qa:
            qa_stage = add_stage(
                "qa_gate",
                "game-asset-qa-gate",
                ["check-2d", str(vfx_png), "--asset-hint", "vfx", "--pot-policy", "warn"],
                is_qa=True,
            )

    elif profile == "mesh3d":
        clean_glb = asset_out_dir / f"{stem}_clean.glb"
        colliders_dir = asset_out_dir / "colliders"
        opt_dir = asset_out_dir / "optimized"
        opt_glb = opt_dir / "optimized.glb"
        add_stage(
            "mesh_clean",
            "ai-3d-mesh-pipeline",
            [
                "clean",
                str(src),
                str(clean_glb),
                "--preset",
                "godot",
                "--target-height",
                "1.8",
                "--pivot",
                "bottom-center",
                "--min-island-ratio",
                "0.05",
            ],
            expected_output=clean_glb,
        )
        add_stage(
            "collider_decompose",
            "game-3d-collider-pipeline",
            [
                "decompose",
                str(clean_glb),
                "--out-dir",
                str(colliders_dir),
                "--name",
                stem,
                "--engine",
                "all",
                "--format",
                "glb",
            ],
            expected_output=colliders_dir / "colliders.json",
            optional=True,
        )
        opt_stage = add_stage(
            "gltf_optimize",
            "game-3d-gltf-optimizer",
            ["optimize", str(clean_glb), "--output-dir", str(opt_dir)],
            expected_output=opt_glb,
            optional=True,
        )
        final_mesh = opt_glb if opt_stage is not None else clean_glb
        primary_output = str(final_mesh)
        if not skip_qa:
            qa_stage = add_stage(
                "qa_gate",
                "game-asset-qa-gate",
                ["check-3d", str(final_mesh)],
                is_qa=True,
            )

    elif profile == "hdri":
        hdri_dir = asset_out_dir / "hdri"
        add_stage(
            "hdri_convert",
            "game-hdri-skybox-pipeline",
            ["convert", "--input", str(src), "--output-dir", str(hdri_dir)],
            expected_output=hdri_dir / "environment.hdr",
        )
        primary_output = str(hdri_dir / "environment.hdr")

    elif profile == "sfx":
        clean_wav = asset_out_dir / f"{stem}_clean.wav"
        add_stage(
            "audio_clean",
            "game-audio-sfx-pipeline",
            ["clean", "--input", str(src), "--output", str(clean_wav), "--mono"],
            expected_output=clean_wav,
        )
        primary_output = str(clean_wav)
        if not skip_qa:
            qa_stage = add_stage(
                "qa_gate",
                "game-asset-qa-gate",
                ["check-audio", str(clean_wav), "--channel-policy", "mono"],
                is_qa=True,
            )

    elif profile == "music":
        clean_wav = asset_out_dir / f"{stem}_clean.wav"
        loop_wav = asset_out_dir / f"{stem}_loop.wav"
        add_stage(
            "audio_clean",
            "game-audio-sfx-pipeline",
            ["clean", "--input", str(src), "--output", str(clean_wav)],
            expected_output=clean_wav,
        )
        add_stage(
            "audio_loop",
            "game-audio-sfx-pipeline",
            ["loop", "--input", str(clean_wav), "--output", str(loop_wav)],
            expected_output=loop_wav,
        )
        primary_output = str(loop_wav)
        if not skip_qa:
            qa_stage = add_stage(
                "qa_gate",
                "game-asset-qa-gate",
                ["check-audio", str(loop_wav), "--loop"],
                is_qa=True,
            )

    elif profile == "voice":
        master_wav = asset_out_dir / f"{stem}_master.wav"
        lipsync_json = asset_out_dir / f"{stem}_lipsync.json"
        add_stage(
            "voice_master",
            "game-voice-dialogue-pipeline",
            ["master", "-i", str(src), "-o", str(master_wav)],
            expected_output=master_wav,
        )
        if native_first:
            selection_notes.append("Approximate mouth cues skipped; supply validated speech timing if needed.")
        else:
            add_stage(
                "voice_lipsync",
                "game-voice-dialogue-pipeline",
                ["lipsync", "-i", str(master_wav), "-o", str(lipsync_json)],
                expected_output=lipsync_json,
                optional=True,
            )
        primary_output = str(master_wav)
        if not skip_qa:
            qa_stage = add_stage(
                "qa_gate",
                "game-asset-qa-gate",
                [
                    "check-audio",
                    str(master_wav),
                    "--channel-policy",
                    "mono",
                    "--max-leading-silence-ms",
                    "120",
                ],
                is_qa=True,
            )

    return {
        "asset": asset_info,
        "output_dir": str(asset_out_dir),
        "primary_output": primary_output,
        "stages": stages,
        "has_qa_gate": qa_stage is not None,
        "missing_required_skills": missing_skills,
        "selection_notes": selection_notes,
        "deferred_reason": deferred_reason,
    }


def _parse_json_from_stdout(stdout: str) -> Optional[Dict[str, Any]]:
    text = stdout.strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                return None
    return None


def _tail(text: str, max_chars: int = 800) -> str:
    text = text.strip()
    if len(text) <= max_chars:
        return text
    return "...\n" + text[-max_chars:]


def execute_asset_plan(plan: Dict[str, Any], dry_run: bool = False) -> Dict[str, Any]:
    """Execute all stages for a single asset plan and collect structured results."""
    t0 = time.perf_counter()
    out_dir = Path(plan["output_dir"])
    asset_info = plan["asset"]

    if plan.get("deferred_reason") and not dry_run:
        return {
            "asset": asset_info, "output_dir": str(out_dir),
            "primary_output": None, "status": "WARN",
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "deferred_reason": plan["deferred_reason"],
            "selection_notes": plan.get("selection_notes", []),
            "stages": [], "qa_report": None, "artifacts": [],
        }

    if dry_run:
        return {
            "asset": asset_info,
            "selection_notes": plan.get("selection_notes", []),
            "deferred_reason": plan.get("deferred_reason"),
            "output_dir": str(out_dir),
            "primary_output": plan["primary_output"],
            "status": "DRY_RUN",
            "elapsed_sec": 0.0,
            "stages": [
                {
                    "stage_id": st["stage_id"],
                    "skill": st["skill"],
                    "command": st["command"],
                    "expected_output": st["expected_output"],
                    "is_qa": st["is_qa"],
                    "status": "SKIPPED_DRY_RUN",
                }
                for st in plan["stages"]
            ],
            "qa_report": None,
            "artifacts": [],
        }

    if plan["missing_required_skills"]:
        return {
            "asset": asset_info,
            "output_dir": str(out_dir),
            "primary_output": plan["primary_output"],
            "status": "FAIL",
            "error": f"Missing required sibling skills: {plan['missing_required_skills']}",
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "stages": [],
            "qa_report": None,
            "artifacts": [],
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    stage_results: List[Dict[str, Any]] = []
    qa_report: Optional[Dict[str, Any]] = None
    pipeline_failed = False
    pipeline_warned = False
    last_valid_mesh: Optional[str] = None

    for st in plan["stages"]:
        cmd = list(st["command"])

        if st.get("frame_metadata"):
            try:
                meta = json.loads(Path(st["frame_metadata"]).read_text(encoding="utf-8"))
                fw, fh = meta["cell_size"]
                if not all(isinstance(n, int) and n > 0 for n in (fw, fh)):
                    raise ValueError("Invalid cell dimensions")
                cmd.extend(["--frame-size", f"{fw}x{fh}"])
            except (OSError, ValueError, KeyError, TypeError) as exc:
                stage_results.append({
                    "stage_id": st["stage_id"], "skill": st["skill"], "command": cmd,
                    "exit_code": 1, "elapsed_sec": 0.0,
                    "expected_output": st["expected_output"], "output_exists": False,
                    "is_qa": False, "stdout_tail": "", "stderr_tail": str(exc),
                    "status": "FAIL",
                })
                pipeline_warned = True
                continue

        # Dynamic PBR normal map path resolution before QA stage
        if st["is_qa"] and asset_info["profile"] == "pbr":
            pbr_dir = out_dir / "pbr"
            if pbr_dir.is_dir():
                normal_candidates = sorted(pbr_dir.glob("*normal*.png"))
                if normal_candidates:
                    cmd[3] = str(normal_candidates[0])

        # Fallback QA target for mesh3d if optional gltf_optimize did not produce output
        if st["is_qa"] and asset_info["profile"] == "mesh3d":
            if len(cmd) > 3 and not Path(cmd[3]).is_file() and last_valid_mesh:
                cmd[3] = last_valid_mesh

        st_t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True)
        st_elapsed = round(time.perf_counter() - st_t0, 3)

        expected_out = st.get("expected_output")
        out_exists = Path(expected_out).exists() if expected_out else None

        # Post-stage alpha bleed on transparent RGBA sprite outputs to prevent bilinear halos
        if (
            proc.returncode == 0
            and st.get("post_alpha_bleed")
            and expected_out
            and Path(expected_out).is_file()
        ):
            alpha_bleed_png(Path(expected_out))

        if (
            proc.returncode == 0
            and expected_out
            and Path(expected_out).is_file()
            and Path(expected_out).suffix.lower() in MESH_EXTS
        ):
            last_valid_mesh = expected_out

        stage_entry: Dict[str, Any] = {
            "stage_id": st["stage_id"],
            "skill": st["skill"],
            "command": cmd,
            "exit_code": proc.returncode,
            "elapsed_sec": st_elapsed,
            "expected_output": expected_out,
            "output_exists": out_exists,
            "is_qa": st["is_qa"],
            "stdout_tail": _tail(proc.stdout),
            "stderr_tail": _tail(proc.stderr),
        }

        if st["is_qa"]:
            parsed = _parse_json_from_stdout(proc.stdout)
            if parsed is not None:
                qa_report = parsed
                qa_status = parsed.get("status", "FAIL" if proc.returncode != 0 else "PASS")
                stage_entry["status"] = qa_status
                if qa_status == "FAIL":
                    pipeline_failed = True
                elif qa_status == "WARN":
                    pipeline_warned = True
            else:
                stage_entry["status"] = "PASS" if proc.returncode == 0 else "FAIL"
                if proc.returncode != 0:
                    pipeline_failed = True
            stage_results.append(stage_entry)
        else:
            if proc.returncode != 0 or (expected_out is not None and not out_exists):
                stage_entry["status"] = "FAIL"
                stage_results.append(stage_entry)
                if not st.get("optional", False):
                    pipeline_failed = True
                    break
                else:
                    pipeline_warned = True
            else:
                stage_entry["status"] = "PASS"
                if st["stage_id"] == "mesh_clean":
                    parsed = _parse_json_from_stdout(proc.stdout) or {}
                    stage_entry["hole_fill_status"] = parsed.get("pipeline_log", {}).get("hole_fill_status")
                    if parsed.get("status") == "WARN":
                        stage_entry["status"] = "WARN"
                        pipeline_warned = True
                if st["stage_id"] == "gltf_optimize":
                    parsed = _parse_json_from_stdout(proc.stdout) or {}
                    if parsed.get("skipped_primitives"):
                        stage_entry["status"] = "WARN"
                        stage_entry["skipped_primitives"] = parsed["skipped_primitives"]
                        pipeline_warned = True
                stage_results.append(stage_entry)

    artifacts = sorted(str(p) for p in out_dir.rglob("*") if p.is_file())

    if pipeline_failed:
        final_status = "FAIL"
    elif pipeline_warned:
        final_status = "WARN"
    else:
        final_status = "PASS"

    return {
        "asset": asset_info,
        "output_dir": str(out_dir),
        "primary_output": last_valid_mesh or plan["primary_output"],
        "selection_notes": plan.get("selection_notes", []),
        "status": final_status,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "stages": stage_results,
        "qa_report": qa_report,
        "artifacts": artifacts,
    }


def render_summary_markdown(report: Dict[str, Any]) -> str:
    """Render a clean human-readable Markdown summary from pipeline_report.json."""
    summary = report["summary"]
    lines: List[str] = [
        "# Game Asset Pipeline Summary",
        "",
        f"- **Generated**: {report['generated_at']}",
        f"- **Input**: `{report['input_path']}`",
        f"- **Output Directory**: `{report['output_dir']}`",
        f"- **Skills Root**: `{report['skills_root']}` ({len(report['discovered_skills'])} sibling skills discovered)",
        f"- **Mode**: `{'dry-run' if report['dry_run'] else 'execute'}` | **QA Gate**: `{'skipped' if report['skip_qa'] else 'enabled'}`",
        f"- **Totals**: **{summary['total']}** assets — **{summary['passed']} PASS**, **{summary['warned']} WARN**, **{summary['failed']} FAIL** ({summary['elapsed_sec']:.2f}s)",
        "",
        "## Per-Asset Results",
        "",
        "| Asset | Profile | Stages | QA Gate | Status | Time |",
        "| :--- | :--- | :--- | :--- | :--- | ---: |",
    ]

    for item in report["assets"]:
        fname = item["asset"]["filename"]
        profile = item["asset"]["profile"]
        stage_chain = " -> ".join(st["skill"] for st in item["stages"] if not st.get("is_qa"))
        if not stage_chain:
            stage_chain = "(none)"
        qa_status = "SKIPPED"
        if item.get("qa_report"):
            qa_status = item["qa_report"].get("status", "UNKNOWN")
        elif any(st.get("is_qa") for st in item["stages"]):
            qa_st = next(st for st in item["stages"] if st.get("is_qa"))
            qa_status = qa_st.get("status", "UNKNOWN")
        lines.append(
            f"| `{fname}` | `{profile}` | `{stage_chain}` | `{qa_status}` | **{item['status']}** | {item['elapsed_sec']:.2f}s |"
        )

    issues = [it for it in report["assets"] if it["status"] in ("WARN", "FAIL") or it.get("selection_notes")]
    if issues:
        lines.extend(["", "## Warnings & Repair Hints", ""])
        for it in issues:
            lines.append(f"### `{it['asset']['filename']}` ({it['status']})")
            if it.get("error"):
                lines.append(f"- Error: {it['error']}")
            if it.get("deferred_reason"):
                lines.append(f"- Deferred: {it['deferred_reason']}")
            for note in it.get("selection_notes", []):
                lines.append(f"- Selection: {note}")
            qa = it.get("qa_report") or {}
            if qa.get("recommended_skill"):
                lines.append(f"- Recommended Skill: `{qa['recommended_skill']}`")
            if qa.get("repair_command"):
                lines.append(f"- Repair Command: `{qa['repair_command']}`")
            for vio in qa.get("violations", []):
                lines.append(
                    f"- [{vio.get('severity', 'WARN')}] `{vio.get('rule', 'RULE')}`: {vio.get('message', '')}"
                )
            lines.append("")

    return "\n".join(lines) + "\n"


def cmd_inspect(args: argparse.Namespace) -> int:
    skills_root = Path(args.skills_root).resolve() if args.skills_root else default_skills_root()
    skills = discover_skills(skills_root)
    input_path = Path(args.input_path).resolve()
    files = collect_assets(input_path)

    used_slugs: set = set()
    plans = []
    preview_out = Path("<output_dir>")
    for fpath in files:
        info = classify_asset(fpath, profile_override=args.profile)
        slug = _make_slug(fpath, used_slugs)
        plan = build_asset_plan(info, preview_out / slug, skills, skip_qa=args.skip_qa, native_first=args.native_first)
        plans.append(plan)

    payload = {
        "command": "inspect",
        "input_path": str(input_path),
        "skills_root": str(skills_root),
        "discovered_skills": sorted(skills.keys()),
        "asset_count": len(plans),
        "plans": plans,
    }
    print(json.dumps(payload, indent=2))
    return 0


def run_pipeline(
    input_path: Path,
    output_dir: Path,
    profile: str = "auto",
    dry_run: bool = False,
    skip_qa: bool = False,
    skills_root: Optional[Path] = None,
    native_first: bool = False,
) -> Dict[str, Any]:
    t_start = time.perf_counter()
    resolved_skills_root = skills_root.resolve() if skills_root else default_skills_root()
    skills = discover_skills(resolved_skills_root)
    files = collect_assets(input_path.resolve())

    used_slugs: set = set()
    results = []
    for fpath in files:
        info = classify_asset(fpath, profile_override=profile)
        slug = _make_slug(fpath, used_slugs)
        plan = build_asset_plan(info, output_dir.resolve() / slug, skills, skip_qa=skip_qa, native_first=native_first)
        res = execute_asset_plan(plan, dry_run=dry_run)
        results.append(res)

    passed = sum(1 for r in results if r["status"] == "PASS")
    warned = sum(1 for r in results if r["status"] == "WARN")
    failed = sum(1 for r in results if r["status"] == "FAIL")
    dry_count = sum(1 for r in results if r["status"] == "DRY_RUN")

    report = {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "input_path": str(input_path.resolve()),
        "output_dir": str(output_dir.resolve()),
        "skills_root": str(resolved_skills_root),
        "discovered_skills": sorted(skills.keys()),
        "profile_override": profile,
        "dry_run": dry_run,
        "skip_qa": skip_qa,
        "native_first": native_first,
        "summary": {
            "total": len(results),
            "passed": passed,
            "warned": warned,
            "failed": failed,
            "dry_run": dry_count,
            "elapsed_sec": round(time.perf_counter() - t_start, 3),
        },
        "assets": results,
    }

    if not dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)
        report_json_path = output_dir / "pipeline_report.json"
        summary_md_path = output_dir / "pipeline_summary.md"
        report_json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        summary_md_path.write_text(render_summary_markdown(report), encoding="utf-8")
        report["report_json"] = str(report_json_path.resolve())
        report["summary_md"] = str(summary_md_path.resolve())

    return report


def cmd_run(args: argparse.Namespace) -> int:
    skills_root = Path(args.skills_root).resolve() if args.skills_root else None
    report = run_pipeline(
        input_path=Path(args.input_path),
        output_dir=Path(args.output_dir),
        profile=args.profile,
        dry_run=args.dry_run,
        skip_qa=args.skip_qa,
        skills_root=skills_root,
        native_first=args.native_first,
    )
    print(json.dumps(report, indent=2))
    return 0 if report["summary"]["failed"] == 0 else 1


# ---------------------------------------------------------------------------
# Synthetic Asset Generators for End-to-End Self-Test
# ---------------------------------------------------------------------------

def _create_synthetic_pixel_sprite(path: Path) -> None:
    """Create a 16x16 blocky character sprite upscaled 8x to 128x128 on a solid cyan BG."""
    grid = np.zeros((16, 16, 3), dtype=np.uint8)
    bg = np.array([20, 220, 220], dtype=np.uint8)
    grid[:, :] = bg

    outline = np.array([25, 22, 35], dtype=np.uint8)
    armor = np.array([70, 120, 210], dtype=np.uint8)
    skin = np.array([240, 195, 155], dtype=np.uint8)
    gold = np.array([245, 200, 60], dtype=np.uint8)

    grid[2:14, 4:12] = outline
    grid[3:6, 5:11] = skin
    grid[6:12, 5:11] = armor
    grid[7:9, 7:9] = gold
    grid[12:14, 5:7] = outline
    grid[12:14, 9:11] = outline
    grid[12:14, 7:9] = bg

    up = np.repeat(np.repeat(grid, 8, axis=0), 8, axis=1)
    Image.fromarray(up, mode="RGB").save(path)


def _create_synthetic_obj_mesh(path: Path) -> None:
    """Create a watertight 12-sided cylinder pillar (48 faces, scaled 50x, offset) + 1 debris tri."""
    ox, oy, oz = 15.0, 30.0, -10.0
    radius = 12.0
    half_h = 25.0
    n_seg = 12

    verts: List[Tuple[float, float, float]] = []
    # Bottom center (idx 1) and top center (idx 2)
    verts.append((ox, oy - half_h, oz))
    verts.append((ox, oy + half_h, oz))
    # Bottom ring: indices 3 .. 3+n_seg-1
    for i in range(n_seg):
        ang = 2.0 * math.pi * i / n_seg
        verts.append((ox + radius * math.cos(ang), oy - half_h, oz + radius * math.sin(ang)))
    # Top ring: indices 3+n_seg .. 3+2*n_seg-1
    for i in range(n_seg):
        ang = 2.0 * math.pi * i / n_seg
        verts.append((ox + radius * math.cos(ang), oy + half_h, oz + radius * math.sin(ang)))

    faces: List[Tuple[int, int, int]] = []
    b0 = 3
    t0 = 3 + n_seg
    for i in range(n_seg):
        j = (i + 1) % n_seg
        # Bottom cap (outward -Y)
        faces.append((1, b0 + i, b0 + j))
        # Top cap (outward +Y)
        faces.append((2, t0 + j, t0 + i))
        # Side quad (2 tris, outward radial)
        faces.append((b0 + i, t0 + i, t0 + j))
        faces.append((b0 + i, t0 + j, b0 + j))

    # 1 tiny floating debris triangle (< 2.5% of total faces, pruned by ai-3d-mesh-pipeline)
    d0 = len(verts) + 1
    verts.extend([
        (100.0, 100.0, 100.0),
        (100.1, 100.0, 100.0),
        (100.0, 100.1, 100.0),
    ])
    faces.append((d0, d0 + 1, d0 + 2))

    lines = ["# Synthetic AI 3D Mesh with scale/pivot offset and floating debris"]
    for vx, vy, vz in verts:
        lines.append(f"v {vx:.4f} {vy:.4f} {vz:.4f}")
    for a, b, c in faces:
        lines.append(f"f {a} {b} {c}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _create_synthetic_noisy_sfx_wav(path: Path) -> None:
    """Create a stereo 44.1kHz WAV SFX with leading/trailing silence and a decaying hit burst."""
    sr = 44100
    lead_n = int(0.25 * sr)
    body_n = int(0.40 * sr)
    trail_n = int(0.30 * sr)

    rng = np.random.default_rng(42)
    t = np.arange(body_n, dtype=np.float64) / sr
    env = np.exp(-t * 7.5)
    tone = 0.35 * np.sin(2.0 * math.pi * 220.0 * t) + 0.20 * np.sin(2.0 * math.pi * 660.0 * t)
    noise = 0.15 * rng.standard_normal(body_n)
    body = (tone + noise) * env

    lead = 0.0002 * rng.standard_normal(lead_n)
    trail = 0.0002 * rng.standard_normal(trail_n)
    mono = np.concatenate([lead, body, trail])
    mono = np.clip(mono, -0.95, 0.95)

    stereo = np.stack([mono, mono * 0.96], axis=1)
    pcm = (stereo * 32767.0).astype(np.int16)

    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def cmd_self_test(args: argparse.Namespace) -> int:
    skills_root = Path(args.skills_root).resolve() if args.skills_root else default_skills_root()
    tmp_root = Path(tempfile.mkdtemp(prefix="game_asset_orchestrator_selftest_"))
    try:
        raw_dir = tmp_root / "raw_mixed_assets"
        out_dir = tmp_root / "processed_assets"
        raw_dir.mkdir(parents=True, exist_ok=True)

        pixel_path = raw_dir / "hero_pixel_sprite.png"
        mesh_path = raw_dir / "statue_prop.obj"
        sfx_path = raw_dir / "sword_hit_sfx.wav"

        _create_synthetic_pixel_sprite(pixel_path)
        _create_synthetic_obj_mesh(mesh_path)
        _create_synthetic_noisy_sfx_wav(sfx_path)

        report = run_pipeline(
            input_path=raw_dir,
            output_dir=out_dir,
            profile="auto",
            dry_run=False,
            skip_qa=False,
            skills_root=skills_root,
        )

        by_name = {item["asset"]["filename"]: item for item in report["assets"]}
        expected_profiles = {
            "hero_pixel_sprite.png": "pixel",
            "statue_prop.obj": "mesh3d",
            "sword_hit_sfx.wav": "sfx",
        }
        assertions: List[str] = []

        if report["summary"]["total"] != 3:
            assertions.append(f"Expected 3 assets, got {report['summary']['total']}")
        if report["summary"]["failed"] != 0:
            assertions.append(f"Expected 0 failed assets, got {report['summary']['failed']}")

        for fname, exp_prof in expected_profiles.items():
            item = by_name.get(fname)
            if not item:
                assertions.append(f"Missing result for {fname}")
                continue
            if item["asset"]["profile"] != exp_prof:
                assertions.append(
                    f"{fname}: expected profile '{exp_prof}', got '{item['asset']['profile']}'"
                )
            for st in item["stages"]:
                if st["exit_code"] != 0:
                    assertions.append(
                        f"{fname} stage '{st['stage_id']}' ({st['skill']}) exited with code {st['exit_code']}"
                    )
            if not item["artifacts"]:
                assertions.append(f"{fname}: no output artifacts generated")
            if item["qa_report"] is None:
                assertions.append(f"{fname}: missing QA gate report")
            elif item["qa_report"].get("status") == "FAIL":
                assertions.append(f"{fname}: QA gate returned FAIL")

        # Exercise the actual spritesheet route separately, with differently
        # coloured edges and three cells. Verify metadata-driven normal generation
        # and QA rather than only checking that files exist.
        sheet_path = tmp_root / "hero_idle_sheet.png"
        sheet = np.zeros((96, 3 * 64, 4), dtype=np.uint8)
        for i in range(3):
            x = i * 64 + 12
            sheet[12:78, x:x + 20] = [250, 30, 20, 255]
            sheet[12:78, x + 20:x + 40] = [20, 30, 250, 255]
        Image.fromarray(sheet).save(sheet_path)
        sprite_report = run_pipeline(
            input_path=sheet_path, output_dir=tmp_root / "sprite_output",
            profile="sprite", dry_run=False, skip_qa=False, skills_root=skills_root,
        )["assets"][0]
        norm_stage = next(st for st in sprite_report["stages"] if st["stage_id"] == "sprite_normals")
        norm_meta = _parse_json_from_stdout(norm_stage["stdout_tail"])
        if norm_stage["status"] != "PASS" or not norm_meta or norm_meta.get("frames_processed") != 3:
            assertions.append(f"Sprite normals did not process exactly three cells: {norm_stage}")
        if sprite_report["status"] == "FAIL" or not sprite_report["qa_report"]:
            assertions.append(f"Sprite QA did not complete: {sprite_report}")
        elif sprite_report["qa_report"]["metrics"].get("alpha_fringe_ring_pct") != 0.0:
            assertions.append(f"Sprite alpha fringe was not repaired: {sprite_report['qa_report']}")

        # Native-first must not silently pass a material with no generated asset,
        # and must preserve deterministic voice mastering/QA without mouth guesses.
        deferred = run_pipeline(pixel_path, tmp_root / "deferred_pbr", profile="pbr",
                                native_first=True, skills_root=skills_root)["assets"][0]
        if deferred["status"] != "WARN" or deferred["primary_output"] is not None or deferred["artifacts"] or not deferred.get("deferred_reason"):
            assertions.append(f"Native-first PBR not correctly deferred: {deferred}")
        voice_plan = build_asset_plan(classify_asset(sfx_path, profile_override="voice"),
                                      tmp_root / "voice_preview", discover_skills(skills_root),
                                      native_first=True)
        voice_ids = [st["stage_id"] for st in voice_plan["stages"]]
        if voice_ids != ["voice_master", "qa_gate"]:
            assertions.append(f"Native-first voice plan did not preserve mastering and QA: {voice_ids}")

        report_json = out_dir / "pipeline_report.json"
        summary_md = out_dir / "pipeline_summary.md"
        if not report_json.is_file():
            assertions.append("pipeline_report.json was not written")
        if not summary_md.is_file():
            assertions.append("pipeline_summary.md was not written")

        metrics = {
            "skills_root": str(skills_root),
            "discovered_skills_count": len(report["discovered_skills"]),
            "total_assets": report["summary"]["total"],
            "passed": report["summary"]["passed"],
            "warned": report["summary"]["warned"],
            "failed": report["summary"]["failed"],
            "elapsed_sec": report["summary"]["elapsed_sec"],
            "per_asset": {
                fname: {
                    "profile": by_name[fname]["asset"]["profile"],
                    "status": by_name[fname]["status"],
                    "qa_status": (by_name[fname]["qa_report"] or {}).get("status"),
                    "stages_executed": [st["skill"] for st in by_name[fname]["stages"]],
                    "artifact_count": len(by_name[fname]["artifacts"]),
                }
                for fname in expected_profiles
                if fname in by_name
            },
        }

        if assertions:
            print("SELF-TEST FAILED")
            print(json.dumps({"assertions": assertions, "metrics": metrics, "report": report}, indent=2))
            return 1

        print("SELF-TEST PASSED")
        print(json.dumps(metrics, indent=2))
        return 0
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Master Cross-Skill Game Asset Pipeline Orchestrator"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_inspect = sub.add_parser(
        "inspect",
        help="Classify a file or directory and print the JSON routing plan without modifying files",
    )
    p_inspect.add_argument("input_path", help="Input asset file or mixed directory")
    p_inspect.add_argument(
        "--profile",
        choices=VALID_PROFILES,
        default="auto",
        help="Force a specific asset profile instead of auto-classification",
    )
    p_inspect.add_argument("--skip-qa", action="store_true", help="Omit game-asset-qa-gate stage")
    p_inspect.add_argument("--skills-root", default=None, help="Path to sibling skills/ directory")
    p_inspect.add_argument("--native-first", action="store_true", help="Defer PBR estimates and omit approximate voice mouth cues; does not invoke external tools")

    p_run = sub.add_parser(
        "run",
        help="Execute multi-skill pipeline on a file or directory and emit reports",
    )
    p_run.add_argument("input_path", help="Input asset file or mixed directory")
    p_run.add_argument("--output-dir", required=True, help="Output directory for processed assets and reports")
    p_run.add_argument(
        "--profile",
        choices=VALID_PROFILES,
        default="auto",
        help="Force a specific asset profile instead of auto-classification",
    )
    p_run.add_argument("--dry-run", action="store_true", help="Preview plan without executing sibling scripts")
    p_run.add_argument("--skip-qa", action="store_true", help="Skip game-asset-qa-gate at the end")
    p_run.add_argument("--skills-root", default=None, help="Path to sibling skills/ directory")
    p_run.add_argument("--native-first", action="store_true", help="Defer PBR estimates and omit approximate voice mouth cues; does not invoke external tools")

    p_test = sub.add_parser(
        "self-test",
        help="Run end-to-end verification across synthetic 2D pixel, 3D mesh, and WAV SFX assets",
    )
    p_test.add_argument("--skills-root", default=None, help="Path to sibling skills/ directory")

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "inspect":
        return cmd_inspect(args)
    if args.command == "run":
        return cmd_run(args)
    if args.command == "self-test":
        return cmd_self_test(args)
    return 2


if __name__ == "__main__":
    sys.exit(main())
