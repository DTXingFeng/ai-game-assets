#!/usr/bin/env python3
"""
Adaptive Interactive Game Music Stem Slicer & Beat-Grid Transition Pipeline.

Slices AI-generated BGM tracks into sample-accurate, bar-locked seamless horizontal
loops, zero-phase vertical intensity stems, bar-aligned transition stingers, and
engine-ready Godot 4 (AudioStreamInteractive / AudioStreamSynchronized .tres),
FMOD, and Unity transition cue manifests.

Dependencies: Python 3 standard library (wave, json, argparse, math) + numpy + scipy.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import tempfile
import wave
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy import signal


SECTION_NAMES = ["exploration", "combat", "boss", "climax"]


# ---------------------------------------------------------------------------
# WAV I/O (16-bit & 24-bit PCM, pure stdlib wave + numpy)
# ---------------------------------------------------------------------------

def read_wav(path: str | Path) -> Tuple[np.ndarray, int]:
    """Read a 16-bit or 24-bit PCM WAV file into float64 array of shape (N, C) in [-1, 1]."""
    with wave.open(str(path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    elif sampwidth == 3:
        raw_u8 = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        signed = (
            raw_u8[:, 0].astype(np.int32)
            | (raw_u8[:, 1].astype(np.int32) << 8)
            | (raw_u8[:, 2].astype(np.int32) << 16)
        )
        signed = np.where(signed >= 0x800000, signed - 0x1000000, signed)
        data = signed.astype(np.float64) / 8388608.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float64) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

    data = data.reshape(-1, n_channels)
    return data, sr


def write_wav_16bit(path: str | Path, audio: np.ndarray, sr: int) -> np.ndarray:
    """Write float64 (N, C) audio to 16-bit PCM WAV and return the quantized float64 array."""
    if audio.ndim == 1:
        audio = audio[:, None]
    clipped = np.clip(audio, -1.0, 1.0)
    pcm = np.round(clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(pcm.shape[1])
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm.tobytes())
    return pcm.astype(np.float64) / 32768.0


# ---------------------------------------------------------------------------
# Loudness (ITU-R BS.1770-4 K-weighted LUFS), RMS, and 4x True-Peak Limiter
# ---------------------------------------------------------------------------

def _k_weighting_sos(sr: int) -> np.ndarray:
    """Build ITU-R BS.1770-4 K-weighting cascaded biquad filter (high-shelf + RLB high-pass)."""
    # Stage 1: Acoustic head-model high-shelf (+4 dB above ~1681.97 Hz)
    f0 = 1681.974450955533
    G = 3.999843853973347
    Q = 0.7071752369554196
    K = math.tan(math.pi * f0 / sr)
    Vh = 10.0 ** (G / 20.0)
    Vb = Vh ** 0.4996667741545416
    a0 = 1.0 + K / Q + K * K
    b0_1 = (Vh + Vb * K / Q + K * K) / a0
    b1_1 = 2.0 * (K * K - Vh) / a0
    b2_1 = (Vh - Vb * K / Q + K * K) / a0
    a1_1 = 2.0 * (K * K - 1.0) / a0
    a2_1 = (1.0 - K / Q + K * K) / a0

    # Stage 2: Revised Low-frequency B-curve (RLB) high-pass (~38.14 Hz)
    f0_hp = 38.13547087602444
    Q_hp = 0.5003270373238773
    K_hp = math.tan(math.pi * f0_hp / sr)
    a0_hp = 1.0 + K_hp / Q_hp + K_hp * K_hp
    b0_2 = 1.0 / a0_hp
    b1_2 = -2.0 / a0_hp
    b2_2 = 1.0 / a0_hp
    a1_2 = 2.0 * (K_hp * K_hp - 1.0) / a0_hp
    a2_2 = (1.0 - K_hp / Q_hp + K_hp * K_hp) / a0_hp

    return np.array([
        [b0_1, b1_1, b2_1, 1.0, a1_1, a2_1],
        [b0_2, b1_2, b2_2, 1.0, a1_2, a2_2],
    ], dtype=np.float64)


def measure_lufs(audio: np.ndarray, sr: int) -> float:
    """Compute integrated ITU-R BS.1770-4 K-weighted loudness (LUFS)."""
    if audio.ndim == 1:
        audio = audio[:, None]
    sos = _k_weighting_sos(sr)
    weighted = signal.sosfilt(sos, audio, axis=0)

    # 400 ms gating blocks with 75% overlap (100 ms hop)
    block_len = max(1, int(round(0.4 * sr)))
    hop = max(1, int(round(0.1 * sr)))
    n = weighted.shape[0]

    if n < block_len:
        mean_sq = float(np.sum(np.mean(weighted ** 2, axis=0)))
        return -0.691 + 10.0 * math.log10(max(mean_sq, 1e-12))

    block_powers: List[float] = []
    for start in range(0, n - block_len + 1, hop):
        blk = weighted[start : start + block_len]
        # Stereo/mono channel weights = 1.0
        power = float(np.sum(np.mean(blk ** 2, axis=0)))
        block_powers.append(power)

    powers = np.asarray(block_powers, dtype=np.float64)
    # Absolute gate at -70 LUFS
    abs_thresh = 10.0 ** ((-70.0 + 0.691) / 10.0)
    gated = powers[powers > abs_thresh]
    if gated.size == 0:
        return -70.0

    # Relative gate at -10 LU below ungated mean
    rel_thresh = float(np.mean(gated)) * (10.0 ** (-10.0 / 10.0))
    rel_gated = gated[gated > rel_thresh]
    if rel_gated.size == 0:
        rel_gated = gated

    mean_power = float(np.mean(rel_gated))
    return -0.691 + 10.0 * math.log10(max(mean_power, 1e-12))


def measure_rms_db(audio: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(audio ** 2)))
    return 20.0 * math.log10(max(rms, 1e-12))


def measure_true_peak_dbtp(audio: np.ndarray, oversample: int = 4) -> float:
    """Measure 4x oversampled True Peak in dBTP."""
    if audio.ndim == 1:
        audio = audio[:, None]
    if audio.shape[0] < 16:
        peak = float(np.max(np.abs(audio)))
    else:
        up = signal.resample_poly(audio, oversample, 1, axis=0)
        peak = max(float(np.max(np.abs(audio))), float(np.max(np.abs(up))))
    return 20.0 * math.log10(max(peak, 1e-12))


def soft_true_peak_limit(audio: np.ndarray, ceiling_dbtp: float = -1.0) -> np.ndarray:
    """Apply zero-latency soft-knee limiting + 4x true-peak ceiling enforcement."""
    ceiling = 10.0 ** (ceiling_dbtp / 20.0)
    # Leave tiny headroom (0.05 dB) so 16-bit PCM quantization never nudges over ceiling
    safe_ceiling = ceiling * (10.0 ** (-0.05 / 20.0))
    knee_thresh = safe_ceiling * 0.85

    abs_x = np.abs(audio)
    over = abs_x > knee_thresh
    out = audio.copy()
    if np.any(over):
        headroom = safe_ceiling - knee_thresh
        excess = (abs_x[over] - knee_thresh) / max(headroom, 1e-9)
        shaped = knee_thresh + headroom * np.tanh(excess)
        out[over] = np.sign(audio[over]) * shaped

    # Verify 4x oversampled true peak and apply uniform safety trim if inter-sample peak exceeds
    tp_db = measure_true_peak_dbtp(out, oversample=4)
    if tp_db > ceiling_dbtp - 0.02:
        trim = 10.0 ** ((ceiling_dbtp - 0.05 - tp_db) / 20.0)
        out = out * trim
    return out


def normalize_lufs_and_limit(
    audio: np.ndarray,
    sr: int,
    target_lufs: float = -14.0,
    ceiling_dbtp: float = -1.0,
) -> np.ndarray:
    """Normalize integrated loudness to target_lufs with soft true-peak limiting."""
    cur_lufs = measure_lufs(audio, sr)
    if cur_lufs <= -69.5:
        return soft_true_peak_limit(audio, ceiling_dbtp=ceiling_dbtp)

    gain_db = target_lufs - cur_lufs
    # Clamp extreme gain boosts on sparse stems
    gain_db = max(-24.0, min(24.0, gain_db))
    scaled = audio * (10.0 ** (gain_db / 20.0))
    return soft_true_peak_limit(scaled, ceiling_dbtp=ceiling_dbtp)


# ---------------------------------------------------------------------------
# Click-Free Seamless Loop Slicing & Seam Polishing
# ---------------------------------------------------------------------------

def polish_loop_seam(seg: np.ndarray, seam_samples: int = 64) -> np.ndarray:
    """
    Guarantee zero step discontinuity across the loop wrap boundary (seg[-1] -> seg[0])
    using a symmetric ~1.5 ms raised-cosine boundary match.
    """
    out = seg.copy()
    n = out.shape[0]
    m = min(seam_samples, n // 8)
    if m < 2:
        return out
    mid = 0.5 * (out[0] + out[-1])
    w = 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, m)))[:, None]
    out[:m] += (mid - out[0]) * w
    out[-m:] += (mid - out[-1]) * w[::-1]
    return out


def slice_seamless_loop(
    audio: np.ndarray,
    start: int,
    length: int,
    xfade_samples: int,
) -> np.ndarray:
    """
    Extract an exact `length`-sample segment starting at `start` and apply an
    equal-power sin/cos loop-tail wraparound crossfade so the loop wraps with
    0 click discontinuity.
    """
    n = audio.shape[0]
    end = start + length
    if end <= n:
        seg = audio[start:end].copy()
    else:
        seg = np.zeros((length, audio.shape[1]), dtype=np.float64)
        avail = max(0, n - start)
        if avail > 0:
            seg[:avail] = audio[start : start + avail]

    xf = min(xfade_samples, length // 8)
    if xf >= 4:
        t = np.linspace(0.0, 1.0, xf, endpoint=False)[:, None]
        fade_in = np.sin(0.5 * np.pi * t)
        fade_out = np.cos(0.5 * np.pi * t)

        if end + xf <= n:
            # Ideal case: wrap the real trailing audio after bar end into the loop start
            tail = audio[end : end + xf]
            seg[:xf] = seg[:xf] * fade_in + tail * fade_out
        else:
            # End-of-file fallback: blend trailing samples if any + mirrored decay
            tail = np.zeros((xf, audio.shape[1]), dtype=np.float64)
            extra = max(0, n - end)
            if extra > 0:
                tail[: min(extra, xf)] = audio[end : end + min(extra, xf)]
            else:
                # Smoothly wrap from the segment's own pre-end decay
                tail = seg[-xf:] * np.linspace(1.0, 0.0, xf)[:, None]
            seg[:xf] = seg[:xf] * fade_in + tail * fade_out

    return polish_loop_seam(seg, seam_samples=min(64, max(8, xf // 4)))


def measure_loop_boundary_delta(loop_audio: np.ndarray) -> Tuple[float, float]:
    """Return (max_abs_delta, delta_db) across the loop wrap boundary (last -> first sample)."""
    delta = float(np.max(np.abs(loop_audio[0] - loop_audio[-1])))
    delta_db = 20.0 * math.log10(max(delta, 1e-12))
    return delta, delta_db


# ---------------------------------------------------------------------------
# Zero-Phase Vertical Intensity Stems & Transition Stinger
# ---------------------------------------------------------------------------

def generate_vertical_stems(
    base_loop: np.ndarray,
    sr: int,
    target_lufs: float = -14.0,
    ceiling_dbtp: float = -1.0,
) -> Dict[str, np.ndarray]:
    """
    Generate 3 phase-aligned vertical intensity stems of strictly identical sample length
    using zero-phase Linkwitz-Riley (cascaded 2nd-order Butterworth sosfiltfilt) shaping:
      - stem_low_ambient:  warm sub-bass + ambient pad foundation (< 450 Hz + gentle low-mid)
      - stem_mid_rhythm:   adds harmonic body & rhythmic groove (< 2800 Hz + mid presence)
      - stem_high_full:    full-spectrum high-energy combat layer (+ air sparkle > 2500 Hz)
    """
    nyq = 0.5 * sr
    fc_low = min(450.0, nyq * 0.45) / nyq
    fc_mid = min(2800.0, nyq * 0.75) / nyq
    fc_high = min(2500.0, nyq * 0.75) / nyq

    # 2nd-order Butterworth applied forward+backward via sosfiltfilt == LR4 (0 deg phase shift)
    sos_lp_low = signal.butter(2, fc_low, btype="lowpass", output="sos")
    sos_bp_mid = signal.butter(2, [fc_low, fc_mid], btype="bandpass", output="sos")
    sos_lp_mid = signal.butter(2, fc_mid, btype="lowpass", output="sos")
    sos_hp_air = signal.butter(2, fc_high, btype="highpass", output="sos")

    low_band = signal.sosfiltfilt(sos_lp_low, base_loop, axis=0)
    mid_band = signal.sosfiltfilt(sos_bp_mid, base_loop, axis=0)
    low_mid = signal.sosfiltfilt(sos_lp_mid, base_loop, axis=0)
    air_band = signal.sosfiltfilt(sos_hp_air, base_loop, axis=0)

    # Build the 3 vertical layers (all strictly linear zero-phase combinations of base_loop)
    stem_low = low_band + 0.18 * mid_band
    stem_mid = low_mid + 0.20 * mid_band
    stem_high = base_loop + 0.22 * air_band

    # Normalize each stem consistently so crossfading/layering has predictable gain staging
    # Low ambient sits slightly softer (-16 LUFS), mid at -15 LUFS, high at target_lufs (-14 LUFS)
    stems_raw = {
        "stem_low_ambient": (stem_low, target_lufs - 2.0),
        "stem_mid_rhythm": (stem_mid, target_lufs - 1.0),
        "stem_high_full": (stem_high, target_lufs),
    }

    stems_out: Dict[str, np.ndarray] = {}
    for name, (arr, lufs_tgt) in stems_raw.items():
        normed = normalize_lufs_and_limit(arr, sr, target_lufs=lufs_tgt, ceiling_dbtp=ceiling_dbtp)
        # Re-polish seam after filtering so every vertical stem loops click-free
        normed = polish_loop_seam(normed, seam_samples=64)
        normed = soft_true_peak_limit(normed, ceiling_dbtp=ceiling_dbtp)
        stems_out[name] = normed

    return stems_out


def measure_phase_lag_samples(ref: np.ndarray, target: np.ndarray, max_lag: int = 256) -> int:
    """Estimate sample phase lag between two stems via normalized cross-correlation."""
    a = np.mean(ref, axis=1) if ref.ndim == 2 else ref
    b = np.mean(target, axis=1) if target.ndim == 2 else target
    # Use a central slice up to 65536 samples for fast exact lag check
    n = min(len(a), len(b), 65536)
    start = max(0, (min(len(a), len(b)) - n) // 2)
    a_seg = a[start : start + n] - np.mean(a[start : start + n])
    b_seg = b[start : start + n] - np.mean(b[start : start + n])

    corr = signal.correlate(b_seg, a_seg, mode="full", method="fft")
    lags = signal.correlation_lags(len(b_seg), len(a_seg), mode="full")
    mask = np.abs(lags) <= max_lag
    best_idx = int(np.argmax(corr[mask]))
    return int(lags[mask][best_idx])


def generate_transition_stinger(
    base_loop: np.ndarray,
    sr: int,
    samples_per_bar: int,
    stinger_bars: float = 1.0,
    target_lufs: float = -14.0,
    ceiling_dbtp: float = -1.0,
) -> np.ndarray:
    """
    Generate a bar-aligned transition stinger (default 1 bar) with crisp downbeat impact
    and clean exponential decay to 0.0 at the bar boundary.
    """
    stinger_len = max(1, int(round(samples_per_bar * stinger_bars)))
    if base_loop.shape[0] >= stinger_len:
        src = base_loop[:stinger_len].copy()
    else:
        reps = int(math.ceil(stinger_len / base_loop.shape[0]))
        src = np.tile(base_loop, (reps, 1))[:stinger_len]

    t = np.linspace(0.0, 1.0, stinger_len, endpoint=False)[:, None]
    attack_n = max(1, int(round(0.005 * sr)))
    env = np.exp(-3.8 * t)
    env[:attack_n] *= np.linspace(0.0, 1.0, attack_n)[:, None]
    # Guarantee exact zero at the very end of the bar
    tail_n = max(1, int(round(0.03 * sr)))
    env[-tail_n:] *= 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, tail_n)))[:, None]

    # Subtle sub-impact reinforcement on downbeat (110 Hz -> 55 Hz pitch drop)
    dur = stinger_len / sr
    time_s = np.linspace(0.0, dur, stinger_len, endpoint=False)
    phase = 2.0 * np.pi * (55.0 * time_s + 55.0 * (1.0 - np.exp(-6.0 * time_s)) / 6.0)
    impact = (0.25 * np.sin(phase) * np.exp(-5.0 * time_s))[:, None]

    stinger = src * env + impact
    stinger = normalize_lufs_and_limit(stinger, sr, target_lufs=target_lufs, ceiling_dbtp=ceiling_dbtp)
    # Enforce zero endpoints for clean one-shot stinger trigger
    stinger[0] = 0.0
    stinger[-1] = 0.0
    return stinger


# ---------------------------------------------------------------------------
# Godot 4.3+ .tres Exporters (AudioStreamInteractive & AudioStreamSynchronized)
# ---------------------------------------------------------------------------

def build_godot_interactive_tres(
    loop_entries: List[Dict],
    stinger_file: str,
    bpm: float,
    beats_per_bar: int,
    bars_per_section: int,
    res_prefix: str = "res://audio/music/",
) -> str:
    """
    Generate a Godot 4.3+ AudioStreamInteractive .tres resource with bar-aligned
    transitions (TRANSITION_FROM_TIME_NEXT_BAR = 2, TRANSITION_TO_TIME_START = 1,
    FADE_CROSS = 3) and transition stinger filler clip.
    """
    prefix = res_prefix.rstrip("/") + "/"
    total_clips = len(loop_entries) + 1  # horizontal loops + stinger filler clip
    load_steps = total_clips + 1
    beat_count = bars_per_section * beats_per_bar

    lines: List[str] = [
        f'[gd_resource type="AudioStreamInteractive" load_steps={load_steps} format=3]',
        "",
    ]

    for idx, entry in enumerate(loop_entries, start=1):
        lines.append(
            f'[ext_resource type="AudioStream" path="{prefix}{entry["file"]}" id="{idx}_{entry["name"]}"]'
        )
    stinger_ext_id = f"{total_clips}_stinger"
    lines.append(
        f'[ext_resource type="AudioStream" path="{prefix}{stinger_file}" id="{stinger_ext_id}"]'
    )
    lines.append("")
    lines.append("[resource]")
    lines.append(f"clip_count = {total_clips}")

    for idx, entry in enumerate(loop_entries):
        ext_id = f"{idx + 1}_{entry['name']}"
        lines.append(f'clip_{idx}/name = &"{entry["name"]}"')
        lines.append(f'clip_{idx}/stream = ExtResource("{ext_id}")')
        lines.append(f"clip_{idx}/auto_advance = 0")

    stinger_idx = len(loop_entries)
    lines.append(f'clip_{stinger_idx}/name = &"transition_stinger"')
    lines.append(f'clip_{stinger_idx}/stream = ExtResource("{stinger_ext_id}")')
    lines.append(f"clip_{stinger_idx}/auto_advance = 0")
    lines.append("initial_clip = 0")

    # Bar-aligned transition table:
    # from_time: 2 = TRANSITION_FROM_TIME_NEXT_BAR
    # to_time:   1 = TRANSITION_TO_TIME_START
    # fade_mode: 3 = FADE_CROSS
    lines.append("_transitions = {")
    lines.append("Vector2i(-1, -1): {")
    lines.append('"fade_beats": 1.0,')
    lines.append('"fade_mode": 3,')
    lines.append(f'"filler_clip": {stinger_idx},')
    lines.append('"from_time": 2,')
    lines.append('"to_time": 1,')
    lines.append('"use_filler_clip": true')
    lines.append("}")
    lines.append("}")
    lines.append(f"metadata/bpm = {bpm:.2f}")
    lines.append(f"metadata/beats_per_bar = {beats_per_bar}")
    lines.append(f"metadata/bars_per_section = {bars_per_section}")
    lines.append(f"metadata/beat_count = {beat_count}")
    lines.append("")
    return "\n".join(lines)


def build_godot_synchronized_tres(
    stem_entries: List[Dict],
    bpm: float,
    beats_per_bar: int,
    bars_per_section: int,
    res_prefix: str = "res://audio/music/",
) -> str:
    """
    Generate a Godot 4.3+ AudioStreamSynchronized .tres resource for phase-locked
    vertical intensity layering (low_ambient -> mid_rhythm -> high_full).
    """
    prefix = res_prefix.rstrip("/") + "/"
    load_steps = len(stem_entries) + 1
    beat_count = bars_per_section * beats_per_bar

    lines: List[str] = [
        f'[gd_resource type="AudioStreamSynchronized" load_steps={load_steps} format=3]',
        "",
    ]
    for idx, entry in enumerate(stem_entries, start=1):
        lines.append(
            f'[ext_resource type="AudioStream" path="{prefix}{entry["file"]}" id="{idx}_{entry["name"]}"]'
        )
    lines.append("")
    lines.append("[resource]")
    lines.append(f"stream_count = {len(stem_entries)}")
    for idx, entry in enumerate(stem_entries):
        vol_db = 0.0 if idx == 0 else -60.0
        lines.append(f'stream_{idx}/stream = ExtResource("{idx + 1}_{entry["name"]}")')
        lines.append(f"stream_{idx}/volume = {vol_db:.1f}")
    lines.append(f"metadata/bpm = {bpm:.2f}")
    lines.append(f"metadata/beats_per_bar = {beats_per_bar}")
    lines.append(f"metadata/beat_count = {beat_count}")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Core Pipeline: slice
# ---------------------------------------------------------------------------

def run_slice(
    input_path: str | Path,
    output_dir: str | Path,
    bpm: float = 120.0,
    beats_per_bar: int = 4,
    bars_per_section: int = 4,
    target_lufs: float = -14.0,
    crossfade_ms: float = 25.0,
    stinger_bars: float = 1.0,
    res_prefix: str = "res://audio/music/",
) -> Dict:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    audio, sr = read_wav(input_path)
    n_samples, n_channels = audio.shape

    samples_per_beat = sr * 60.0 / bpm
    samples_per_bar = int(round(samples_per_beat * beats_per_bar))
    section_samples = bars_per_section * samples_per_bar
    xfade_samples = int(round(sr * crossfade_ms / 1000.0))

    num_sections = max(1, n_samples // section_samples)
    loop_entries: List[Dict] = []
    first_loop_audio: np.ndarray | None = None

    for i in range(num_sections):
        start = i * section_samples
        sec_name = SECTION_NAMES[i] if i < len(SECTION_NAMES) else f"section_{i + 1:02d}"
        filename = f"loop_{i + 1:02d}.wav"

        seg = slice_seamless_loop(audio, start, section_samples, xfade_samples)
        seg = normalize_lufs_and_limit(seg, sr, target_lufs=target_lufs, ceiling_dbtp=-1.0)
        seg = polish_loop_seam(seg, seam_samples=64)
        seg = soft_true_peak_limit(seg, ceiling_dbtp=-1.0)

        q_seg = write_wav_16bit(out_dir / filename, seg, sr)
        if first_loop_audio is None:
            first_loop_audio = q_seg

        delta, delta_db = measure_loop_boundary_delta(q_seg)
        loop_entries.append({
            "name": sec_name,
            "file": filename,
            "samples": int(q_seg.shape[0]),
            "duration_sec": round(q_seg.shape[0] / sr, 6),
            "bars": int(bars_per_section),
            "beat_count": int(bars_per_section * beats_per_bar),
            "lufs": round(measure_lufs(q_seg, sr), 2),
            "rms_db": round(measure_rms_db(q_seg), 2),
            "true_peak_dbtp": round(measure_true_peak_dbtp(q_seg), 2),
            "loop_boundary_delta": round(delta, 6),
            "loop_boundary_delta_db": round(delta_db, 2),
        })

    assert first_loop_audio is not None

    # Vertical intensity stems (phase-aligned, strictly identical length to loop_01)
    stems = generate_vertical_stems(
        first_loop_audio, sr, target_lufs=target_lufs, ceiling_dbtp=-1.0
    )
    intensity_map = {
        "stem_low_ambient": "low_intensity",
        "stem_mid_rhythm": "mid_intensity",
        "stem_high_full": "high_intensity",
    }
    stem_entries: List[Dict] = []
    quantized_stems: Dict[str, np.ndarray] = {}

    for stem_name, stem_arr in stems.items():
        filename = f"{stem_name}.wav"
        q_stem = write_wav_16bit(out_dir / filename, stem_arr, sr)
        quantized_stems[stem_name] = q_stem

    ref_stem = quantized_stems["stem_high_full"]
    for stem_name, q_stem in quantized_stems.items():
        delta, delta_db = measure_loop_boundary_delta(q_stem)
        lag = measure_phase_lag_samples(ref_stem, q_stem)
        stem_entries.append({
            "name": stem_name,
            "intensity_layer": intensity_map[stem_name],
            "file": f"{stem_name}.wav",
            "samples": int(q_stem.shape[0]),
            "duration_sec": round(q_stem.shape[0] / sr, 6),
            "lufs": round(measure_lufs(q_stem, sr), 2),
            "rms_db": round(measure_rms_db(q_stem), 2),
            "true_peak_dbtp": round(measure_true_peak_dbtp(q_stem), 2),
            "phase_lag_samples": int(lag),
            "loop_boundary_delta": round(delta, 6),
            "loop_boundary_delta_db": round(delta_db, 2),
        })

    # Bar-aligned transition stinger
    stinger_file = "stinger_transition.wav"
    stinger_arr = generate_transition_stinger(
        first_loop_audio,
        sr,
        samples_per_bar=samples_per_bar,
        stinger_bars=stinger_bars,
        target_lufs=target_lufs,
        ceiling_dbtp=-1.0,
    )
    q_stinger = write_wav_16bit(out_dir / stinger_file, stinger_arr, sr)
    stinger_info = {
        "file": stinger_file,
        "samples": int(q_stinger.shape[0]),
        "duration_sec": round(q_stinger.shape[0] / sr, 6),
        "bars": float(stinger_bars),
        "lufs": round(measure_lufs(q_stinger, sr), 2),
        "rms_db": round(measure_rms_db(q_stinger), 2),
        "true_peak_dbtp": round(measure_true_peak_dbtp(q_stinger), 2),
    }

    # Export Godot 4 .tres resources
    interactive_tres_path = out_dir / "adaptive_music.tres"
    interactive_tres_path.write_text(
        build_godot_interactive_tres(
            loop_entries=loop_entries,
            stinger_file=stinger_file,
            bpm=bpm,
            beats_per_bar=beats_per_bar,
            bars_per_section=bars_per_section,
            res_prefix=res_prefix,
        ),
        encoding="utf-8",
    )

    sync_tres_path = out_dir / "adaptive_stems_sync.tres"
    sync_tres_path.write_text(
        build_godot_synchronized_tres(
            stem_entries=stem_entries,
            bpm=bpm,
            beats_per_bar=beats_per_bar,
            bars_per_section=bars_per_section,
            res_prefix=res_prefix,
        ),
        encoding="utf-8",
    )

    # Bar transition cue timestamps for FMOD & Unity AudioSource.PlayScheduled
    bar_duration_sec = samples_per_bar / sr
    fmod_cues_sec = [round(b * bar_duration_sec, 6) for b in range(bars_per_section + 1)]
    unity_cue_samples = [int(b * samples_per_bar) for b in range(bars_per_section + 1)]

    manifest = {
        "pipeline": "game-adaptive-music-stems",
        "source_file": str(Path(input_path).name),
        "sample_rate": int(sr),
        "channels": int(n_channels),
        "bpm": float(bpm),
        "beats_per_bar": int(beats_per_bar),
        "bars_per_section": int(bars_per_section),
        "samples_per_beat": round(samples_per_beat, 4),
        "samples_per_bar": int(samples_per_bar),
        "section_samples": int(section_samples),
        "bar_duration_sec": round(bar_duration_sec, 6),
        "section_duration_sec": round(section_samples / sr, 6),
        "target_lufs": float(target_lufs),
        "true_peak_ceiling_dbtp": -1.0,
        "horizontal_loops": loop_entries,
        "vertical_stems": stem_entries,
        "stinger": stinger_info,
        "engine_exports": {
            "godot_interactive_tres": "adaptive_music.tres",
            "godot_synchronized_tres": "adaptive_stems_sync.tres",
            "godot_transition_mode": "TRANSITION_FROM_TIME_NEXT_BAR (2)",
            "fmod_transition_cues_sec": fmod_cues_sec,
            "unity_bar_cue_samples": unity_cue_samples,
        },
    }

    manifest_path = out_dir / "music_stems_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


# ---------------------------------------------------------------------------
# Self-Test Synthesizer & Automated Verifier
# ---------------------------------------------------------------------------

def synthesize_test_bgm(
    sr: int = 44100,
    bpm: float = 120.0,
    beats_per_bar: int = 4,
    total_bars: int = 8,
    extra_tail_sec: float = 0.5,
) -> np.ndarray:
    """
    Synthesize a 120 BPM stereo multi-layer musical track across 8 bars (+ tail):
      - Layer 1: Sub-bass (A1 55 Hz -> F1 43.65 Hz -> C2 65.41 Hz -> G1 49.0 Hz)
      - Layer 2: Stereo warm chord pad (Am -> F -> C -> G triads, 220-660 Hz)
      - Layer 3: Rhythmic percussion (4-on-the-floor kick, beats 2 & 4 snare, 8th hi-hats)
    """
    samples_per_beat = sr * 60.0 / bpm
    samples_per_bar = int(round(samples_per_beat * beats_per_bar))
    total_samples = total_bars * samples_per_bar + int(round(extra_tail_sec * sr))
    t = np.arange(total_samples, dtype=np.float64) / sr

    # Chord progression per bar (repeats every 4 bars)
    bass_freqs = [55.0, 43.65, 65.41, 49.0]
    chords = [
        [220.0, 261.63, 329.63],  # Am
        [174.61, 220.0, 261.63],  # F
        [261.63, 329.63, 392.00], # C
        [196.00, 246.94, 293.66], # G
    ]

    left = np.zeros(total_samples, dtype=np.float64)
    right = np.zeros(total_samples, dtype=np.float64)

    rng = np.random.default_rng(42)
    # Pre-filter noise for snare & hi-hat
    white = rng.standard_normal(total_samples)
    sos_hat = signal.butter(2, 6000.0 / (0.5 * sr), btype="highpass", output="sos")
    sos_snare = signal.butter(2, [400.0 / (0.5 * sr), 4500.0 / (0.5 * sr)], btype="bandpass", output="sos")
    hat_noise = signal.sosfilt(sos_hat, white)
    snare_noise = signal.sosfilt(sos_snare, white)

    total_bars_with_tail = total_bars + 1
    for bar_idx in range(total_bars_with_tail):
        b_start = bar_idx * samples_per_bar
        if b_start >= total_samples:
            break
        b_end = min(total_samples, b_start + samples_per_bar)
        seg_len = b_end - b_start
        tb = np.arange(seg_len, dtype=np.float64) / sr

        # Sub-bass with gentle bar envelope
        f_bass = bass_freqs[bar_idx % 4]
        bass_env = 0.85 + 0.15 * np.sin(2.0 * np.pi * (bpm / 60.0) * tb)
        bass = 0.32 * np.sin(2.0 * np.pi * f_bass * tb) * bass_env

        # Lush stereo chord pad (slight L/R detune)
        pad_l = np.zeros(seg_len, dtype=np.float64)
        pad_r = np.zeros(seg_len, dtype=np.float64)
        for cf in chords[bar_idx % 4]:
            pad_l += 0.11 * np.sin(2.0 * np.pi * (cf * 0.998) * tb) + 0.04 * np.sin(2.0 * np.pi * (2.0 * cf) * tb)
            pad_r += 0.11 * np.sin(2.0 * np.pi * (cf * 1.002) * tb) + 0.04 * np.sin(2.0 * np.pi * (2.0 * cf) * tb)

        # Higher energy on bars 4..7 (combat section)
        intensity = 1.0 if bar_idx < 4 else 1.35
        left[b_start:b_end] += bass + pad_l * intensity
        right[b_start:b_end] += bass + pad_r * intensity

        # Percussion on beat / 8th-note grid
        for eighth in range(beats_per_bar * 2):
            pos = b_start + int(round(eighth * samples_per_beat * 0.5))
            if pos >= total_samples:
                break

            # Kick on every beat (even 8ths)
            if eighth % 2 == 0:
                k_len = min(int(0.18 * sr), total_samples - pos)
                tk = np.arange(k_len, dtype=np.float64) / sr
                k_phase = 2.0 * np.pi * (48.0 * tk + 110.0 * (1.0 - np.exp(-28.0 * tk)) / 28.0)
                kick = 0.45 * np.sin(k_phase) * np.exp(-16.0 * tk) * intensity
                left[pos : pos + k_len] += kick
                right[pos : pos + k_len] += kick

            # Snare on beats 2 & 4 (8ths 2 and 6)
            if eighth in (2, 6):
                s_len = min(int(0.16 * sr), total_samples - pos)
                ts = np.arange(s_len, dtype=np.float64) / sr
                snare_body = 0.22 * np.sin(2.0 * np.pi * 195.0 * ts) * np.exp(-22.0 * ts)
                snare_snap = 0.25 * snare_noise[pos : pos + s_len] * np.exp(-24.0 * ts)
                snare = (snare_body + snare_snap) * intensity
                left[pos : pos + s_len] += snare
                right[pos : pos + s_len] += snare

            # Hi-hat on every 8th note
            h_len = min(int(0.06 * sr), total_samples - pos)
            th = np.arange(h_len, dtype=np.float64) / sr
            hat = 0.14 * hat_noise[pos : pos + h_len] * np.exp(-55.0 * th) * intensity
            left[pos : pos + h_len] += hat * 0.9
            right[pos : pos + h_len] += hat * 1.1

    stereo = np.stack([left, right], axis=1)
    # Keep comfortable synthesis headroom before pipeline normalization
    peak = float(np.max(np.abs(stereo)))
    if peak > 0.85:
        stereo = stereo * (0.85 / peak)
    return stereo


def run_self_test(keep_dir: str | None = None) -> int:
    tmp_created = keep_dir is None
    work_dir = Path(tempfile.mkdtemp(prefix="adaptive_music_selftest_")) if tmp_created else Path(keep_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    try:
        sr = 44100
        bpm = 120.0
        beats_per_bar = 4
        bars_per_section = 4
        expected_samples_per_bar = int(round(sr * 60.0 / bpm * beats_per_bar))
        expected_section_samples = bars_per_section * expected_samples_per_bar

        src_wav = work_dir / "synth_120bpm_8bars.wav"
        out_dir = work_dir / "out"
        synth = synthesize_test_bgm(sr=sr, bpm=bpm, beats_per_bar=beats_per_bar, total_bars=8)
        write_wav_16bit(src_wav, synth, sr)

        manifest = run_slice(
            input_path=src_wav,
            output_dir=out_dir,
            bpm=bpm,
            beats_per_bar=beats_per_bar,
            bars_per_section=bars_per_section,
            target_lufs=-14.0,
        )

        # 1. Verify exact sample count == bars * samples_per_bar for all loops
        assert len(manifest["horizontal_loops"]) == 2, f"Expected 2 loops, got {len(manifest['horizontal_loops'])}"
        for loop in manifest["horizontal_loops"]:
            assert loop["samples"] == expected_section_samples, (
                f"Loop {loop['file']} sample count {loop['samples']} != {expected_section_samples}"
            )
            assert loop["loop_boundary_delta"] < 0.01, (
                f"Loop {loop['file']} boundary delta {loop['loop_boundary_delta']} >= 0.01"
            )
            assert loop["true_peak_dbtp"] <= -1.0, (
                f"Loop {loop['file']} true peak {loop['true_peak_dbtp']} dBTP > -1.0 dBTP"
            )

        # 2. Verify all 3 vertical stems have identical length, zero phase drift, click-free, <= -1.0 dBTP
        stem_lengths = {s["samples"] for s in manifest["vertical_stems"]}
        assert len(manifest["vertical_stems"]) == 3, "Expected 3 vertical intensity stems"
        assert stem_lengths == {expected_section_samples}, f"Stem lengths mismatch: {stem_lengths}"
        for stem in manifest["vertical_stems"]:
            assert stem["phase_lag_samples"] == 0, (
                f"Stem {stem['file']} phase lag {stem['phase_lag_samples']} != 0"
            )
            assert stem["loop_boundary_delta"] < 0.01, (
                f"Stem {stem['file']} boundary delta {stem['loop_boundary_delta']} >= 0.01"
            )
            assert stem["true_peak_dbtp"] <= -1.0, (
                f"Stem {stem['file']} true peak {stem['true_peak_dbtp']} dBTP > -1.0 dBTP"
            )

        # 3. Verify stinger length == 1 bar and peak <= -1.0 dBTP
        stinger = manifest["stinger"]
        assert stinger["samples"] == expected_samples_per_bar, (
            f"Stinger sample count {stinger['samples']} != {expected_samples_per_bar}"
        )
        assert stinger["true_peak_dbtp"] <= -1.0, (
            f"Stinger true peak {stinger['true_peak_dbtp']} dBTP > -1.0 dBTP"
        )

        # 4. Verify Godot 4 .tres structure
        tres_text = (out_dir / "adaptive_music.tres").read_text(encoding="utf-8")
        for token in [
            '[gd_resource type="AudioStreamInteractive"',
            "clip_count = 3",
            'clip_0/name = &"exploration"',
            'clip_1/name = &"combat"',
            'clip_2/name = &"transition_stinger"',
            '"from_time": 2',
            '"to_time": 1',
            '"fade_mode": 3',
            "metadata/bpm = 120.00",
            "metadata/beat_count = 16",
        ]:
            assert token in tres_text, f"Missing expected Godot .tres token: {token}"

        sync_text = (out_dir / "adaptive_stems_sync.tres").read_text(encoding="utf-8")
        for token in [
            '[gd_resource type="AudioStreamSynchronized"',
            "stream_count = 3",
            "stream_0/volume = 0.0",
            "metadata/bpm = 120.00",
        ]:
            assert token in sync_text, f"Missing expected Godot sync .tres token: {token}"

        summary = {
            "status": "PASS",
            "bpm": bpm,
            "samples_per_bar": expected_samples_per_bar,
            "section_samples": expected_section_samples,
            "horizontal_loops": manifest["horizontal_loops"],
            "vertical_stems": manifest["vertical_stems"],
            "stinger": manifest["stinger"],
            "godot_interactive_tres_verified": True,
            "godot_synchronized_tres_verified": True,
        }
        print("SELF-TEST PASSED")
        print(json.dumps(summary, indent=2))
        return 0
    finally:
        if tmp_created and work_dir.exists():
            shutil.rmtree(work_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Adaptive Interactive Game Music Stem Slicer & Beat-Grid Transition Pipeline."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_slice = sub.add_parser("slice", help="Slice a BGM WAV into bar-locked loops, vertical stems, stinger, and Godot .tres.")
    p_slice.add_argument("input_wav", help="Path to input PCM WAV track (16-bit or 24-bit).")
    p_slice.add_argument("--output-dir", required=True, help="Directory to write stems, loops, .tres, and manifest.")
    p_slice.add_argument("--bpm", type=float, default=120.0, help="Track tempo in BPM (default: 120.0).")
    p_slice.add_argument("--beats-per-bar", type=int, default=4, help="Beats per bar / time signature numerator (default: 4).")
    p_slice.add_argument("--bars-per-section", type=int, default=4, help="Number of bars per horizontal loop section (default: 4).")
    p_slice.add_argument("--target-lufs", type=float, default=-14.0, help="Target integrated loudness in LUFS (default: -14.0).")
    p_slice.add_argument("--crossfade-ms", type=float, default=25.0, help="Equal-power loop-tail wraparound crossfade in ms (default: 25.0).")
    p_slice.add_argument("--stinger-bars", type=float, default=1.0, help="Transition stinger duration in bars (default: 1.0).")
    p_slice.add_argument("--res-prefix", default="res://audio/music/", help="Godot res:// path prefix for .tres ExtResource entries.")

    p_test = sub.add_parser("self-test", help="Run built-in 120 BPM synthesis & verification test suite.")
    p_test.add_argument("--keep-dir", default=None, help="Optional directory to keep self-test artifacts.")

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "slice":
        manifest = run_slice(
            input_path=args.input_wav,
            output_dir=args.output_dir,
            bpm=args.bpm,
            beats_per_bar=args.beats_per_bar,
            bars_per_section=args.bars_per_section,
            target_lufs=args.target_lufs,
            crossfade_ms=args.crossfade_ms,
            stinger_bars=args.stinger_bars,
            res_prefix=args.res_prefix,
        )
        print(json.dumps(manifest, indent=2))
        return 0

    if args.command == "self-test":
        return run_self_test(keep_dir=args.keep_dir)

    return 1


if __name__ == "__main__":
    sys.exit(main())
