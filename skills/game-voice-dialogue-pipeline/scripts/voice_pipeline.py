#!/usr/bin/env python3
"""
Game Voice & NPC Dialogue Batch Mastering + Lip-Sync Timing Pipeline.

Zero-ML, pure-DSP pipeline (numpy, scipy, wave) for converting raw AI TTS voice lines
(ElevenLabs, Fish Audio, Kokoro, CosyVoice, etc.) into broadcast-consistent game
dialogue WAVs and Rhubarb-compatible Preston Blair viseme JSON timelines for Godot/Unity.

Subcommands:
  master     Clean, gate, trim, LUFS-normalize, and true-peak-limit a single voice line.
  lipsync    Estimate Preston Blair visemes (X/A/B/C/D/E/F) in Rhubarb-compatible JSON.
  batch      Batch-master a directory of voice lines and optionally emit lip-sync JSONs.
  self-test  Run end-to-end synthetic speech verification and print JSON metrics.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import signal
from scipy.ndimage import maximum_filter1d


EPS = 1e-12
VALID_VISEMES = ("X", "A", "B", "C", "D", "E", "F")
SUPPORTED_AUDIO_EXTS = {".wav", ".mp3", ".ogg", ".flac", ".m4a", ".aac"}


# ---------------------------------------------------------------------------
# Audio I/O (native 16/24-bit WAV via wave + optional ffmpeg decode fallback)
# ---------------------------------------------------------------------------

def _decode_with_ffmpeg(input_path: Path) -> Tuple[np.ndarray, int]:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(
            f"Unsupported non-WAV format '{input_path.suffix}' and ffmpeg is not installed."
        )
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        cmd = [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(input_path),
            "-acodec",
            "pcm_s16le",
            str(tmp_path),
        ]
        subprocess.run(cmd, check=True)
        return load_wav(tmp_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def load_wav(path: Path) -> Tuple[np.ndarray, int]:
    """Load WAV (or non-WAV via ffmpeg) into float64 array shaped (n_samples, n_channels) in [-1, 1]."""
    path = Path(path)
    if path.suffix.lower() != ".wav":
        return _decode_with_ffmpeg(path)

    with wave.open(str(path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    elif sampwidth == 3:
        raw_bytes = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        signed = (
            raw_bytes[:, 0].astype(np.int32)
            | (raw_bytes[:, 1].astype(np.int32) << 8)
            | (raw_bytes[:, 2].astype(np.int32) << 16)
        )
        signed = np.where(signed >= 0x800000, signed - 0x1000000, signed)
        data = signed.astype(np.float64) / 8388608.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float64) / 2147483648.0
    elif sampwidth == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

    if n_channels > 1:
        data = data.reshape(-1, n_channels)
    else:
        data = data.reshape(-1, 1)
    return data, sr


def save_wav(path: Path, audio: np.ndarray, sr: int, bit_depth: int = 16) -> None:
    """Save float64 audio in [-1, 1] to PCM WAV (16-bit or 24-bit)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if audio.ndim == 1:
        audio = audio[:, np.newaxis]
    n_channels = audio.shape[1]
    clipped = np.clip(audio, -1.0, 1.0)

    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(n_channels)
        wf.setframerate(sr)
        if bit_depth == 16:
            wf.setsampwidth(2)
            pcm = np.round(clipped * 32767.0).astype(np.int16)
            wf.writeframes(pcm.tobytes())
        elif bit_depth == 24:
            wf.setsampwidth(3)
            pcm = np.round(clipped * 8388607.0).astype(np.int32).reshape(-1)
            b0 = (pcm & 0xFF).astype(np.uint8)
            b1 = ((pcm >> 8) & 0xFF).astype(np.uint8)
            b2 = ((pcm >> 16) & 0xFF).astype(np.uint8)
            packed = np.stack([b0, b1, b2], axis=-1).tobytes()
            wf.writeframes(packed)
        else:
            raise ValueError(f"Unsupported bit_depth: {bit_depth} (use 16 or 24)")


def to_mono(audio: np.ndarray) -> np.ndarray:
    """Downmix (n_samples, n_channels) or (n_samples,) to 1D float64 mono."""
    if audio.ndim == 1:
        return audio.astype(np.float64, copy=True)
    if audio.shape[1] == 1:
        return audio[:, 0].astype(np.float64, copy=True)
    return np.mean(audio, axis=1, dtype=np.float64)


# ---------------------------------------------------------------------------
# ITU-R BS.1770-4 / BS.1770-5 K-Weighted LUFS & True Peak Metering
# ---------------------------------------------------------------------------

def _k_weighting_biquads(sr: int) -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]:
    """
    Compute ITU-R BS.1770-4/5 2-stage K-weighting biquad filters for any sample rate
    using Brecht De Man's analytical bilinear transform equations (matches BS.1770 exact
    48 kHz coefficients to machine precision).
    """
    # Stage 1: Acoustic head-effect high-shelf (+4 dB above ~1.68 kHz)
    f0_hs = 1681.974450955533
    g_hs = 3.999843853973347
    q_hs = 0.7071752369554196
    k_hs = math.tan(math.pi * f0_hs / sr)
    vh = 10.0 ** (g_hs / 20.0)
    vb = vh ** 0.4996667741545416
    a0_hs = 1.0 + k_hs / q_hs + k_hs * k_hs
    b_hs = np.array([
        (vh + vb * k_hs / q_hs + k_hs * k_hs) / a0_hs,
        2.0 * (k_hs * k_hs - vh) / a0_hs,
        (vh - vb * k_hs / q_hs + k_hs * k_hs) / a0_hs,
    ], dtype=np.float64)
    a_hs = np.array([
        1.0,
        2.0 * (k_hs * k_hs - 1.0) / a0_hs,
        (1.0 - k_hs / q_hs + k_hs * k_hs) / a0_hs,
    ], dtype=np.float64)

    # Stage 2: RLB (Revised Low-frequency B-curve) high-pass (~38.14 Hz)
    f0_hp = 38.13547087602444
    q_hp = 0.5003270373238773
    k_hp = math.tan(math.pi * f0_hp / sr)
    a0_hp = 1.0 + k_hp / q_hp + k_hp * k_hp
    b_hp = np.array([1.0, -2.0, 1.0], dtype=np.float64)
    a_hp = np.array([
        1.0,
        2.0 * (k_hp * k_hp - 1.0) / a0_hp,
        (1.0 - k_hp / q_hp + k_hp * k_hp) / a0_hp,
    ], dtype=np.float64)

    return (b_hs, a_hs), (b_hp, a_hp)


def apply_k_weighting(x: np.ndarray, sr: int) -> np.ndarray:
    """Apply ITU-R BS.1770 K-weighting cascade to a 1D signal."""
    (b_hs, a_hs), (b_hp, a_hp) = _k_weighting_biquads(sr)
    y = signal.lfilter(b_hs, a_hs, x)
    y = signal.lfilter(b_hp, a_hp, y)
    return y


def measure_lufs(audio: np.ndarray, sr: int) -> float:
    """
    Measure ITU-R BS.1770-4/5 integrated gated loudness in LUFS.
    Supports mono (1D) or multichannel (N, C) audio; falls back to ungated block
    energy if audio is shorter than 400 ms.
    """
    if audio.ndim == 1:
        channels = [audio]
    else:
        channels = [audio[:, c] for c in range(audio.shape[1])]

    n_samples = len(channels[0])
    if n_samples == 0:
        return -70.0

    # K-weight each channel (channel weight G_i = 1.0 for mono/stereo/L/R/C)
    weighted = [apply_k_weighting(ch, sr) for ch in channels]

    block_len = int(round(0.400 * sr))
    hop_len = int(round(0.100 * sr))

    if n_samples < block_len:
        # Short voice bark fallback (< 400 ms)
        z = sum(float(np.mean(ch * ch)) for ch in weighted)
        return -0.691 + 10.0 * math.log10(max(z, EPS))

    n_blocks = 1 + (n_samples - block_len) // hop_len
    block_energies = np.zeros(n_blocks, dtype=np.float64)
    for idx in range(n_blocks):
        s = idx * hop_len
        e = s + block_len
        block_energies[idx] = sum(float(np.mean(ch[s:e] ** 2)) for ch in weighted)

    block_lufs = -0.691 + 10.0 * np.log10(np.maximum(block_energies, EPS))

    # Stage 1: Absolute gate at -70 LUFS
    abs_mask = block_lufs > -70.0
    if not np.any(abs_mask):
        return -70.0

    z_abs_mean = float(np.mean(block_energies[abs_mask]))
    gamma_r = -0.691 + 10.0 * math.log10(max(z_abs_mean, EPS)) - 10.0

    # Stage 2: Relative gate at gamma_r
    rel_mask = abs_mask & (block_lufs > gamma_r)
    if not np.any(rel_mask):
        return -0.691 + 10.0 * math.log10(max(z_abs_mean, EPS))

    z_rel_mean = float(np.mean(block_energies[rel_mask]))
    return -0.691 + 10.0 * math.log10(max(z_rel_mean, EPS))


def measure_true_peak_dbtp(audio: np.ndarray, oversample: int = 4) -> float:
    """Measure ITU-R BS.1770 Annex 2 true-peak level in dBTP using 4x polyphase oversampling."""
    if audio.size == 0:
        return -120.0
    if audio.ndim == 1:
        up = signal.resample_poly(audio, oversample, 1)
        peak = float(np.max(np.abs(up)))
    else:
        peak = 0.0
        for c in range(audio.shape[1]):
            up = signal.resample_poly(audio[:, c], oversample, 1)
            peak = max(peak, float(np.max(np.abs(up))))
    return 20.0 * math.log10(max(peak, EPS))


# ---------------------------------------------------------------------------
# Voice Mastering Chain
# ---------------------------------------------------------------------------

def highpass_filter(x: np.ndarray, sr: int, cutoff_hz: float = 80.0, order: int = 4) -> np.ndarray:
    """Remove DC offset and sub-vocal rumble using a zero-phase Butterworth high-pass filter."""
    x = x - float(np.mean(x))
    nyq = 0.5 * sr
    norm_cutoff = min(max(cutoff_hz / nyq, 1e-4), 0.99)
    sos = signal.butter(order, norm_cutoff, btype="highpass", output="sos")
    if len(x) > 3 * (2 * order + 1):
        return signal.sosfiltfilt(sos, x)
    return signal.sosfilt(sos, x)


def adaptive_soft_gate(
    x: np.ndarray,
    sr: int,
    margin_db: float = 8.0,
    range_db: float = -24.0,
    knee_db: float = 6.0,
    attack_ms: float = 5.0,
    release_ms: float = 80.0,
) -> Tuple[np.ndarray, float]:
    """
    Adaptive noise-floor downward expander / soft noise gate.
    Estimates noise floor from the 15th percentile of 20 ms frame RMS values,
    then smoothly attenuates below (noise_floor + margin_db) up to range_db.
    """
    n = len(x)
    win = max(int(round(0.020 * sr)), 16)
    hop = max(int(round(0.010 * sr)), 8)
    if n <= win:
        return x.copy(), -70.0

    # Short-time frame RMS
    n_frames = 1 + (n - win) // hop
    frame_rms = np.empty(n_frames, dtype=np.float64)
    for i in range(n_frames):
        seg = x[i * hop : i * hop + win]
        frame_rms[i] = math.sqrt(float(np.mean(seg * seg)) + EPS)
    frame_db = 20.0 * np.log10(np.maximum(frame_rms, EPS))

    noise_floor_db = float(np.percentile(frame_db, 15))
    speech_ref_db = float(np.percentile(frame_db, 95))
    # Cap threshold so we never gate into active speech
    threshold_db = min(noise_floor_db + margin_db, speech_ref_db - 12.0)

    # Soft-knee downward expansion gain per frame
    half_knee = knee_db / 2.0
    gain_db = np.zeros(n_frames, dtype=np.float64)
    for i, lvl in enumerate(frame_db):
        diff = lvl - threshold_db
        if diff >= half_knee:
            g = 0.0
        elif diff <= -half_knee:
            # 4:1 downward expansion clamped to range_db
            g = max(range_db, 3.5 * diff)
        else:
            # Smooth quadratic transition inside knee
            t = (half_knee - diff) / max(knee_db, EPS)
            g = max(range_db, -1.75 * knee_db * t * t)
        gain_db[i] = g

    # Attack/release envelope smoothing on gain_db
    hop_s = hop / sr
    atk_coeff = math.exp(-hop_s / max(attack_ms / 1000.0, 1e-4))
    rel_coeff = math.exp(-hop_s / max(release_ms / 1000.0, 1e-4))
    smooth_gain_db = np.empty_like(gain_db)
    cur = gain_db[0]
    for i, target in enumerate(gain_db):
        if target > cur:
            # Opening gate (attack)
            cur = atk_coeff * cur + (1.0 - atk_coeff) * target
        else:
            # Closing gate (release)
            cur = rel_coeff * cur + (1.0 - rel_coeff) * target
        smooth_gain_db[i] = cur

    frame_centers = np.arange(n_frames) * hop + win * 0.5
    sample_idx = np.arange(n, dtype=np.float64)
    sample_gain_db = np.interp(sample_idx, frame_centers, smooth_gain_db)
    sample_gain = np.power(10.0, sample_gain_db / 20.0)
    return x * sample_gain, noise_floor_db


def trim_dead_silence(
    x: np.ndarray,
    sr: int,
    trim_db: float = -42.0,
    breath_pad_ms: float = 40.0,
    fade_ms: float = 10.0,
) -> Tuple[np.ndarray, float, float]:
    """
    Trim leading and trailing dead silence below trim_db (on normalized audio)
    while preserving a configurable breath pad and cosine de-click micro-fades.
    Returns (trimmed_audio, trimmed_lead_s, trimmed_trail_s).
    """
    n = len(x)
    win = max(int(round(0.010 * sr)), 16)
    hop = max(int(round(0.002 * sr)), 4)
    if n <= win:
        return x.copy(), 0.0, 0.0

    n_frames = 1 + (n - win) // hop
    frame_rms = np.empty(n_frames, dtype=np.float64)
    for i in range(n_frames):
        seg = x[i * hop : i * hop + win]
        frame_rms[i] = math.sqrt(float(np.mean(seg * seg)) + EPS)
    frame_db = 20.0 * np.log10(np.maximum(frame_rms, EPS))

    # Guard against noisy room tone raising floor slightly above trim_db
    post_gate_floor = float(np.percentile(frame_db, 10))
    speech_ref = float(np.percentile(frame_db, 95))
    eff_trim_db = min(max(trim_db, post_gate_floor + 6.0), speech_ref - 14.0)

    active = np.where(frame_db > eff_trim_db)[0]
    if active.size == 0:
        return x.copy(), 0.0, 0.0

    pad_samples = int(round((breath_pad_ms / 1000.0) * sr))
    start_sample = max(0, int(active[0] * hop) - pad_samples)
    end_sample = min(n, int(active[-1] * hop + win) + pad_samples)

    trimmed = x[start_sample:end_sample].copy()
    fade_samples = min(int(round((fade_ms / 1000.0) * sr)), len(trimmed) // 4)
    if fade_samples > 1:
        t = np.linspace(0.0, math.pi, fade_samples, dtype=np.float64)
        fade_in = 0.5 * (1.0 - np.cos(t))
        fade_out = 0.5 * (1.0 + np.cos(t))
        trimmed[:fade_samples] *= fade_in
        trimmed[-fade_samples:] *= fade_out

    lead_s = start_sample / sr
    trail_s = (n - end_sample) / sr
    return trimmed, lead_s, trail_s


def soft_knee_true_peak_limiter(
    x: np.ndarray,
    sr: int,
    ceiling_dbtp: float = -1.0,
    knee_db: float = 3.0,
    release_ms: float = 50.0,
) -> np.ndarray:
    """
    Soft-knee true-peak limiter guaranteeing 4x-oversampled true peak <= ceiling_dbtp.
    Uses 4x oversampling to catch inter-sample peaks cleanly without harsh clipping.
    """
    ceiling_lin = 10.0 ** (ceiling_dbtp / 20.0)
    # Slight 0.05 dB internal safety margin for resampling ripple
    target_lin = 10.0 ** ((ceiling_dbtp - 0.05) / 20.0)
    knee_start_lin = target_lin * (10.0 ** (-knee_db / 20.0))

    # 1. Envelope-following soft-knee gain reduction at native rate
    abs_x = np.abs(x)
    lookahead = max(int(round(0.002 * sr)), 1)
    env = maximum_filter1d(abs_x, size=2 * lookahead + 1, mode="nearest")

    # Smooth release on envelope
    rel_coeff = math.exp(-1.0 / max((release_ms / 1000.0) * sr, 1.0))
    smooth_env = np.empty_like(env)
    cur = 0.0
    for i in range(len(env)):
        v = env[i]
        if v > cur:
            cur = v
        else:
            cur = rel_coeff * cur + (1.0 - rel_coeff) * v
        smooth_env[i] = cur

    # Compute soft-knee gain
    gain = np.ones_like(x)
    above_knee = smooth_env > knee_start_lin
    if np.any(above_knee):
        e = smooth_env[above_knee]
        excess = (e - knee_start_lin) / max(target_lin - knee_start_lin, EPS)
        limited_e = knee_start_lin + (target_lin - knee_start_lin) * np.tanh(excess)
        gain[above_knee] = np.minimum(1.0, limited_e / np.maximum(e, EPS))

    y = x * gain

    # 2. Verify 4x oversampled true peak and apply gentle brickwall safety trim if needed
    tp_db = measure_true_peak_dbtp(y, oversample=4)
    if tp_db > ceiling_dbtp:
        y_up = signal.resample_poly(y, 4, 1)
        abs_up = np.abs(y_up)
        over = abs_up > target_lin
        if np.any(over):
            sign = np.sign(y_up[over])
            delta = (abs_up[over] - target_lin) / max(ceiling_lin - target_lin, EPS)
            y_up[over] = sign * (target_lin + (ceiling_lin - target_lin) * np.tanh(delta))
        y = signal.resample_poly(y_up, 1, 4)[: len(x)]
        tp_after = measure_true_peak_dbtp(y, oversample=4)
        if tp_after > ceiling_dbtp:
            scale = 10.0 ** ((ceiling_dbtp - 0.03 - tp_after) / 20.0)
            y = y * scale

    return y


def master_voice_array(
    audio: np.ndarray,
    sr: int,
    target_lufs: float = -16.0,
    true_peak_dbtp: float = -1.0,
    hp_hz: float = 80.0,
    gate_margin_db: float = 8.0,
    gate_range_db: float = -24.0,
    trim_db: float = -42.0,
    breath_pad_ms: float = 40.0,
    fade_ms: float = 10.0,
    mono: bool = True,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Run the full broadcast/game dialogue mastering chain on a numpy audio array."""
    x = to_mono(audio) if mono else audio
    if x.ndim > 1:
        x = to_mono(x)

    in_duration = len(x) / sr
    in_lufs = measure_lufs(x, sr)
    in_tp = measure_true_peak_dbtp(x)

    # 1. High-pass rumble removal (80 Hz zero-phase Butterworth)
    y = highpass_filter(x, sr, cutoff_hz=hp_hz, order=4)

    # 2. Adaptive noise-floor soft gate
    y, est_noise_floor_db = adaptive_soft_gate(
        y, sr, margin_db=gate_margin_db, range_db=gate_range_db
    )

    # 3. Initial LUFS gain staging so dead-silence trim operates at consistent speech scale
    pre_trim_lufs = measure_lufs(y, sr)
    if pre_trim_lufs > -69.5:
        y = y * (10.0 ** ((target_lufs - pre_trim_lufs) / 20.0))

    # 4. Leading/trailing dead-silence trim with breath pad & de-click fades
    y, trim_lead_s, trim_trail_s = trim_dead_silence(
        y, sr, trim_db=trim_db, breath_pad_ms=breath_pad_ms, fade_ms=fade_ms
    )

    # 5. Iterative ITU-R BS.1770 K-weighted LUFS normalization + soft-knee true-peak limiting
    for _ in range(3):
        cur_lufs = measure_lufs(y, sr)
        if cur_lufs <= -69.5:
            break
        delta_db = target_lufs - cur_lufs
        if abs(delta_db) > 0.05:
            y = y * (10.0 ** (delta_db / 20.0))
        y = soft_knee_true_peak_limiter(y, sr, ceiling_dbtp=true_peak_dbtp)
        post_lufs = measure_lufs(y, sr)
        if abs(post_lufs - target_lufs) <= 0.15:
            break

    out_lufs = measure_lufs(y, sr)
    out_tp = measure_true_peak_dbtp(y)
    out_duration = len(y) / sr

    metrics = {
        "sample_rate": sr,
        "channels": 1,
        "input_duration_s": round(in_duration, 4),
        "output_duration_s": round(out_duration, 4),
        "trimmed_lead_s": round(trim_lead_s, 4),
        "trimmed_trail_s": round(trim_trail_s, 4),
        "input_lufs": round(in_lufs, 2),
        "output_lufs": round(out_lufs, 2),
        "target_lufs": target_lufs,
        "input_true_peak_dbtp": round(in_tp, 2),
        "output_true_peak_dbtp": round(out_tp, 2),
        "ceiling_dbtp": true_peak_dbtp,
        "estimated_noise_floor_db": round(est_noise_floor_db, 2),
    }
    return y, metrics


# ---------------------------------------------------------------------------
# Preston Blair Lip-Sync Viseme Estimation (Rhubarb-Compatible JSON)
# ---------------------------------------------------------------------------

def estimate_lipsync_cues(
    audio: np.ndarray,
    sr: int,
    sound_file: str,
    fps: float = 30.0,
    silence_db: float = -40.0,
    include_envelopes: bool = False,
) -> Dict[str, Any]:
    """
    Estimate frame-by-frame RMS openness + formant band energy ratios + spectral centroid,
    mapping to Preston Blair / Rhubarb mouth shapes (X, A, B, C, D, E, F) in Rhubarb-compatible JSON.
    """
    x = to_mono(audio)
    n = len(x)
    duration = n / sr
    if n == 0 or duration <= 0.0:
        return {
            "metadata": {"soundFile": sound_file, "duration": 0.0},
            "mouthCues": [{"start": 0.0, "end": 0.0, "value": "X"}],
        }

    hop = max(int(round(sr / fps)), 1)
    win = max(int(round(0.045 * sr)), hop * 2)
    n_fft = 1 << (win - 1).bit_length()
    window = np.hanning(win)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)

    # Formant / phonetic frequency bands:
    # Low (F1 rounded/back vowels /u/, /o/): 150 - 650 Hz
    # Mid (F1-F2 open/mid vowels /a/, /e/): 650 - 2200 Hz
    # High (fricatives /s/, /sh/, /t/, front vowel /i/ F2/F3): 2200 - 7500 Hz
    low_mask = (freqs >= 150.0) & (freqs < 650.0)
    mid_mask = (freqs >= 650.0) & (freqs < 2200.0)
    high_mask = (freqs >= 2200.0) & (freqs <= min(7500.0, sr * 0.48))
    speech_mask = (freqs >= 120.0) & (freqs <= min(7500.0, sr * 0.48))

    n_frames = max(1, int(math.ceil(n / hop)))
    rms_arr = np.zeros(n_frames, dtype=np.float64)
    db_arr = np.full(n_frames, -120.0, dtype=np.float64)
    centroid_arr = np.zeros(n_frames, dtype=np.float64)
    low_ratio = np.zeros(n_frames, dtype=np.float64)
    mid_ratio = np.zeros(n_frames, dtype=np.float64)
    high_ratio = np.zeros(n_frames, dtype=np.float64)

    for i in range(n_frames):
        center = i * hop + hop // 2
        start = center - win // 2
        end = start + win
        if start < 0 or end > n:
            frame = np.zeros(win, dtype=np.float64)
            s_src = max(0, start)
            e_src = min(n, end)
            s_dst = s_src - start
            frame[s_dst : s_dst + (e_src - s_src)] = x[s_src:e_src]
        else:
            frame = x[start:end]

        rms = math.sqrt(float(np.mean(frame * frame)) + EPS)
        rms_arr[i] = rms
        db_arr[i] = 20.0 * math.log10(max(rms, EPS))

        spec = np.abs(np.fft.rfft(frame * window, n=n_fft)) ** 2
        total_e = float(np.sum(spec[speech_mask])) + EPS
        low_e = float(np.sum(spec[low_mask]))
        mid_e = float(np.sum(spec[mid_mask]))
        high_e = float(np.sum(spec[high_mask]))

        low_ratio[i] = low_e / total_e
        mid_ratio[i] = mid_e / total_e
        high_ratio[i] = high_e / total_e
        centroid_arr[i] = float(np.sum(freqs[speech_mask] * spec[speech_mask])) / total_e

    # Dynamic openness scaling relative to active speech 90th percentile
    active_dbs = db_arr[db_arr > silence_db]
    if active_dbs.size > 0:
        ref_db = float(np.percentile(active_dbs, 90))
    else:
        ref_db = -16.0

    openness = np.clip((db_arr - silence_db) / max((ref_db + 3.0) - silence_db, 6.0), 0.0, 1.0)

    # Frame-level Preston Blair viseme classification
    raw_visemes: List[str] = []
    for i in range(n_frames):
        db = db_arr[i]
        op = openness[i]
        cent = centroid_arr[i]
        lr = low_ratio[i]
        mr = mid_ratio[i]
        hr = high_ratio[i]

        if db <= silence_db or op < 0.08:
            v = "X"  # Relaxed closed mouth (silence/pause)
        elif op < 0.22:
            v = "A"  # Closed/lightly pressed lips (P/B/M or quiet transition)
        elif hr >= 0.42 or cent >= 2200.0:
            v = "B"  # Clenched teeth / sibilants / fricatives / high front vowels (S/T/K/EE)
        elif lr >= 0.55 and cent < 850.0 and hr < 0.15:
            v = "F"  # Puckered / rounded lips (OO/UW/W)
        elif op >= 0.62 and (mr >= 0.40 or (lr + mr >= 0.78 and cent >= 750.0)):
            v = "D"  # Wide open mouth (AA/AH)
        elif lr >= 0.35 and cent < 1300.0 and op < 0.62:
            v = "E"  # Rounded mid-open (AO/OH/ER)
        else:
            v = "C"  # Mid-open spread mouth (EH/AE)
        raw_visemes.append(v)

    # 3-frame glitch suppression filter (removes 1-frame flickers)
    smoothed = raw_visemes.copy()
    for i in range(1, n_frames - 1):
        if raw_visemes[i - 1] == raw_visemes[i + 1] and raw_visemes[i] != raw_visemes[i - 1]:
            smoothed[i] = raw_visemes[i - 1]

    # Merge contiguous identical visemes into Rhubarb mouthCues
    frame_dt = 1.0 / fps
    cues: List[Dict[str, Any]] = []
    cur_val = smoothed[0]
    cur_start = 0.0
    for i in range(1, n_frames):
        if smoothed[i] != cur_val:
            t_boundary = round(min(i * frame_dt, duration), 3)
            if t_boundary > cur_start:
                cues.append({"start": cur_start, "end": t_boundary, "value": cur_val})
                cur_start = t_boundary
            cur_val = smoothed[i]

    final_end = round(duration, 3)
    if final_end > cur_start or not cues:
        cues.append({"start": cur_start, "end": final_end, "value": cur_val})
    else:
        cues[-1]["end"] = final_end

    result: Dict[str, Any] = {
        "metadata": {
            "soundFile": str(sound_file),
            "duration": round(duration, 3),
        },
        "mouthCues": cues,
    }
    if include_envelopes:
        result["envelopes"] = {
            "fps": fps,
            "openness": [round(float(v), 3) for v in openness],
            "centroidHz": [round(float(v), 1) for v in centroid_arr],
        }
    return result


# ---------------------------------------------------------------------------
# Subcommand Handlers
# ---------------------------------------------------------------------------

def cmd_master(args: argparse.Namespace) -> int:
    in_path = Path(args.input)
    out_path = Path(args.output)
    audio, sr = load_wav(in_path)
    mastered, metrics = master_voice_array(
        audio,
        sr,
        target_lufs=args.target_lufs,
        true_peak_dbtp=args.true_peak,
        hp_hz=args.hp_hz,
        gate_margin_db=args.gate_margin_db,
        gate_range_db=args.gate_range_db,
        trim_db=args.trim_db,
        breath_pad_ms=args.breath_pad_ms,
        fade_ms=args.fade_ms,
        mono=not args.keep_stereo,
    )
    save_wav(out_path, mastered, sr, bit_depth=args.bit_depth)
    print(json.dumps({"input": str(in_path), "output": str(out_path), **metrics}, indent=2))
    return 0


def cmd_lipsync(args: argparse.Namespace) -> int:
    in_path = Path(args.input)
    out_path = Path(args.output)
    audio, sr = load_wav(in_path)
    payload = estimate_lipsync_cues(
        audio,
        sr,
        sound_file=in_path.name,
        fps=args.fps,
        silence_db=args.silence_db,
        include_envelopes=args.include_envelopes,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "input": str(in_path),
                "output": str(out_path),
                "duration": payload["metadata"]["duration"],
                "cue_count": len(payload["mouthCues"]),
                "visemes_used": sorted({c["value"] for c in payload["mouthCues"]}),
            },
            indent=2,
        )
    )
    return 0


def cmd_batch(args: argparse.Namespace) -> int:
    in_dir = Path(args.input_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(
        p for p in in_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_AUDIO_EXTS
    )
    if not files:
        print(f"No audio files found in {in_dir}", file=sys.stderr)
        return 1

    report: List[Dict[str, Any]] = []
    for f in files:
        out_wav = out_dir / f"{f.stem}.wav"
        audio, sr = load_wav(f)
        mastered, metrics = master_voice_array(
            audio,
            sr,
            target_lufs=args.target_lufs,
            true_peak_dbtp=args.true_peak,
            hp_hz=args.hp_hz,
            gate_margin_db=args.gate_margin_db,
            gate_range_db=args.gate_range_db,
            trim_db=args.trim_db,
            breath_pad_ms=args.breath_pad_ms,
            fade_ms=args.fade_ms,
            mono=not args.keep_stereo,
        )
        save_wav(out_wav, mastered, sr, bit_depth=args.bit_depth)

        entry: Dict[str, Any] = {
            "source": f.name,
            "mastered_wav": out_wav.name,
            **metrics,
        }
        if not args.no_lipsync:
            out_json = out_dir / f"{f.stem}.lipsync.json"
            lipsync = estimate_lipsync_cues(
                mastered,
                sr,
                sound_file=out_wav.name,
                fps=args.fps,
                silence_db=args.silence_db,
                include_envelopes=args.include_envelopes,
            )
            out_json.write_text(json.dumps(lipsync, indent=2) + "\n", encoding="utf-8")
            entry["lipsync_json"] = out_json.name
            entry["cue_count"] = len(lipsync["mouthCues"])
            entry["visemes_used"] = sorted({c["value"] for c in lipsync["mouthCues"]})

        report.append(entry)

    manifest_path = out_dir / "batch_report.json"
    manifest_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"processed": len(report), "manifest": str(manifest_path)}, indent=2))
    return 0


# ---------------------------------------------------------------------------
# Self-Test (Synthetic Noisy, Quiet, Rumble-Contaminated Speech Verification)
# ---------------------------------------------------------------------------

def _synth_formant_vowel(
    sr: int,
    duration_s: float,
    f0_hz: float,
    formants: List[Tuple[float, float, float]],
    amp: float,
) -> np.ndarray:
    """Synthesize a voiced vowel segment via glottal harmonic pulse train + formant resonators."""
    n = int(round(duration_s * sr))
    t = np.arange(n, dtype=np.float64) / sr
    src = np.zeros(n, dtype=np.float64)
    for k in range(1, 25):
        fk = k * f0_hz
        if fk >= sr * 0.45:
            break
        src += (1.0 / (k ** 0.85)) * np.sin(2.0 * math.pi * fk * t)

    out = np.zeros(n, dtype=np.float64)
    for f_hz, bw_hz, gain in formants:
        q = max(f_hz / max(bw_hz, 20.0), 1.0)
        b, a = signal.iirpeak(f_hz / (0.5 * sr), q)
        out += gain * signal.lfilter(b, a, src)

    env = np.sin(np.linspace(0.0, math.pi, n)) ** 0.35
    out = out * env
    rms = math.sqrt(float(np.mean(out * out)) + EPS)
    return out * (amp / rms)


def _synth_fricative(sr: int, duration_s: float, amp: float, rng: np.random.Generator) -> np.ndarray:
    """Synthesize an unvoiced sibilant /s/ fricative (3.5 - 7.5 kHz)."""
    n = int(round(duration_s * sr))
    noise = rng.standard_normal(n)
    sos = signal.butter(4, [3500.0 / (0.5 * sr), 7500.0 / (0.5 * sr)], btype="bandpass", output="sos")
    out = signal.sosfilt(sos, noise)
    env = np.sin(np.linspace(0.0, math.pi, n)) ** 0.35
    out = out * env
    rms = math.sqrt(float(np.mean(out * out)) + EPS)
    return out * (amp / rms)


def _band_energy_db(x: np.ndarray, sr: int, f_low: float, f_high: float) -> float:
    n_fft = 1 << (len(x) - 1).bit_length()
    spec = np.abs(np.fft.rfft(x, n=n_fft)) ** 2 / max(len(x), 1)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    mask = (freqs >= f_low) & (freqs <= f_high)
    return 10.0 * math.log10(float(np.mean(spec[mask])) + EPS)


def cmd_self_test(_args: argparse.Namespace) -> int:
    rng = np.random.default_rng(42)
    sr = 48000

    # Build alternating vowel / fricative / silence speech (~2.64 s total)
    lead_sil = np.zeros(int(0.45 * sr), dtype=np.float64)
    # 1) Open /a/ (wide jaw -> D)
    syl_a = _synth_formant_vowel(sr, 0.32, 135.0, [(780.0, 90.0, 1.0), (1250.0, 110.0, 0.8)], amp=0.045)
    # 2) Sibilant /s/ (clenched teeth -> B)
    syl_s = _synth_fricative(sr, 0.24, amp=0.025, rng=rng)
    # 3) Rounded /u/ (puckered lips -> F)
    syl_u = _synth_formant_vowel(sr, 0.32, 130.0, [(320.0, 60.0, 1.0), (620.0, 80.0, 0.35)], amp=0.032)
    # 4) Mid-sentence pause (idle -> X)
    mid_sil = np.zeros(int(0.28 * sr), dtype=np.float64)
    # 5) Mid /e/ (spread open -> C)
    syl_e = _synth_formant_vowel(sr, 0.28, 140.0, [(550.0, 80.0, 0.7), (1850.0, 120.0, 0.9)], amp=0.030)
    # 6) Open /a/ again with a sharp transient spike to test true-peak limiter
    syl_a2 = _synth_formant_vowel(sr, 0.30, 138.0, [(800.0, 95.0, 1.0), (1300.0, 110.0, 0.8)], amp=0.048)
    syl_a2[len(syl_a2) // 2] += 0.35  # Sharp plosive/click transient
    trail_sil = np.zeros(int(0.45 * sr), dtype=np.float64)

    clean_speech = np.concatenate([lead_sil, syl_a, syl_s, syl_u, mid_sil, syl_e, syl_a2, trail_sil])
    t = np.arange(len(clean_speech), dtype=np.float64) / sr

    # Contaminate with heavy sub-bass rumble (35 Hz + 50 Hz) and broadband hiss (-48 dBFS)
    rumble = 0.08 * np.sin(2.0 * math.pi * 35.0 * t) + 0.06 * np.sin(2.0 * math.pi * 50.0 * t)
    hiss = rng.standard_normal(len(clean_speech)) * (10.0 ** (-48.0 / 20.0))
    dirty_voice = clean_speech + rumble + hiss

    # Measure rumble-to-speech ratio before mastering
    in_rumble_db = _band_energy_db(dirty_voice, sr, 20.0, 60.0)
    in_speech_db = _band_energy_db(dirty_voice, sr, 250.0, 3000.0)
    in_rumble_rel_db = in_rumble_db - in_speech_db

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        raw_wav = tmp / "raw_npc.wav"
        master_wav = tmp / "master_npc.wav"
        lipsync_json = tmp / "master_npc.lipsync.json"

        save_wav(raw_wav, dirty_voice, sr, bit_depth=16)

        loaded, loaded_sr = load_wav(raw_wav)
        mastered, m_metrics = master_voice_array(
            loaded,
            loaded_sr,
            target_lufs=-16.0,
            true_peak_dbtp=-1.0,
            hp_hz=80.0,
            breath_pad_ms=40.0,
        )
        save_wav(master_wav, mastered, loaded_sr, bit_depth=16)

        # Reload from disk to verify real WAV round-trip
        reloaded, rel_sr = load_wav(master_wav)
        reloaded_mono = to_mono(reloaded)

        out_lufs = measure_lufs(reloaded_mono, rel_sr)
        out_tp = measure_true_peak_dbtp(reloaded_mono)
        out_rumble_db = _band_energy_db(reloaded_mono, rel_sr, 20.0, 60.0)
        out_speech_db = _band_energy_db(reloaded_mono, rel_sr, 250.0, 3000.0)
        out_rumble_rel_db = out_rumble_db - out_speech_db
        rumble_attenuation_db = in_rumble_rel_db - out_rumble_rel_db

        # Run lipsync on mastered WAV
        lipsync = estimate_lipsync_cues(reloaded_mono, rel_sr, sound_file=master_wav.name, fps=30.0)
        lipsync_json.write_text(json.dumps(lipsync, indent=2), encoding="utf-8")
        parsed = json.loads(lipsync_json.read_text(encoding="utf-8"))

    # Assertions
    cues = parsed["mouthCues"]
    assert "metadata" in parsed and "soundFile" in parsed["metadata"] and "duration" in parsed["metadata"]
    assert len(cues) >= 5, f"Expected >= 5 mouthCues, got {len(cues)}"
    assert abs(cues[0]["start"] - 0.0) < 1e-6, f"First cue must start at 0.0, got {cues[0]['start']}"
    for idx, cue in enumerate(cues):
        assert cue["value"] in VALID_VISEMES, f"Invalid viseme: {cue['value']}"
        assert cue["end"] >= cue["start"], f"Non-monotonic cue: {cue}"
        if idx > 0:
            assert abs(cue["start"] - cues[idx - 1]["end"]) < 1e-6, (
                f"Discontinuous cues at {idx}: {cues[idx-1]} -> {cue}"
            )
    assert abs(cues[-1]["end"] - parsed["metadata"]["duration"]) <= 0.005, (
        f"Last cue end {cues[-1]['end']} != duration {parsed['metadata']['duration']}"
    )

    visemes_found = sorted({c["value"] for c in cues})
    assert len(visemes_found) >= 4, f"Expected >= 4 distinct visemes, got {visemes_found}"
    assert "X" in visemes_found, f"Expected silence viseme X, got {visemes_found}"
    assert "B" in visemes_found, f"Expected fricative viseme B, got {visemes_found}"

    assert rumble_attenuation_db >= 15.0, (
        f"Rumble attenuation too low: {rumble_attenuation_db:.2f} dB"
    )
    assert abs(out_lufs - (-16.0)) <= 0.5, (
        f"Output LUFS {out_lufs:.2f} outside -16.0 ± 0.5 LUFS"
    )
    assert out_tp <= -1.0 + 1e-3, (
        f"Output true peak {out_tp:.2f} dBTP exceeds -1.0 dBTP"
    )
    total_trimmed = m_metrics["trimmed_lead_s"] + m_metrics["trimmed_trail_s"]
    assert total_trimmed >= 0.60, (
        f"Expected >= 0.60 s dead silence trimmed, got {total_trimmed:.3f} s"
    )
    assert 1.50 <= m_metrics["output_duration_s"] <= 2.10, (
        f"Unexpected output duration after trim: {m_metrics['output_duration_s']:.3f} s"
    )

    summary = {
        "status": "PASSED",
        "mastering": {
            "input_lufs": m_metrics["input_lufs"],
            "output_lufs_roundtrip": round(out_lufs, 2),
            "target_lufs": -16.0,
            "output_true_peak_dbtp_roundtrip": round(out_tp, 2),
            "ceiling_dbtp": -1.0,
            "rumble_attenuation_db": round(rumble_attenuation_db, 2),
            "input_duration_s": m_metrics["input_duration_s"],
            "output_duration_s": m_metrics["output_duration_s"],
            "trimmed_lead_s": m_metrics["trimmed_lead_s"],
            "trimmed_trail_s": m_metrics["trimmed_trail_s"],
        },
        "lipsync": {
            "fps": 30.0,
            "duration_s": parsed["metadata"]["duration"],
            "cue_count": len(cues),
            "visemes_found": visemes_found,
            "sample_cues": cues[:6],
        },
    }
    print("SELF-TEST PASSED")
    print(json.dumps(summary, indent=2))
    return 0


# ---------------------------------------------------------------------------
# CLI Argument Parser
# ---------------------------------------------------------------------------

def _add_master_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--target-lufs", type=float, default=-16.0, help="Target integrated LUFS (default: -16.0)")
    parser.add_argument("--true-peak", type=float, default=-1.0, help="True-peak ceiling in dBTP (default: -1.0)")
    parser.add_argument("--hp-hz", type=float, default=80.0, help="High-pass rumble filter cutoff Hz (default: 80.0)")
    parser.add_argument("--gate-margin-db", type=float, default=8.0, help="Adaptive gate margin above noise floor dB (default: 8.0)")
    parser.add_argument("--gate-range-db", type=float, default=-24.0, help="Max soft-gate attenuation dB (default: -24.0)")
    parser.add_argument("--trim-db", type=float, default=-42.0, help="Dead-silence trim threshold dBFS (default: -42.0)")
    parser.add_argument("--breath-pad-ms", type=float, default=40.0, help="Leading/trailing breath pad in ms (default: 40.0)")
    parser.add_argument("--fade-ms", type=float, default=10.0, help="De-click cosine fade-in/out in ms (default: 10.0)")
    parser.add_argument("--bit-depth", type=int, choices=[16, 24], default=16, help="Output PCM WAV bit depth (default: 16)")
    parser.add_argument("--keep-stereo", action="store_true", help="Keep stereo instead of downmixing to mono")


def _add_lipsync_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--fps", type=float, default=30.0, help="Analysis frame rate in FPS (default: 30.0)")
    parser.add_argument("--silence-db", type=float, default=-40.0, help="Silence threshold in dBFS for X viseme (default: -40.0)")
    parser.add_argument("--include-envelopes", action="store_true", help="Also emit continuous RMS openness and centroid arrays")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="voice_pipeline.py",
        description="AI Game Voice & NPC Dialogue Batch Mastering + Rhubarb Lip-Sync Pipeline",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_master = sub.add_parser("master", help="Master a single voice line WAV")
    p_master.add_argument("-i", "--input", required=True, help="Input audio file")
    p_master.add_argument("-o", "--output", required=True, help="Output mastered WAV file")
    _add_master_args(p_master)
    p_master.set_defaults(func=cmd_master)

    p_lip = sub.add_parser("lipsync", help="Generate Rhubarb-compatible viseme JSON from voice audio")
    p_lip.add_argument("-i", "--input", required=True, help="Input voice WAV file")
    p_lip.add_argument("-o", "--output", required=True, help="Output Rhubarb-compatible JSON file")
    _add_lipsync_args(p_lip)
    p_lip.set_defaults(func=cmd_lipsync)

    p_batch = sub.add_parser("batch", help="Batch-master a folder of voice lines + generate lip-sync JSONs")
    p_batch.add_argument("--input-dir", required=True, help="Input directory containing raw voice lines")
    p_batch.add_argument("--output-dir", required=True, help="Output directory for mastered WAVs & JSONs")
    p_batch.add_argument("--no-lipsync", action="store_true", help="Skip lip-sync JSON generation")
    _add_master_args(p_batch)
    _add_lipsync_args(p_batch)
    p_batch.set_defaults(func=cmd_batch)

    p_test = sub.add_parser("self-test", help="Run synthetic speech verification suite")
    p_test.set_defaults(func=cmd_self_test)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
