#!/usr/bin/env python3
"""
Game Audio & SFX Pipeline

Local deterministic processor for AI-generated game SFX and ambient/BGM tracks:
1. Leading/trailing silence trimming with safety pad and micro de-click fades.
2. Active-region RMS normalization + soft-knee peak limiting (built for short SFX).
3. Mono downmixing for 3D spatialized game audio.
4. Click-free seamless loop creation via equal-power sin/cos crossfade wrapping
   or BPM bar-grid cutting (240 / BPM seconds per 4/4 bar).
5. Micro-pitch/speed variation multiplier from a single AI SFX master.
"""

import argparse
import glob
import json
import os
import shutil
import subprocess
import tempfile
import wave
import numpy as np


def _read_wav(path: str) -> tuple[np.ndarray, int]:
    """Read PCM WAV (8/16/24/32-bit) as float64 array of shape [N, C] in [-1.0, 1.0]."""
    with wave.open(path, "rb") as wf:
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sw == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    elif sw == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    elif sw == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        ints = b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16)
        ints = np.where(ints >= (1 << 23), ints - (1 << 24), ints)
        data = ints.astype(np.float64) / float(1 << 23)
    elif sw == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float64) / float(1 << 31)
    else:
        raise ValueError(f"Unsupported WAV sample width: {sw} bytes")

    return data.reshape(-1, ch), sr


def load_audio(path: str) -> tuple[np.ndarray, int]:
    """Load WAV natively, or decode MP3/OGG/FLAC via ffmpeg if available."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".wav":
        return _read_wav(path)
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(f"Non-WAV file '{path}' requires ffmpeg in PATH.")
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        tmp_wav = tf.name
    try:
        subprocess.run(
            [ffmpeg, "-y", "-i", path, "-acodec", "pcm_s16le", tmp_wav],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return _read_wav(tmp_wav)
    finally:
        if os.path.exists(tmp_wav):
            os.remove(tmp_wav)


def save_wav(path: str, audio: np.ndarray, sr: int) -> None:
    """Write float64 [N, C] audio in [-1.0, 1.0] to 16-bit PCM WAV."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    clipped = np.clip(audio, -1.0, 1.0)
    pcm = np.round(clipped * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(pcm.shape[1])
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def _apply_micro_fades(audio: np.ndarray, sr: int, fade_ms: float = 3.0) -> np.ndarray:
    out = audio.copy()
    n = min(len(out) // 2, int(round(sr * fade_ms / 1000.0)))
    if n <= 1:
        return out
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float64)[:, None]
    out[:n] *= ramp
    out[-n:] *= ramp[::-1]
    return out


def clean_sfx(
    audio: np.ndarray,
    sr: int,
    silence_db: float = -42.0,
    pad_ms: float = 5.0,
    target_rms_db: float = -14.0,
    peak_ceiling_db: float = -1.0,
    mono: bool = False,
) -> tuple[np.ndarray, dict]:
    """Trim leading/trailing silence, normalize active RMS with soft limiter, and optionally downmix to mono."""
    orig_dur = len(audio) / float(sr)
    x = audio.copy()

    # Remove DC offset
    x = x - np.mean(x, axis=0, keepdims=True)

    if mono and x.shape[1] > 1:
        x = np.mean(x, axis=1, keepdims=True)

    # Silence detection via 5ms sliding RMS envelope
    thresh = 10.0 ** (silence_db / 20.0)
    mono_abs = np.max(np.abs(x), axis=1)
    active_idx = np.where(mono_abs >= thresh)[0]

    if len(active_idx) > 0:
        pad = int(round(sr * pad_ms / 1000.0))
        start = max(0, int(active_idx[0]) - pad)
        end = min(len(x), int(active_idx[-1]) + 1 + pad)
        x = x[start:end]

    # Active-region RMS normalization
    rms = float(np.sqrt(np.mean(x * x) + 1e-12))
    target_rms = 10.0 ** (target_rms_db / 20.0)
    if rms > 1e-6:
        gain = min(target_rms / rms, 10.0 ** (24.0 / 20.0))  # cap max boost at +24 dB
        x = x * gain

    # Soft-knee limiter to prevent hard clipping at peak_ceiling_db
    ceiling = 10.0 ** (peak_ceiling_db / 20.0)
    peak = float(np.max(np.abs(x))) if len(x) > 0 else 0.0
    if peak > ceiling:
        x = ceiling * np.tanh(x / ceiling)

    x = _apply_micro_fades(x, sr, fade_ms=3.0)

    final_rms_db = float(20.0 * np.log10(np.sqrt(np.mean(x * x) + 1e-12)))
    final_peak_db = float(20.0 * np.log10(np.max(np.abs(x)) + 1e-12))
    info = {
        "orig_duration_s": round(orig_dur, 4),
        "clean_duration_s": round(len(x) / float(sr), 4),
        "channels": int(x.shape[1]),
        "sample_rate": sr,
        "rms_db": round(final_rms_db, 2),
        "peak_db": round(final_peak_db, 2),
    }
    return x, info


def make_seamless_loop(
    audio: np.ndarray,
    sr: int,
    crossfade_ms: float = 1000.0,
    bpm: float | None = None,
    intro_bars: float = 0.0,
    loop_bars: float | None = None,
) -> tuple[np.ndarray, dict]:
    """
    Build a click-free seamless loop via optional BPM bar-grid slicing +
    equal-power (sin/cos) tail-to-head crossfade wrapping.
    """
    x = audio.copy()
    if bpm is not None and bpm > 0:
        sec_per_bar = 240.0 / float(bpm)
        start_s = int(round(intro_bars * sec_per_bar * sr))
        if loop_bars is not None and loop_bars > 0:
            dur_s = int(round(loop_bars * sec_per_bar * sr))
        else:
            avail_bars = max(1, int((len(x) - start_s) / (sec_per_bar * sr)))
            dur_s = int(round(avail_bars * sec_per_bar * sr))
        xf = min(int(round(sr * crossfade_ms / 1000.0)), dur_s // 4)
        end_s = min(len(x), start_s + dur_s + xf)
        x = x[start_s:end_s]

    n = len(x)
    xf_n = min(int(round(sr * crossfade_ms / 1000.0)), n // 3)
    if xf_n < 8:
        raise ValueError("Audio clip too short for requested crossfade duration.")

    # Equal-power sin/cos crossfade: wrap the last xf_n samples onto the first xf_n samples
    t = np.linspace(0.0, np.pi * 0.5, xf_n, dtype=np.float64)[:, None]
    fade_in = np.sin(t)
    fade_out = np.cos(t)

    body = x[: n - xf_n].copy()
    tail = x[n - xf_n :]
    body[:xf_n] = body[:xf_n] * fade_in + tail * fade_out

    # Soft limit in case overlap peaks briefly above 1.0
    peak = float(np.max(np.abs(body)))
    if peak > 0.98:
        body = 0.98 * np.tanh(body / 0.98)

    seam_jump = float(np.max(np.abs(body[-1] - body[0])))
    info = {
        "loop_duration_s": round(len(body) / float(sr), 4),
        "crossfade_ms": round(xf_n * 1000.0 / float(sr), 2),
        "bpm": bpm,
        "seam_sample_delta": round(seam_jump, 5),
    }
    return body, info


def generate_variations(audio: np.ndarray, sr: int, count: int = 4, spread: float = 0.06) -> list[tuple[float, np.ndarray]]:
    """
    Synthesize N subtle pitch/speed variations from a single SFX master via
    smooth linear resampling (no robotic repetition, zero extra AI generations).
    """
    if count <= 1:
        ratios = [1.0]
    else:
        ratios = np.linspace(1.0 - spread, 1.0 + spread, count).tolist()

    out = []
    n_orig, ch = audio.shape
    for r in ratios:
        new_n = max(16, int(round(n_orig / r)))
        old_idx = np.linspace(0.0, n_orig - 1, new_n, dtype=np.float64)
        resampled = np.empty((new_n, ch), dtype=np.float64)
        base_x = np.arange(n_orig, dtype=np.float64)
        for c in range(ch):
            resampled[:, c] = np.interp(old_idx, base_x, audio[:, c])
        resampled = _apply_micro_fades(resampled, sr, fade_ms=2.0)
        out.append((round(float(r), 4), resampled))
    return out


def self_test() -> None:
    """Verify silence trim, RMS normalization, click-free seamless looping, and pitch variations."""
    sr = 22050
    t_sfx = np.linspace(0.0, 0.25, int(sr * 0.25), endpoint=False)
    # Quiet decaying ping surrounded by 250ms leading + 300ms trailing dead silence
    ping = 0.08 * np.sin(2.0 * np.pi * 660.0 * t_sfx) * np.exp(-8.0 * t_sfx)
    lead = np.zeros(int(sr * 0.25))
    trail = np.zeros(int(sr * 0.30))
    raw_sfx = np.concatenate([lead, ping, trail])[:, None]
    raw_stereo = np.repeat(raw_sfx, 2, axis=1)

    cleaned, c_info = clean_sfx(raw_stereo, sr, silence_db=-42.0, target_rms_db=-14.0, mono=True)
    assert c_info["channels"] == 1, "Mono downmix failed"
    assert c_info["clean_duration_s"] < 0.32, f"Leading/trailing silence not trimmed: {c_info}"
    assert -16.5 <= c_info["rms_db"] <= -11.5, f"RMS normalization out of range: {c_info}"
    assert c_info["peak_db"] <= -0.8, f"Peak exceeded ceiling: {c_info}"

    # Ambient drone loop test (continuous 2.0s chord -> equal-power 400ms crossfade loop)
    t_amb = np.linspace(0.0, 2.0, int(sr * 2.0), endpoint=False)
    drone = (0.25 * np.sin(2.0 * np.pi * 110.0 * t_amb) + 0.15 * np.sin(2.0 * np.pi * 165.0 * t_amb))[:, None]
    looped, l_info = make_seamless_loop(drone, sr, crossfade_ms=400.0)
    assert l_info["seam_sample_delta"] < 0.08, f"Loop seam click too large: {l_info}"

    # Pitch variations test
    vars_list = generate_variations(cleaned, sr, count=3, spread=0.06)
    assert len(vars_list) == 3 and len(vars_list[0][1]) != len(vars_list[2][1])

    with tempfile.TemporaryDirectory() as tmp:
        p1 = os.path.join(tmp, "sfx_clean.wav")
        p2 = os.path.join(tmp, "amb_loop.wav")
        save_wav(p1, cleaned, sr)
        save_wav(p2, looped, sr)
        reloaded, r_sr = load_audio(p1)
        assert r_sr == sr and len(reloaded) == len(cleaned)

    print("SELF-TEST PASSED", json.dumps({"clean": c_info, "loop": l_info, "variations": len(vars_list)}))


def main() -> None:
    parser = argparse.ArgumentParser(description="Game Audio & SFX Pipeline")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_cln = sub.add_parser("clean", help="Trim silence, normalize RMS/peak, optional mono downmix")
    p_cln.add_argument("--input", required=True)
    p_cln.add_argument("--output", required=True)
    p_cln.add_argument("--silence-db", type=float, default=-42.0)
    p_cln.add_argument("--pad-ms", type=float, default=5.0)
    p_cln.add_argument("--target-rms", type=float, default=-14.0)
    p_cln.add_argument("--peak-ceiling", type=float, default=-1.0)
    p_cln.add_argument("--mono", action="store_true")

    p_lp = sub.add_parser("loop", help="Create click-free seamless loop (equal-power crossfade or BPM bar cut)")
    p_lp.add_argument("--input", required=True)
    p_lp.add_argument("--output", required=True)
    p_lp.add_argument("--crossfade-ms", type=float, default=1000.0)
    p_lp.add_argument("--bpm", type=float, default=None)
    p_lp.add_argument("--intro-bars", type=float, default=0.0)
    p_lp.add_argument("--loop-bars", type=float, default=None)

    p_var = sub.add_parser("variations", help="Generate micro-pitch SFX variations from a single master")
    p_var.add_argument("--input", required=True)
    p_var.add_argument("--output-dir", required=True)
    p_var.add_argument("--count", type=int, default=4)
    p_var.add_argument("--spread", type=float, default=0.06)

    p_bat = sub.add_parser("batch", help="Batch-clean all WAV/MP3/OGG files in a directory")
    p_bat.add_argument("--input-dir", required=True)
    p_bat.add_argument("--output-dir", required=True)
    p_bat.add_argument("--silence-db", type=float, default=-42.0)
    p_bat.add_argument("--target-rms", type=float, default=-14.0)
    p_bat.add_argument("--mono", action="store_true")

    sub.add_parser("self-test", help="Run built-in verification test")

    args = parser.parse_args()
    if args.cmd == "self-test":
        self_test()
    elif args.cmd == "clean":
        audio, sr = load_audio(args.input)
        out, info = clean_sfx(
            audio, sr, silence_db=args.silence_db, pad_ms=args.pad_ms,
            target_rms_db=args.target_rms, peak_ceiling_db=args.peak_ceiling, mono=args.mono,
        )
        save_wav(args.output, out, sr)
        print(json.dumps(info, indent=2))
    elif args.cmd == "loop":
        audio, sr = load_audio(args.input)
        out, info = make_seamless_loop(
            audio, sr, crossfade_ms=args.crossfade_ms, bpm=args.bpm,
            intro_bars=args.intro_bars, loop_bars=args.loop_bars,
        )
        save_wav(args.output, out, sr)
        print(json.dumps(info, indent=2))
    elif args.cmd == "variations":
        audio, sr = load_audio(args.input)
        os.makedirs(args.output_dir, exist_ok=True)
        stem = os.path.splitext(os.path.basename(args.input))[0]
        res = []
        for idx, (ratio, var_audio) in enumerate(generate_variations(audio, sr, count=args.count, spread=args.spread), 1):
            p = os.path.join(args.output_dir, f"{stem}_v{idx}.wav")
            save_wav(p, var_audio, sr)
            res.append({"file": os.path.basename(p), "pitch_ratio": ratio})
        print(json.dumps({"count": len(res), "items": res}, indent=2))
    elif args.cmd == "batch":
        os.makedirs(args.output_dir, exist_ok=True)
        files = sorted(
            glob.glob(os.path.join(args.input_dir, "*.wav"))
            + glob.glob(os.path.join(args.input_dir, "*.mp3"))
            + glob.glob(os.path.join(args.input_dir, "*.ogg"))
        )
        items = []
        for f in files:
            audio, sr = load_audio(f)
            out, info = clean_sfx(audio, sr, silence_db=args.silence_db, target_rms_db=args.target_rms, mono=args.mono)
            stem = os.path.splitext(os.path.basename(f))[0]
            save_wav(os.path.join(args.output_dir, f"{stem}.wav"), out, sr)
            info["file"] = os.path.basename(f)
            items.append(info)
        print(json.dumps({"processed": len(items), "items": items}, indent=2))


if __name__ == "__main__":
    main()
