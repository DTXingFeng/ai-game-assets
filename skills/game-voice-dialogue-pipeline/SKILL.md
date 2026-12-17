---
name: game-voice-dialogue-pipeline
description: Batch-master AI-generated NPC voice lines and game dialogue (ElevenLabs, Fish Audio, Kokoro, CosyVoice, OpenAI TTS) into broadcast-consistent mono WAVs and Rhubarb-compatible Preston Blair lip-sync JSON timelines for Godot and Unity. Applies 80Hz high-pass rumble removal, adaptive noise-floor soft gating, breath-padded dead-silence trimming, ITU-R BS.1770 K-weighted LUFS loudness normalization (-16 LUFS default), soft-knee true-peak limiting (-1.0 dBTP), and 30fps formant/RMS viseme estimation (X/A/B/C/D/E/F). Use when the user wants to master game dialogue, normalize NPC voice loudness in LUFS, remove voice rumble or hiss, trim TTS dead air, batch-process AI voice acting, or generate Rhubarb lip-sync JSON / mouth shape timelines for Godot or Unity (游戏配音母带处理, AI配音响度归一化, NPC语音批处理, LUFS人声标准化, 去除低频轰鸣与底噪, 语音静音裁剪, 口型同步JSON, Rhubarb口型, Preston Blair嘴型, Godot口型动画, Unity口型同步).
---

# Game Voice & NPC Dialogue Pipeline

Convert raw AI TTS voice lines (ElevenLabs, Fish Audio, Kokoro, CosyVoice, etc.) into broadcast-consistent, 3D-ready mono game dialogue WAVs and lightweight Rhubarb-compatible lip-sync JSON timelines for Godot 4 and Unity—using pure local DSP (`numpy`, `scipy`, `wave`) with zero ML runtime dependencies.

Grounded in **ITU-R BS.1770-5** (K-weighted loudness & 4x oversampled true-peak metering), **EBU R128 / Sony ASWG-R001 / AES Streaming** game-dialogue loudness practices (`-16 LUFS` / `-1.0 dBTP`), **`pyloudnorm`** (Brecht De Man multi-rate K-weighting biquads), and **Rhubarb Lip Sync** (`DanielSWolf/rhubarb-lip-sync`) Preston Blair mouth-shape JSON conventions.

## When to Use

- Normalizing inconsistent AI TTS voice lines across multiple NPCs, emotions, or TTS models to a uniform perceived loudness (`-16 LUFS` for mobile/indie dialogue or `-23 LUFS` for console/ASWG-R001 mixes) with `-1.0 dBTP` true-peak headroom.
- Removing sub-80 Hz proximity rumble, DC offset, and quiet TTS room-tone hiss without chopping soft consonants or natural breaths.
- Trimming long leading/trailing dead air from TTS exports so dialogue triggers crisply in visual novels, RPGs, and bark systems while keeping a `40 ms` breath pad.
- Generating lightweight, drop-in **Rhubarb-compatible JSON** (`mouthCues` with Preston Blair shapes `X, A, B, C, D, E, F`) for 2D/2.5D portrait lip-sync in Godot 4 (`Sprite2D` / `AnimatedSprite2D` / `AnimationPlayer`) or 3D blendshape timelines in Unity.

## Core Principles

1. **80 Hz Zero-Phase Rumble Removal**: A 4th-order zero-phase Butterworth high-pass filter (`--hp-hz 80`) strips DC offset and sub-vocal rumble (`20–60 Hz`) before gating and loudness metering so low-end mud never triggers false gate openings or skews LUFS readings.
2. **Adaptive Noise-Floor Soft Gate**: Estimates the clip's noise floor from the 15th percentile of 20 ms frame RMS levels and applies a smooth 4:1 downward expander (`--gate-margin-db 8`, `--gate-range-db -24`, 5 ms attack / 80 ms release) to suppress AI TTS hiss between phrases without harsh hard-gate chopping.
3. **Breath-Padded Silence Trim**: Strips dead leading/trailing silence below `--trim-db` (`-42 dBFS`, automatically guarded above residual room tone) while keeping `--breath-pad-ms` (`40 ms`) and `10 ms` cosine de-click fades.
4. **ITU-R BS.1770 K-Weighted LUFS + `-1.0 dBTP` True-Peak Limiting**: Measures integrated gated loudness (`400 ms` blocks, 75% overlap, `-70 LUFS` absolute + `-10 LU` relative gate, with `< 400 ms` bark fallback) using sample-rate-accurate K-weighting biquads, iteratively converging to `--target-lufs` (`-16.0 LUFS`) through a 4x-oversampled soft-knee true-peak limiter (`-1.0 dBTP`) to prevent inter-sample clipping during Ogg/Opus/AAC engine compression.
5. **Formant-Band Preston Blair Viseme Mapping**: Analyzes audio at `--fps 30` (45 ms Hann window) into RMS openness, spectral centroid, and low (`150–650 Hz`), mid (`650–2200 Hz`), and high (`2200–7500 Hz`) phonetic bands, mapping to Rhubarb/Preston Blair mouth shapes (`X` silence, `A` closed P/B/M, `B` clenched S/T/K/EE, `C` mid-open EH/AE, `D` wide AA/AH, `E` rounded mid AO/OH, `F` puckered OO/UW/W) with 1-frame flicker suppression.

## Workflow

### Step 1: Master a Single NPC Voice Line

```bash
python3 scripts/voice_pipeline.py master \
  --input npc_raw.wav \
  --output npc_master.wav \
  --target-lufs -16.0 \
  --true-peak -1.0 \
  --hp-hz 80 \
  --breath-pad-ms 40
```

For console/home-theater dialogue targeting Sony ASWG-R001 / EBU R128 broadcast headroom, pass `--target-lufs -23.0`.

### Step 2: Generate Rhubarb-Compatible Lip-Sync JSON

```bash
python3 scripts/voice_pipeline.py lipsync \
  --input npc_master.wav \
  --output npc_master.lipsync.json \
  --fps 30
```

Add `--include-envelopes` to also emit continuous per-frame `openness` (`0..1`) and `centroidHz` arrays for driving smooth 3D jaw/blendshape weights in Unity or Godot.

Output schema (drop-in compatible with Rhubarb Lip Sync importers):

```json
{
  "metadata": {
    "soundFile": "npc_master.wav",
    "duration": 1.866
  },
  "mouthCues": [
    { "start": 0.0, "end": 0.033, "value": "X" },
    { "start": 0.033, "end": 0.367, "value": "D" }
  ]
}
```

### Step 3: Batch-Master a Dialogue Folder + Emit Lip-Sync Timelines

```bash
python3 scripts/voice_pipeline.py batch \
  --input-dir raw_dialogue/ \
  --output-dir ready_dialogue/ \
  --target-lufs -16.0 \
  --true-peak -1.0 \
  --fps 30
```

Produces mastered mono 16-bit WAVs (`*.wav`), companion Rhubarb JSONs (`*.lipsync.json`), and a QA `batch_report.json` manifest with per-line pre/post LUFS, true peak dBTP, trimmed duration, and viseme summary. Pass `--no-lipsync` to skip JSON export.

## Engine Integration

- **Godot 4**: Import mastered mono WAVs for 3D `AudioStreamPlayer3D` NPC dialogue (or transcode long narrative monologues to Ogg Vorbis). Parse `*.lipsync.json` via `JSON.parse_string()` and look up the active `mouthCues[i].value` (`X/A/B/C/D/E/F`) against `AudioStreamPlayer.get_playback_position()` to swap `Sprite2D` frames or `AnimationPlayer` mouth tracks.
- **Unity**: Import mono WAVs with `Force To Mono` enabled for 3D `AudioSource` spatialization. Parse `mouthCues` into a `ScriptableObject` or `AnimationClip` keyframe track (or combine with `hecomi/uLipSync` / Rhubarb JSON importers) to drive 2D sprite swaps or `SkinnedMeshRenderer` viseme blendshapes.

## Validation

Run the built-in synthetic speech self-test to verify rumble attenuation, LUFS accuracy (`-16.0 ± 0.5 LUFS`), true-peak ceiling (`<= -1.0 dBTP`), dead-silence trimming, and Rhubarb JSON validity:

```bash
python3 scripts/voice_pipeline.py self-test
```

Expected output: `SELF-TEST PASSED` followed by JSON mastering and lip-sync metrics (exit code `0`).

## Gotchas

- **Non-WAV TTS exports (MP3/OGG/M4A)**: Native 16-bit/24-bit WAV requires zero external binaries; if `ffmpeg` is on `PATH`, MP3/OGG/FLAC/M4A inputs are decoded automatically.
- **Whispered or soft ASMR lines**: If an NPC whispers very quietly, lower `--silence-db` on `lipsync` from `-40` to `-48` so quiet syllables still open the mouth.
- **Short combat barks (`< 0.4 s`)**: Standard BS.1770 uses 400 ms gating blocks; the script automatically falls back to ungated K-weighted mean-square energy for sub-400 ms barks so short exclamations ("Hey!", "Whoa!") normalize cleanly.
- **Acoustic heuristic vs. forced alignment**: This pure-DSP formant/RMS estimator works across any language (English, Chinese, Japanese, etc.) with zero model downloads; if you need exact English phoneme-to-text forced alignment for close-up cinema cutscenes, pair the mastered WAVs with `DanielSWolf/rhubarb-lip-sync` or `Lumonopolis/lipsync-2d`.

## References

- ITU-R BS.1770-5: https://www.itu.int/rec/R-REC-BS.1770
- `pyloudnorm` (ITU-R BS.1770-4 Python implementation): https://github.com/csteinmetz1/pyloudnorm
- Loudness Standards Comparison (EBU R128, Sony ASWG-R001, AES Streaming): https://youlean.co/loudness-standards-full-comparison-table/
- Rhubarb Lip Sync (Preston Blair mouth shapes & JSON format): https://github.com/danielswolf/rhubarb-lip-sync
- `Lumonopolis/lipsync-2d` (Rhubarb-compatible 2D lip-sync & Godot/Blender exporters): https://github.com/Lumonopolis/lipsync-2d/
- `hecomi/uLipSync` (Unity MFCC & pre-baked Timeline lip-sync): https://github.com/hecomi/uLipSync
