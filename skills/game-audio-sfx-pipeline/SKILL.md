---
name: game-audio-sfx-pipeline
description: Clean, normalize, loop-splice, and multiply AI-generated game SFX and ambient BGM locally into engine-ready audio for Godot and Unity. Handles leading/trailing silence trimming, short-SFX RMS/peak loudness matching, 3D mono downmixing, equal-power crossfade seamless ambient loops, BPM bar-grid music loop cutting, and micro-pitch SFX variations. Use when the user wants to clean AI sound effects, remove silence lag from SFX, normalize game audio folders, make seamless looping ambient or BGM tracks, or generate footstep/hit SFX variations (游戏音效清洗, 去除音效开头静音, 音效响度归一化, 无缝循环背景音乐, 环境音交叉淡化, 音效音高变体, Godot音效, Unity音频).
---

# Game Audio & SFX Pipeline

Turn raw AI-generated sound effects and music tracks (ElevenLabs, Stable Audio, Suno, Udio, etc.) into responsive, consistent, click-free game audio ready for Godot and Unity—without spending extra AI credits on variations or fighting MP3 loop gaps.

Based on indie game audio workflows from `ReactorcoreGames/Audio-Folder-Unifier`, Sunoboard's BPM bar-grid loop guide, and Sprixen's Godot/Unity audio pipeline.

## When to Use

- Stripping dead leading/trailing silence from AI-generated combat or UI SFX so sounds trigger with zero perceived input lag.
- Matching loudness across a folder of short sub-second game SFX (where standard EBU R128 broadcast tools often mis-measure short transients).
- Converting stereo AI SFX to mono for 3D spatialized audio (`AudioStreamPlayer3D` in Godot / 3D `AudioSource` in Unity).
- Turning AI ambient beds (rain, dungeon wind, campfire) or rhythmic BGM into 100% click-free seamless loops.
- Generating 3-5 organic micro-pitch variations from a single AI footstep, sword swing, or hit master.

## Core Principles

1. **Zero Dead Air + De-Click Micro-Fades**: Trim leading/trailing silence below `--silence-db` (default `-42 dBFS`) while keeping a tiny `--pad-ms` buffer (`5 ms`) and a `3 ms` fade-in/out to prevent hard DC clicks.
2. **Short-SFX Loudness Matching**: Measure active-region RMS (excluding silence) and scale to a target RMS (e.g. `-14 dBFS` for punchy SFX, `-22 dBFS` for ambience) followed by soft-knee peak limiting (`-1 dBFS` ceiling) so loud transients never clip.
3. **Two Seamless Loop Modes**:
   - **Ambient Beds (`loop` without `--bpm`)**: Wraps the final `crossfade-ms` tail over the beginning using equal-power `sin/cos` crossfading, guaranteeing flat perceived energy and zero seam clicks.
   - **Rhythmic BGM (`loop --bpm <BPM>`)**: Computes exact 4/4 bar duration (`240 / BPM` seconds), skips `--intro-bars`, cuts `--loop-bars` whole bars, and applies a `15 ms` equal-power seam polish.
4. **Engine Format Rule**: Keep short repetitive SFX as **16-bit PCM WAV** (mono for 3D spatialization). Avoid MP3 for looping music—MP3 encoders inject encoder-delay silence at the start; export WAV or Ogg Vorbis (`.ogg`) instead.

## Workflow

### Step 1: Clean & Normalize a Single AI SFX

```bash
python3 scripts/game_audio_tools.py clean \
  --input sword_raw.wav \
  --output sword_clean.wav \
  --target-rms -14 \
  --mono
```

### Step 2: Create a Click-Free Seamless Loop (Ambient or BPM Music)

Ambient texture (equal-power 1.5s tail wrap):

```bash
python3 scripts/game_audio_tools.py loop \
  --input rain_raw.wav \
  --output rain_loop.wav \
  --crossfade-ms 1500
```

Rhythmic AI BGM (120 BPM, skip 2-bar intro, cut exact 16-bar loop):

```bash
python3 scripts/game_audio_tools.py loop \
  --input dungeon_bgm.wav \
  --output dungeon_loop.wav \
  --bpm 120 \
  --intro-bars 2 \
  --loop-bars 16 \
  --crossfade-ms 15
```

### Step 3: Multiply One SFX into Organic Variations

```bash
python3 scripts/game_audio_tools.py variations \
  --input sword_clean.wav \
  --output-dir sword_vars/ \
  --count 4 \
  --spread 0.06
```

### Step 4: Batch-Clean an Entire SFX Folder

```bash
python3 scripts/game_audio_tools.py batch \
  --input-dir raw_sfx/ \
  --output-dir ready_sfx/ \
  --target-rms -14 \
  --mono
```

## Validation

Run the built-in self-test to verify silence trimming, RMS/peak normalization without clipping, click-free loop seam continuity, and pitch-variation export:

```bash
python3 scripts/game_audio_tools.py self-test
```

Expected output: `SELF-TEST PASSED` with measured duration trim, RMS level, and loop boundary delta.

## Gotchas

- **Non-WAV inputs (MP3/OGG/M4A)**: The script processes 16-bit/24-bit WAV natively with zero external binaries. If `ffmpeg` is installed, it automatically decodes MP3/OGG/FLAC inputs on the fly.
- **Reverb tails on SFX**: If an explosion or magic spell has a long quiet reverb tail, lower `--silence-db` from `-42` to `-55` so the tail isn't cut prematurely.
- **Godot / Unity Loop Flags**: After importing `*_loop.wav` (or `.ogg`), remember to enable **Loop** in Godot's Import dock (then Reimport) or tick **Loop** on Unity's `AudioSource`.
