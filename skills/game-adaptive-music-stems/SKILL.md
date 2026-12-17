---
name: game-adaptive-music-stems
description: Slice AI-generated BGM tracks into phase-aligned, click-free, BPM-locked horizontal loop sections, zero-phase vertical intensity stems (low/mid/high), and bar-aligned transition stingers with ready-to-use Godot 4 AudioStreamInteractive & AudioStreamSynchronized (.tres) resources plus FMOD/Unity transition cue manifests. Use when the user wants to build adaptive or interactive game music, slice AI music into bar-locked exploration/combat/boss loops, split BGM into phase-aligned vertical intensity layers, fix loop clicks on bar boundaries, or export Godot 4 AudioStreamInteractive / AudioStreamSynchronized .tres or FMOD/Unity bar transition cues (自适应游戏音乐切分, 交互式BGM分轨, 节拍网格无缝循环, 垂直强度分层, 水平段落切换, Godot AudioStreamInteractive导出, AudioStreamSynchronized同步音轨, FMOD/Unity小节过渡点, 音乐无缝接缝与响度归一化).
---

# Adaptive Interactive Game Music Stem Slicer & Beat-Grid Transition Pipeline

Convert raw AI-generated BGM tracks (Suno, Udio, Stable Audio, Lyria, etc.) into phase-aligned, click-free, BPM-locked **horizontal re-sequencing** sections (`exploration`, `combat`, `boss`, `transition_stinger`) and **vertical intensity layers** (`stem_low_ambient`, `stem_mid_rhythm`, `stem_high_full`) that switch seamlessly on exact bar boundaries in **Godot 4.3+**, **FMOD**, and **Unity**.

## When to Use

- Turning a linear AI-generated music track into modular, bar-locked horizontal loops (`loop_01.wav`, `loop_02.wav`, ...) for state-driven transitions (Exploration -> Combat -> Boss).
- Creating strictly phase-aligned vertical intensity stems (`low_intensity`, `mid_intensity`, `high_intensity`) that crossfade smoothly without comb-filtering or timing drift.
- Eliminating loop-boundary clicks/pops with equal-power loop-tail wraparound crossfading and sub-2ms raised-cosine seam matching.
- Generating ready-to-import **Godot 4.3+** `AudioStreamInteractive` (`adaptive_music.tres`) and `AudioStreamSynchronized` (`adaptive_stems_sync.tres`) resources alongside FMOD/Unity bar cue manifests.

## Core DSP Principles

1. **Exact Sample-Accurate Bar Grid**:
   - $\text{samples\_per\_bar} = \text{round}\left(\text{sr} \times \frac{60}{\text{BPM}} \times \text{beats\_per\_bar}\right)$
   - Every horizontal section is sliced to an exact integer multiple `bars_per_section * samples_per_bar` so DAW, Godot, FMOD, and Unity playback clocks never drift over long sessions.
2. **Equal-Power Loop-Tail Wraparound + Zero-Click Seam Match**:
   - Wraps the natural trailing audio after the bar end (`audio[end : end + xfade]`) into the opening `xfade` window using $\sin/\cos$ equal-power gains ($\sin^2 + \cos^2 = 1$), followed by a symmetric 64-sample (~1.45 ms) raised-cosine boundary match so `|x[0] - x[-1]| < 0.01` with zero audible pop.
3. **Zero-Phase Vertical Intensity Layering (`sosfiltfilt`)**:
   - Uses forward-backward 2nd-order Butterworth filters (`scipy.signal.sosfiltfilt`), yielding exact 4th-order Linkwitz-Riley (LR4) magnitude slopes with **0-sample group delay**:
     - `stem_low_ambient.wav`: `< 450 Hz` sub-bass & warm pad foundation + subtle low-mid body (`-16 LUFS`).
     - `stem_mid_rhythm.wav`: `< 2800 Hz` harmonic body & rhythmic groove (`-15 LUFS`).
     - `stem_high_full.wav`: Full-spectrum combat mix + subtle `> 2500 Hz` air presence (`-14 LUFS`).
   - All 3 stems share strictly identical sample counts and `0` sample cross-correlation lag.
4. **ITU-R BS.1770-4 K-Weighted LUFS & True-Peak Limiting**:
   - Normalizes integrated loudness (default `-14.0 LUFS`) and enforces a `-1.0 dBTP` ceiling via zero-latency soft-knee limiting verified at 4x oversampling.

## CLI Usage

### Slice an AI BGM Track into Loops, Vertical Stems, Stinger & Godot `.tres`

```bash
python3 scripts/adaptive_music_stems.py slice raw_bgm.wav \
  --output-dir build/adaptive_bgm/ \
  --bpm 120 \
  --beats-per-bar 4 \
  --bars-per-section 4 \
  --target-lufs -14.0
```

**Outputs written to `--output-dir`:**
- `loop_01.wav`, `loop_02.wav`, ...  -  Bar-locked seamless horizontal loops (`exploration`, `combat`, `boss`, ...).
- `stem_low_ambient.wav`, `stem_mid_rhythm.wav`, `stem_high_full.wav`  -  Zero-phase vertical intensity stems (identical sample length).
- `stinger_transition.wav`  -  1-bar downbeat impact transition stinger.
- `adaptive_music.tres`  -  Godot 4.3+ `AudioStreamInteractive` resource configured with `TRANSITION_FROM_TIME_NEXT_BAR` (`2`), `TRANSITION_TO_TIME_START` (`1`), `FADE_CROSS` (`3`), and `stinger_transition.wav` as `filler_clip`.
- `adaptive_stems_sync.tres`  -  Godot 4.3+ `AudioStreamSynchronized` resource with all 3 vertical stems pre-wired.
- `music_stems_manifest.json`  -  Exact BPM, bar duration, loop boundary discontinuity (delta & dB), stem RMS/LUFS/true peak, phase lag, and FMOD/Unity bar cue timestamps.

### Built-In Self-Test

```bash
python3 scripts/adaptive_music_stems.py self-test
```

Synthesizes a 120 BPM 8-bar stereo track (sub-bass + stereo chord pad + kick/snare/hi-hat), runs `slice`, and verifies exact sample counts, identical stem lengths, 0-sample phase lag, loop boundary delta `< 0.01`, true peak `<= -1.0 dBTP`, and valid Godot 4 `.tres` syntax. Prints `SELF-TEST PASSED` with JSON metrics.

## Engine Integration

### Godot 4.3+ (`AudioStreamInteractive` & `AudioStreamSynchronized`)
1. Copy the output folder into your Godot project (matching `--res-prefix`, default `res://audio/music/`).
2. In the Godot **Import** dock, select `loop_*.wav` and `stem_*.wav`, enable **Loop Mode = Forward**, set **BPM** and **Bar Beats** if using Ogg/WAV beat-grid streams, and click **Reimport**.
3. Assign `adaptive_music.tres` to an `AudioStreamPlayer` and switch states on the next bar in GDScript:
   ```gdscript
   var playback := $MusicPlayer.get_stream_playback() as AudioStreamPlaybackInteractive
   playback.switch_to_clip_by_name(&"combat")
   ```
4. For vertical intensity layering, assign `adaptive_stems_sync.tres` (`AudioStreamSynchronized`) and tween layer volumes with `stream.set_sync_stream_volume(layer_idx, volume_db)`.

### FMOD Studio
- Create a Multi-Instrument or Loop Region spanning `section_duration_sec` with a Tempo Marker set to `bpm` and time signature `beats_per_bar/4`.
- Place **Transition Regions** quantized to **1 Bar** (matching `engine_exports.fmod_transition_cues_sec` in `music_stems_manifest.json`) and attach `stinger_transition.wav` inside the Transition Timeline.
- For vertical layering, stack `stem_low_ambient.wav`, `stem_mid_rhythm.wav`, and `stem_high_full.wav` on parallel tracks automated by a continuous `Intensity` parameter (`0.0 -> 1.0`).

### Unity
- Schedule horizontal bar switches sample-accurately using `AudioSettings.dspTime` and `engine_exports.unity_bar_cue_samples` (`AudioSource.PlayScheduled`).
- For vertical layering, trigger 3 `AudioSource` components with the exact same `PlayScheduled(startDspTime)` timestamp and drive `AudioMixer` exposed volume parameters.

## References

- [Godot 4 `AudioStreamInteractive` Documentation](https://docs.godotengine.org/en/stable/classes/class_audiostreaminteractive.html)
- [Godot 4 `AudioStreamSynchronized` Documentation](https://docs.godotengine.org/en/stable/classes/class_audiostreamsynchronized.html)
- [Godot `AudioStreamInteractive` C++ Enum Definitions (`audio_stream_interactive.h`)](https://github.com/godotengine/godot/blob/master/modules/interactive_music/audio_stream_interactive.h)
- [Adaptive Music: Horizontal Re-Sequencing & Vertical Layering Overview](https://starchild.music/blog/what-game-audio-middleware-taught-music-makers)
