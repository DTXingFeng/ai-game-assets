# Douyin-informed production contracts (2026-12-27)

Scope: four additions to the original 29-skill collection; three new skills and one extension. These are independent implementations of durable production contracts, not copies of video tutorials, libraries or private generated art. No paid model/API inference, no new Python dependencies. Final repository suite: 33/33 script self-tests across 32 skills passed. Source clips were researched from their public descriptions/text; not frame-by-frame video replication.

| Candidate | Source and method | Implemented | Boundary |
|---|---|---|---|
| Scene-level QA | [RepinSky, Dec 8, Pixelcore](https://www.douyin.com/video/7716900934441307432); [Pixelcore MIT source](https://github.com/xikhar/pixelcore) | Independent visible support/anchor measurements, actual transform traces, registered local lighting invariance | Does not run Pixelcore/WebGL, infer foreground semantics or render Godot screenshots |
| Procedural VFX | [Dec 7 PixelFX demo](https://www.douyin.com/video/7716491720828947750); [PixelFX upstream MIT and NOTICE](https://github.com/patch-gg/pixelfx) | Two original CPU primitives, 120Hz deterministic time, straight-alpha color plus additive intensity, asset manifests | Not the 244-effect library; excludes original code/assets/font; no complex final animation/lighting guarantee |
| Hard-surface | [RepinSky Dec 5 Forma](https://www.douyin.com/video/7715797040608955690); [Sculta upstream release and license history](https://github.com/wrong-nebula/sculta/releases) | Independently authored adapter, external pinned CLI, strict CSG and GLB QA; original relay fixture | Sculta v0.5.1 is external GPL-3.0-or-later; no vendored binary or code; one geometry per named part contract |
| White-model reference | [May 2026 three animation approaches](https://www.douyin.com/video/7636006532487941416) | Fixed orthographic neutral capsule reference, explicit contact/length/loop/framing checks | No video-model inference, final style matching, automatic mocap, or photoreal rendering |

Related prior source lead: [疯猫算法, Dec 31 2025, Dual Grid 16 tiles](https://www.douyin.com/video/7589867051767478143). Its public transcript documents the shifted logical/visual grid and 4-bit corner combinations. This is a directly relevant explainer, not confirmation that it is the exact video formerly used by the maintainer to distill the seamless terrain skill.

## 1. Private real-scene check: Lanternfall

The previous original AI-art Godot room is an optional local fixture, not part of the public repo. [verify_lanternfall_scene.py](verify_lanternfall_scene.py) reconstructs loose sprites from the shipped atlas/source rectangles and extracts actual player-driver/background positions from the recorded headless physics replay. It compares the earlier placement **formula applied to the final level layout**, final shipped placement, and hypothetical corrected anchor-only data. Ground is evaluated against the actual platform alpha within a manually selected top band (0..22%), using 2-world-pixel tolerance and known solid prop center-bottom anchors for this scene only. The reconstructed support-mask SHA256 is `1a991c04649a2c8bf4a5f56ebd10d0182a56a1497214fbb2fa0c61f3a5921725`.

| Prop | Earlier formula gap px | Shipped gap px | Anchor-only proposed correction px |
|---|---:|---:|---:|
| Mushrooms 42 | 10.859 | 4.217 | 0 |
| Mushrooms 321 | 7.476 | 0.804 | 0 |
| Mushrooms 618 | 8.759 | 2.087 | 0 |
| Mushrooms 945 | 9.744 | 3.072 | 0 |
| Checkpoint | 17.180 | 4.538 | 0 |
| Gate | 14.294 | 4.622 | 0 |

Baseline 0/6, shipped 1/6, proposed anchor-only 6/6 pass. This is a numerical check of artwork surface and explicit placement, not human pixel-perfect perception or proof of a visually repaired scene; the actual demo project was not modified. Alpha-derived surface positions are an explicit proxy; ambiguous grass/overhang regions require a separately authored support mask.

The shipped background has maximum origin-fit residual 0.000001px against its measured scroll driver and authored factor 15/1280; fractional transforms existed in the actual headless telemetry. It fails multi-depth because only one layer is present. The earlier CPU preview rounded positions; this is a separate presentation issue. Synthetic tests detect deliberately quantized transforms, missing support, penetration, and registered color drift. No actual Pixelcore/WebGL or GPU lighting replay was run.

```sh
python docs/validation/verify_lanternfall_scene.py /path/to/extracted/Lanternfall new-evidence-dir
```

## 2. CPU VFX

```sh
python skills/game-vfx-flipbook-pipeline/scripts/procedural_vfx.py generate spark-burst /tmp/burst-21 --color '#73f4dc' --fps 24 --seed 21
python skills/game-vfx-flipbook-pipeline/scripts/procedural_vfx.py generate pulse-ring /tmp/ring-21 --color '#ffb85d' --fps 30 --seed 21
python skills/game-asset-qa-gate/scripts/asset_qa_gate.py check-2d /tmp/burst-21/color.png --pot-policy ignore
```

Both 1024×512 POT atlases, 25 and 31 frames including terminal blank. No primitive clipping. Same seed yields bitwise identical PNGs; different seeds change burst; shared 24/30 fps ticks are byte-identical; at least one light pixel outside visible color confirms independent additive buffer. The burst straight-alpha gate reports 0.000% dirty RGB fringe after frame-local bleed. Hashes (RGBA/RGB, actual tested files):

- Burst color `cd3042517672ff0b48d6d773cfb16814631eaa609ff4d2bd48114240f21e29f3`, light `ffb33f59c658dadf0085097d4df0361ab3485819538102882364001a973eb99e`.
- Ring color `7e9dabe937b984b8c77c81cb3b229f91a4f5072c5a640c61c8d807de2efb8b4f`, light `765a181ccd5c14c0a1ddc5bf23f48d874d05ee50881295de10aa75fdb3ed1011`.

This is an original regression-quality particle primitive, not a promise of professional VFX. The light buffer is explicit 8-bit linear intensity, no alpha; use a matching additive material and review blending, color transforms and saturation in the actual renderer. No music, audio or third-party effect assets involved.

## 3. External hard-surface fixture

Installed externally in a scratch directory, official npm registry package `sculta-3d@0.5.1`, download integrity SHA512 `ud03eDaYiVI3yuR0RHlCXDKaMzAHvAyg0gmbmPpnw/Nio4KRyXskFm5zpueK8ox/IC/yoA7J4IGtn43dh/p5Kw==`; tar paths verified, no install scripts run. The project does not redistribute this GPL package. The MIT adapter takes an explicit path to an independently installed executable and version. Tested Node WASM CLI reported `sculta 0.5.1`.

```sh
python skills/game-hard-surface-csg/scripts/hard_surface.py generate \
  skills/game-hard-surface-csg/references/relay.sculta /tmp/relay-proof \
  --tool /path/to/installed/bin/sculta.mjs --version 0.5.1 --min-parts 4 --min-materials 4
```

Original relay source SHA256 `eeeaad31921be15abe7ec09c2c5b0ddb00073b4ff0a49be3bdea490b583f6539`. Actual output 29,812-byte GLB, SHA256 `feb62b02d22af1d831c8b721f71ac8998c8d2455dd16cef12dbbb5c31b086eb6`. 4 independently named parts, 652 triangles, 4 used materials, all watertight and consistent winding after per-geometry diagnostic position weld, zero boundaries/nonmanifold/degenerate faces; three mounting holes visible in top view and frame genus 3 in external observation. Actual strict CLI `bad = box(1,1,1) | cut(box(2,2,2))` rejection exit 3, no output. No GPL code copied. The adapter rejects invalid observation, approximate booleans, missing parts/materials and failed topology before publication; no visual/commercial sculpture certification.

## 4. White-model reference

```sh
python skills/game-motion-reference-pipeline/scripts/motion_reference.py demo-input /tmp/reach.json
python skills/game-motion-reference-pipeline/scripts/motion_reference.py generate /tmp/reach.json /tmp/reach-guide
python skills/game-motion-reference-pipeline/scripts/motion_reference.py demo-input /tmp/step.json --kind step
python skills/game-motion-reference-pipeline/scripts/motion_reference.py generate /tmp/step.json /tmp/step-guide
```

Both use 192×192, 12fps, one immutable orthographic camera. Original 9-pose reach cycle tested 18 planted contacts, zero adjacent planted slip, maximum relative bone-length drift 2.06e-16; joint loop deviation 0, first/terminal rendered PNG bytes identical. Original 13-pose one-step fixture includes a lifted foot and two end contacts, 15 planted contact checks, zero measured adjacent planted slip, max relative length drift 4.63e-16. It is a nonloop clip. Tests also reject deliberately shifted/lifted planted feet, loop mismatch and out-of-frame geometry. This is a neutral sphere-swept 3D capsule guide, not a motion model, aesthetic gait guarantee or proof that a video generator preserves those contacts.

## Actual Godot 4.8 resource and playback check

For a separate empty Godot project, copy the external relay `asset.glb` as `assets/relay.glb`; copy the burst directory's `color.png`, `light.png`, `vfx_manifest.json` to `assets/`. Copy [verify_distilled_import.gd](verify_distilled_import.gd) into its project root. Run:
```sh
godot --headless --editor --path /path/to/proof-project --import --quit
godot --headless --path /path/to/proof-project --script res://verify_distilled_import.gd
```

Executed with Godot 4.8.stable.official.6b1d9928d: 4 mesh nodes, 4 surfaces, 4 materials, 652 triangles imported; both VFX textures registered at 1024×512; created 25 atlas frames and actual playback advanced to frame 4. Headless verifies resource binding and playback only; GPU additive blend and game visual rendering remain unverified.
