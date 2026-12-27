---
name: game-motion-reference-pipeline
description: Build fixed-camera neutral 3D proxy motion reference frames from explicitly supplied skeletal joint poses and verify limb length, planted contact, sliding, framing and exact loop closure. Use before model-driven character animation or video-to-sprite production when a white-model motion guide is needed (白膜动作参考、固定相机、脚底接触、循环动作验收). Not a motion generator, video model, or autonomous anatomical inference tool.
---

# Model-neutral motion reference

A video generation model may follow undesired camera motion or change limb lengths/contacts when guided only by text. Author or extract explicit joint poses from a licensed animation/rig (prefer the user's DCC or existing native exporter); fix the camera and timing before generating the final style. The neutral proxy is an original simplified 3D capsule renderer for a portable reference, not a replacement for actual authored animation skinning.

1. Export joint positions, fixed orthographic camera, bone radii, frame rate, contact markers and **intended** planted phases; use world coordinates or a known root-motion compensation track. Do not pretend to infer contacts from joint bounding boxes.
2. Audit the clip: length invariance vs first authored pose, contact height, planted movement between consecutive samples, clipping and optional exact loop closure. Fix source poses rather than warping generated art to pass. Omit contacts only if intent is unknown; the report will mark contact NOT_EVALUATED.
3. Render the neutral reference sequence using the fixed camera. Stitch frames at declared FPS for a video model if needed; keep reference frames and manifest. Choose a model/provider only according to the user workflow. Do **not** call paid video/image models without authorization.
4. After actual generation, compare output contact/timing/identity against the reference using independently aligned tracking or semantic observations; use the existing [sprite stabilizer](../ai-spritesheet-stabilizer/SKILL.md) for physical sprite-sheet repair. Never claim the neutral reference passes on the generated character merely because the reference itself passes.

```bash
python scripts/motion_reference.py demo-input example.json # reach cycle; --kind step for planted step
python scripts/motion_reference.py audit example.json
python scripts/motion_reference.py generate example.json guide
python scripts/motion_reference.py self-test
```

See [manifest and projection](references/manifest.md) for the exact schema and units. The rendering path uses an original CPU z-buffer and sphere-swept capsule proxies with a neutral background, no model inference, no external motion assets, no GPU. It has no boneskin deformation, perspective, shadows, foot IK or occlusion inpainting. More complex guides should be rendered in a native DCC using the same data contract. Inspired by [the Douyin white-model/video reference comparison](https://www.douyin.com/video/7636006532487941416); the video provider and artistic result are not tested here.
