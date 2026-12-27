---
name: game-2d-scene-qa
description: Validate 2D scene placement against visible surface masks and authored contact anchors, check measured subpixel parallax and depth-layer transforms, and compare registered layer-local lighting samples. Use after engine import when props appear to float, sink or slide against the ground, or background depth and motion jitter on camera movement (场景接地、亚像素视差、场景级QA). Not a substitute for rendered visual inspection, asset segmentation or platform collision tests.
---

# 2D scene-level QA

A correct PNG/atlas and a valid collision shape do not imply correct visual placement. Contact points, artwork support surfaces, collision geometry and camera transforms are different inputs.

1. From the scene or a captured engine state, export **independently chosen contact anchors** in scene coordinates and the actual displayed support texture position/size. Do not infer ground semantics from the sprite's complete rectangular bbox. Provide a support mask (L or alpha PNG), with an authored vertical band isolating the appropriate walkable surface; for complex terrain use an explicit surface mask rather than a silhouette containing unrelated foliage.
2. Capture at least three actual camera/scroll-driver samples and the observed screen origins of the rendered layers. Supply intended parallax factors independently; do not derive the expectation by fitting measured positions. Require distinct motion when a multi-depth scene is intended. Require subpixel movement only for a scene that should not snap to an integer pixel lattice.
3. Optional: render individually isolated layer-local samples registered to the same coordinate system, and independently mark regions where lighting should stay unchanged. Do not apply this check to moving full-scene screenshots.
4. Run the gate, repair placement or camera code, and repeat using the same asset masks and a new observed trace. Supplement with actual engine screenshots at contact points and camera motion; correct transforms do not certify appearance.

```bash
python scripts/scene_qa.py check scene_manifest.json --output scene_qa_report.json
python scripts/scene_qa.py self-test
```

See [manifest contract](references/manifest.md). Positive signed y gap = hover; negative = sink. PASS describes only supplied checks; FAIL means a measured violation; INCOMPLETE means missing or invalid evidence (exit 2). Never suppress a physical gap by broadening tolerance unless intentional and documented. Keep existing level data untouched.

Inspired by [RepinSky's Pixelcore discussion](https://www.douyin.com/video/7716900934441307432) and [Pixelcore's view/lighting checks](https://github.com/xikhar/pixelcore); independent CPU implementation, not a WebGL renderer.
