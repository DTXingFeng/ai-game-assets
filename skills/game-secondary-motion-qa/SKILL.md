---
name: game-secondary-motion-qa
description: Verify baked hair, cloth, accessory or other secondary bone motion against the same rigid main action: anchor-local root lock, maximum frame-to-frame jump, post-stop offset, preserved main poses and explicit evaluated mesh surface overlap. Use after Blender/native physics baking or manual secondary motion when animation looks stiff, snaps, drifts or penetrates adjacent geometry (头发惯性、裙摆摆动、物理烘焙、抽搐与穿模验收). Not a physics simulator, automatic rig generator or automatic collision correction.
---

# Secondary motion QA after baking

Use the existing DCC physics solver (e.g. Blender rigid body springs or cloth), not an invented waveform presented as a simulation. Keep an immutable mother model. Use its independently named protected main bones, strand root/tip bones and forbidden mesh pair list. Bake the solver's final transforms to a separate editable animation. Reopen it and audit actual evaluated poses/meshes rather than simulator proxy collisions alone.

1. Create an identically timed **rigid baseline**, without secondary motion, and a baked candidate. Declare head/body parent anchors, protected main bones, meaningful root and tip markers, intended stop index, units and sample rate. For strand groups use consistent root and tip semantics; record a separate row for each group whose motion matters. Never compare different camera/main action or silently normalize different character sizes.
2. Use the optional Blender sampler, or output the same trace from other DCCs. Prefer evaluated deformed meshes for explicit forbidden collision pairs (face, neck, collar, accessories; hair-to-hair only where contact is disallowed). Check bind/rest pose too. Do not use colliders alone as evidence of mesh separation.
3. Run the audit with project-defined tolerances in metres/mm and degrees. It reports the offending strand/sample and independent collision pair/frame indices. A rigid reference with no actual secondary response fails the activity gate; absent collision observations produce WARN, not PASS.
4. Compare at the same sampling rate, including sharp stop and recovery. More damping can reduce jumps **and** unwantedly reduce expression. Use offset, acceleration and post-stop peaks as diagnostics, not a universal aesthetic threshold. Review real-speed video and slow-motion at genuine higher sample rate, not repeated low-FPS frames. If collision fails, adjust declared native constraints or local pose correction, then resample the whole clip.
5. For production, validate separately at unseen actions, other body/hair/costume proportions, fast transitions, loop boundaries and target engine playback. Use [motion reference](../game-motion-reference-pipeline/SKILL.md) for main contact checks and [variant consistency](../character-variant-consistency/SKILL.md) for rendered still variants.

## CLI

```bash
QA=skills/game-secondary-motion-qa/scripts/secondary_motion_qa.py
python "$QA" self-test
python "$QA" demo-input /tmp/secondary-traces

# Optional: read already-baked Blender projects with no automatic source scripts.
SAMPLER=skills/game-secondary-motion-qa/tools/sample_blender.py
blender -b rigid.blend --disable-autoexec --python-exit-code 1 --python "$SAMPLER" -- manifest.json rigid.json
blender -b baked.blend --disable-autoexec --python-exit-code 1 --python "$SAMPLER" -- manifest.json baked.json
python "$QA" audit rigid.json baked.json --output qa.json \
  --root-limit-mm 0.1 --step-limit-mm 8 --main-limit-mm 0.01 --angle-limit-deg 0.1 --min-motion-mm 1
```

The thresholds above are **examples**, not defaults or quality promises. The numeric audit only requires NumPy; Blender is optional for native trace sampling. See [trace contract](references/trace-contract.md) and [reproducible validation](../../docs/validation/secondary-motion-2026-12-29.md).

The audit does not infer bones from hair meshes, choose stiffness/damping for you, generate collision correction shapes, verify physical accuracy, detect complete enclosure, detect undeclared pairs, certify continuous-time clearance between samples, assess aesthetic quality or export finished sprite sheets. It cannot prove that a keyframed animation came from a physics engine. A PASS is restricted to the declared checks and observations.
