---
name: character-variant-consistency
description: Validate same-canvas expression, portrait, costume-detail or other explicitly localized character PNG variants using an independently declared edit mask, exact protected RGBA/visible-pixel comparison, CIEDE2000 diagnostics, alpha-aware pixel-lock composition and A/B blink preview. Use after model-generated local edits when non-edited areas must not flash or change color, contrast, alignment or alpha. (角色差分, 眨眼测试, 闪切一致性, 局部编辑保真, 色差检测, 差分图合成)
---

# Character Variant Consistency

This is **A/B rapid-switch consistency**, not animating a character's eyelids. A variant may be aesthetically excellent and still fail if unchanged hair, clothing, line art or skin flickers when switching expression images.

## Selection and contracts

Use for lossless variants of one shared source at the same pose/canvas/registration. Deliberate pose shifts, camera changes, global recoloring, complex lighting changes, etc. are not invariant outside an arbitrary mask; declare the permitted region or use a different QA method.

1. Keep the source PNG immutable. Prefer the existing layered master and re-use static parts; ask the visual model to edit only a target detail. A larger generation context mask is useful, but the **actual permitted edit mask must be independently specified before inspecting the candidate**. Do not infer it from the pixel difference.
2. Input reference and candidate: single-frame 8-bit PNG on identical canvas, sRGB or untagged assumed sRGB; matching color metadata. ICC-tagged/non-sRGB inputs must be explicitly normalized first. No automatic resizing, registration, profile conversion or destructive source overwrite.
3. Allowed edit mask: same-size opaque grayscale/1-bit PNG, zero = locked, any nonzero = permitted. The optional blend mask separately controls composition weights from 0 to 255; nonzero blend support must be inside the allowed region. A mask covering all visible reference content or an empty mask is rejected as incomplete.
4. Use strict `check`: outside allowed support, any alpha change or RGB change on visible pixels fails. Fully transparent RGB-only differences do not render and are ignored. `PASS` only establishes protected-pixel invariance and nonempty visible edit, **not** artistic quality or correct intended emotion. A no-op yields WARN; invalid inputs yield INCOMPLETE.
5. Diagnostic CIEDE2000 compares linear-light compositing over black and white backgrounds. Report mean/p95/max, worst local tile, protected boundary band, signed Lab shift, contrast ratio and changed-pixel count. Do not treat a universal ΔE threshold as a human perception guarantee. Use the actual A/B preview and independent visual review, especially inside the edited region and seams.
6. To repair, `compose` copies original bytes outside the independently allowed region, and copies candidate inside full-weight areas. Optional feather weights blend in premultiplied linear light without transparent fringes. It preserves even invisible source RGB outside the mask; reload output and check round-trip. Do not hide a geometry mismatch by forcibly aligning; regenerate the candidate if necessary.
7. Opt-in `--experimental-global-lut` only for already aligned candidates with suspected global color drift. It estimates a per-channel mapping from identical-alpha near-opaque locked anchors and rejects inadequate or nonmonotonic support or failed spatial holdout. The holdout residual threshold is a conservative model-fit guard, not a universal perceptual law. Clipping, nonlinear local edits and geometric drift are not reversible by this method. Review the edited patch afterward.

## CLI

```bash
SCRIPT=skills/character-variant-consistency/scripts/variant_consistency.py

# Inspect independently supplied candidates, preserving originals.
python "$SCRIPT" check --reference base.png --candidate happy.png sad.png \
  --edit-mask allowed_face_detail.png --report variant_qa.json --evidence-dir evidence

# Compose only the intended edit, then audit the actual final PNG.
python "$SCRIPT" compose --reference base.png --candidate happy.png \
  --edit-mask allowed_face_detail.png --blend-mask feather.png \
  --output happy_locked.png --report happy_locked_qa.json --evidence-dir repaired_evidence

# Optional experimental calibration, only with suitable aligned, wide-color anchors:
# add --experimental-global-lut to compose

python "$SCRIPT" self-test
```

Outputs: JSON with SHA-256 identities, exact protected change counts, diagnostic metrics and scope; optional transparent protected-leak overlay and lossless A/B APNG (450 ms/frame, open in a compatible viewer). Check exits 1 for FAIL, 2 for INCOMPLETE, and 0 for PASS/WARN (inspect report). Compose reports before and after verification. No-overwrite applies to outputs and evidence.

## Upstream/downstream routing

- `comfyui-cloud-bridge` or another authorized model: create the candidate patch from the same reference. Do not substitute the generated full image for the original master.
- This skill validates the **relationship** between variant and original, not the absolute quality of either; the master orchestrator should not infer variant groups or a semantic mask from filenames.
- `game-asset-qa-gate`: subsequently check format, alpha fringe, sprite constraints or atlases as appropriate. Do not normalize/resize individual approved variants independently afterward; recheck final raster/engine previews.
- [Skill lifecycle policy](../../docs/skill-management.md), [research and validation](../../docs/validation/variant-consistency.md).
