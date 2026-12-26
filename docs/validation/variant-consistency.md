# Character differential / A-B blink consistency

## Motivation and provenance

A character differential asset should not flash in hair, skin, clothing, line art, lighting, hue or contrast outside its declared edit scope when quickly toggling between variants. "Blink test" here means comparing images, not facial animation.

Independent implementation inspired by:
- [PIE-Bench/Direct Inversion](https://cure-lab.github.io/PnPInversion/) — separate source preservation and edit quality; editing masks are independent annotations.
- [Blended Diffusion](https://omriavrahami.com/blended-diffusion-page/) and [Blended Latent Diffusion](https://omriavrahami.com/blended-latent-diffusion-page/) — region-limited editing, but final protected pixel invariants must actually be checked.
- [Qwen-Image-Layered](https://github.com/QwenLM/Qwen-Image-Layered) — layered editing can isolate changes rather than regenerate all of a character.
- [Sharma, Wu and Dalal's CIEDE2000 implementation notes and test data](https://www.hajim.rochester.edu/ece/sites/gsharma/ciede2000/) — four reference color pairs used for independent implementation verification.

No pretrained model, third-party art or third-party implementation code is bundled. These are independently relevant technical sources, not claims of original short-video provenance.

## Acceptance policy

For declared localized changes on identical same-space PNG canvases: protected visible RGB and alpha are invariant; hidden RGB under zero alpha is not a display difference. An independent marked area must be selected before measuring the candidate; a too-wide mask can conceal bad changes. Separate generation context, allowed edit support, and optional blend weights. `PASS` is not proof of artistic intent, patch boundary harmony, or compatibility on every engine/shader. Report no-op as WARN, malformed/invalid comparisons as INCOMPLETE. Use lossless APNG evidence (same frames on a common canvas), protected-change overlay and masked metrics, with human/independent visual review for economics of change inside the mask.

Color diagnostics use D65/sRGB with near-opaque equal-alpha anchors for signed Lab mean shift and L* contrast. CIEDE2000 mean/p95/max, tile and boundary ring are descriptive, not fixed human JND rules. Invisible RGB is ignored in QA but exact source bytes are retained outside mask in composition. Optional global per-channel LUT fitting is explicitly experimental, rejects nonmonotonic/insufficient support, and uses a spatial held-out fit guard. It cannot fix geometric drift or recover values lost to clipping/quantization.

## Reproduce

```bash
pip install -r requirements.txt
python skills/character-variant-consistency/scripts/variant_consistency.py self-test
python scripts/fetch_validation_fixtures.py --out-dir /path/to/fixtures
python docs/validation/verify_variant_consistency.py /path/to/fixtures
```

Expected: four published CIEDE2000 reference values match to 1e-4; positive/no-op/hidden RGB, simulated warm/brightness/contrast/alpha/shift/local changes, too-wide-mask trap, soft premultiplied Alpha blending, invalid masks, out-of-support blend rejection, calibration, JSON exit codes, exact PNG roundtrip and lossless A/B APNG roundtrip. Six real CC0 Kenney sprites (source and hashes in [fixtures.json](fixtures.json)) each exercise local valid edit PASS, injected protected global drift FAIL, then exact source-lock composite PASS.
    
A separate private generated 1206x1305 character illustration was used with simulated local edits, not fresh diffusion inference. Seven simulated failure modes and two expected passing cases evaluated correctly; the original illustration is not in the repository. The reference source-lock was verified byte-for-byte outside edit support. Example prototype observations: subtle R+2/B−2 changed 99.995% of protected visible pixels; tiny hair-region drift affected 0.548% while mean ΔE00 was 0.0061 and p95 was 0. A too-wide mask hid 1128 changed context pixels in a separately controlled test. These are reproducible research conditions, not model-quality statistics.

Further evidence needed: authorized real expression-difference pairs from several generation providers; varying color profiles normalized to common sRGB; stylized/high-detail art, feathered seam visual quality, and engine import/filter/texture-compression behavior. Do not claim a diffusion model has passed or failed this benchmark without its actual outputs.
