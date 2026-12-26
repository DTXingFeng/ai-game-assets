#!/usr/bin/env python3
"""Lossless same-canvas character variant QA, with explicit edit support.

Uses sRGB straight-alpha PNG inputs and user/agent-supplied independent masks.
No model inference, image registration, or aesthetic certification.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, PngImagePlugin
from scipy import ndimage as ndi

def linearize(x):
    return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)
def encode(x):
    x=np.clip(x,0,1)
    return np.where(x<=.0031308,x*12.92,1.055*x**(1/2.4)-.055)
def to_lab(rgb):
    x=linearize(rgb)
    xyz=x@np.array([[.4124564,.2126729,.0193339],[.3575761,.7151522,.1191920],[.1804375,.0721750,.9503041]])
    xyz/=np.array([.95047,1,1.08883])
    f=np.where(xyz>216/24389,np.cbrt(xyz),(24389/27*xyz+16)/116)
    return np.stack([116*f[...,1]-16,500*(f[...,0]-f[...,1]),200*(f[...,1]-f[...,2])],axis=-1)
def de00(a,b):
    L1,A1,B1=np.moveaxis(a,-1,0); L2,A2,B2=np.moveaxis(b,-1,0)
    C1=np.hypot(A1,B1); C2=np.hypot(A2,B2); C=(C1+C2)/2
    G=.5*(1-np.sqrt(C**7/(C**7+25**7)))
    p1,p2=(1+G)*A1,(1+G)*A2
    c1,c2=np.hypot(p1,B1),np.hypot(p2,B2)
    h1=np.mod(np.degrees(np.arctan2(B1,p1)),360);h2=np.mod(np.degrees(np.arctan2(B2,p2)),360)
    dh=h2-h1
    dh=np.where(c1*c2==0,0,np.where(dh>180,dh-360,np.where(dh< -180,dh+360,dh)))
    dH=2*np.sqrt(c1*c2)*np.sin(np.radians(dh/2))
    dL=L2-L1;dC=c2-c1
    lb=(L1+L2)/2; cb=(c1+c2)/2
    hs=h1+h2
    hb=np.where(c1*c2==0,hs,np.where(abs(h1-h2)<=180,hs/2,np.where(hs<360,(hs+360)/2,(hs-360)/2)))
    T=1-.17*np.cos(np.radians(hb-30))+.24*np.cos(np.radians(2*hb))+.32*np.cos(np.radians(3*hb+6))-.20*np.cos(np.radians(4*hb-63))
    SL=1+.015*(lb-50)**2/np.sqrt(20+(lb-50)**2)
    SC=1+.045*cb;SH=1+.015*cb*T
    RT=-2*np.sqrt(cb**7/(cb**7+25**7))*np.sin(np.radians(60*np.exp(-((hb-275)/25)**2)))
    return np.sqrt(np.maximum(0,(dL/SL)**2+(dC/SC)**2+(dH/SH)**2+RT*(dC/SC)*(dH/SH)))

def check_reference_pairs():
    # Published Sharma et al test pairs, expected CIEDE2000 values.
    for a,b,expected in [
      ([50,2.6772,-79.7751],[50,0,-82.7485],2.0425),
      ([50,3.1571,-77.2803],[50,0,-82.7485],2.8615),
      ([50,2.8361,-74.0200],[50,0,-82.7485],3.4412),
      ([50,-1.3802,-84.2814],[50,0,-82.7485],1.0000)
    ]:
        assert abs(float(de00(np.array(a),np.array(b)))-expected)<.0001

def composite(im,bg):
    a=im[...,3:4]/255.
    return encode(linearize(im[...,:3]/255.)*a+linearize(np.array(bg)/255.)*(1-a))
# CIEDE2000 equations verified against Sharma et al reference test pairs.
# https://www.hajim.rochester.edu/ece/sites/gsharma/ciede2000/
SRGB_CHRM = (.3127, .3290, .64, .33, .30, .60, .15, .06)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_png(path, mask=False):
    """Read one 8-bit PNG; reject implicit profile changes and lossy/animated inputs."""
    path = Path(path)
    with path.open("rb") as f:
        header = f.read(29)
    if len(header) < 29 or header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR":
        raise ValueError(f"{path.name}: expected a PNG")
    depth = header[24]
    if depth != 8 and not (mask and depth == 1):
        raise ValueError(f"{path.name}: expected 8-bit PNG (or 1-bit mask)")
    with Image.open(path) as im:
        if getattr(im, "n_frames", 1) != 1:
            raise ValueError(f"{path.name}: animated PNG is not a source asset")
        if im.getexif().get(274, 1) != 1:
            raise ValueError(f"{path.name}: normalize EXIF orientation first")
        if mask:
            if im.mode not in ("1", "L") or "transparency" in im.info:
                raise ValueError("Mask must be an opaque 1-bit or grayscale PNG; black=locked, white=allowed.")
            return np.array(im.convert("L")), {}
        if im.mode not in ("RGB", "RGBA", "P", "L", "LA"):
            raise ValueError(f"{path.name}: unsupported PNG mode {im.mode}")
        info = {k: im.info[k] for k in ("icc_profile", "srgb", "gamma", "chromaticity") if k in im.info}
        if "gamma" in info and abs(info["gamma"] - .45455) > .0001:
            raise ValueError("Non-sRGB PNG gamma; convert both sources to common sRGB first.")
        if "chromaticity" in info and not np.allclose(info["chromaticity"], SRGB_CHRM, atol=.0001, rtol=0):
            raise ValueError("Non-sRGB chromaticity; convert both sources to common sRGB first.")
        if "icc_profile" in info:
            # A name alone cannot authenticate arbitrary ICC contents. Require
            # explicit normalization to untagged or standard PNG sRGB metadata.
            raise ValueError("ICC-tagged PNG: explicitly convert both files to 8-bit sRGB PNG and strip the ICC tag before strict comparison.")
        return np.array(im.convert("RGBA")), info


def validate(base, variant, allowed):
    if base.shape != variant.shape or base.ndim != 3 or base.shape[-1] != 4 or base.shape[:2] != allowed.shape:
        raise ValueError("Reference, variant, and mask must share the exact canvas; do not silently align them.")
    if not allowed.any():
        raise ValueError("Empty edit mask; supply the actual allowed region.")
    if not ((~allowed) & (base[..., 3] > 0)).any():
        raise ValueError("No visible protected reference pixels; an all-covering mask cannot demonstrate consistency.")


def audit(base, variant, allowed, tile=64, ring_px=5):
    """Check the visible pixel invariant; descriptive color differences are not perceptual gates."""
    allowed = allowed.astype(bool)
    validate(base, variant, allowed)
    protected = ~allowed
    visible = np.maximum(base[..., 3], variant[..., 3]) > 0
    rgb_changed = np.any(base[..., :3] != variant[..., :3], axis=-1)
    alpha_changed = base[..., 3] != variant[..., 3]
    changed = alpha_changed | (rgb_changed & visible)
    leaked = protected & changed
    region = protected & visible
    target_changes = int((allowed & changed).sum())
    # Render on both dark/light grounds in linear light; ignore invisible RGB.
    de = []
    for bg in ((0, 0, 0), (255, 255, 255)):
        de.append(de00(to_lab(composite(base[region], bg)), to_lab(composite(variant[region], bg))))
    delta = np.maximum(*de)
    heat = np.zeros(allowed.shape, dtype=np.float32); heat[region] = delta
    opaque = protected & (base[..., 3] >= 250) & (base[..., 3] == variant[..., 3])
    if opaque.any():
        a = to_lab(base[..., :3][opaque] / 255.)
        b = to_lab(variant[..., :3][opaque] / 255.)
        mean_lab = np.mean(b-a, axis=0).tolist()
        s = float(np.std(a[:, 0]))
        contrast = float(np.std(b[:, 0])/s) if s > 1e-9 else None
    else:
        mean_lab = contrast = None
    tile_scores = []
    for y in range(0, allowed.shape[0], tile):
        for x in range(0, allowed.shape[1], tile):
            r = region[y:y+tile, x:x+tile]
            if r.any():
                tile_scores.append((float(heat[y:y+tile, x:x+tile][r].mean()), x, y))
    worst = max(tile_scores, default=(0., 0, 0))
    ring = (ndi.binary_dilation(allowed, iterations=ring_px) & region) if ring_px > 0 else np.zeros_like(allowed)
    status = "FAIL" if leaked.any() else ("PASS" if target_changes else "WARN")
    report = {
        "status": status,
        "scope": "lossless protected visible pixels and alpha only; visual intent and allowed-region quality are not certified",
        "reason": "PROTECTED_PIXEL_DRIFT" if leaked.any() else ("NO_VISIBLE_EDIT" if not target_changes else "PROTECTED_PIXELS_IDENTICAL"),
        "protected_visible_pixels": int(region.sum()),
        "protected_changed_pixels": int(leaked.sum()),
        "protected_changed_ratio": float(leaked.sum()/region.sum()),
        "protected_alpha_changed_pixels": int((alpha_changed & protected).sum()),
        "allowed_changed_pixels": target_changes,
        "hidden_rgb_only_changes_ignored": int((rgb_changed & ~visible & protected).sum()),
        "de00_mean": float(delta.mean()), "de00_p95": float(np.percentile(delta, 95)),
        "de00_max": float(delta.max()),
        "worst_tile": {"x": worst[1], "y": worst[2], "size": tile, "mean_de00": worst[0]},
        "protected_boundary_ring_mean_de00": float(heat[ring].mean()) if ring.any() else None,
        "near_opaque_anchor_count": int(opaque.sum()),
        "signed_mean_delta_Lab": mean_lab,
        "contrast_L_std_ratio": contrast,
    }
    return report, heat, leaked


def compose(base, candidate, allowed, blend=None):
    """With no soft mask, paste only approved pixels. Soft selection uses linear premultiplied interpolants."""
    allowed = allowed.astype(bool)
    validate(base, candidate, allowed)
    weights = allowed.astype(np.uint8)*255 if blend is None else np.asarray(blend, dtype=np.uint8)
    if weights.shape != allowed.shape or ((weights > 0) & ~allowed).any():
        raise ValueError("Blend mask extends outside the independently declared allowed edit mask.")
    output = base.copy()
    full = weights == 255
    output[full] = candidate[full]
    soft = (weights > 0) & (weights < 255)
    if soft.any():
        a, b = base[soft].astype(np.float64)/255, candidate[soft].astype(np.float64)/255
        w = weights[soft, None]/255.
        alpha = (1-w)*a[:, 3:4]+w*b[:, 3:4]
        rgbp = (1-w)*linearize(a[:, :3])*a[:, 3:4]+w*linearize(b[:, :3])*b[:, 3:4]
        rgb = np.zeros_like(rgbp)
        np.divide(rgbp, alpha, out=rgb, where=alpha > 0)
        output[soft] = np.rint(np.concatenate((encode(rgb), alpha), axis=1)*255).clip(0,255).astype(np.uint8)
    # Preserves even invisible RGB bytes outside allowed, not just rendered pixels.
    assert np.array_equal(base[~allowed], output[~allowed])
    return output


def experimental_lut(base, candidate, allowed):
    """Optional global photometric hypothesis, never run automatically.

    Fit conditional median per channel using a spatial train/holdout split.
    Reject nonmonotonic LUTs, insufficient support, and poor held-out residual.
    This is not geometric registration or a general style-transfer method.
    """
    anchor = (~allowed) & (base[..., 3] >= 250) & (base[..., 3] == candidate[..., 3])
    yy, xx = np.indices(anchor.shape)
    split = ((yy//16+xx//16) % 2) == 0
    train = anchor & split; hold = anchor & ~split
    if min(train.sum(), hold.sum()) < 256:
        raise ValueError("Insufficient aligned near-opaque calibration anchors.")
    x, y = candidate[train, :3], base[train, :3]
    hx, hy = candidate[hold, :3], base[hold, :3]
    lut = np.zeros((3, 256), dtype=np.uint8)
    patch = allowed & (candidate[..., 3] > 0)
    if not patch.any():
        raise ValueError("No visible candidate patch for color calibration.")
    for k in range(3):
        table = np.full(256, np.nan)
        ids = np.argsort(x[:, k], kind="stable")
        values, target = x[ids, k], y[ids, k]
        starts = np.r_[0, np.where(np.diff(values.astype(int)) != 0)[0]+1]
        ends = np.r_[starts[1:], len(values)]
        for a, b in zip(starts, ends):
            table[values[a]] = np.median(target[a:b])
        known = np.flatnonzero(np.isfinite(table))
        pv = candidate[..., k][patch]
        if len(known) < 16 or np.any(np.diff(table[known]) < 0) or pv.min() < known[0] or pv.max() > known[-1]:
            raise ValueError("Calibration color coverage/monotonicity check failed; use a new aligned candidate.")
        lut[k] = np.rint(np.interp(np.arange(256), known, table[known])).clip(0,255)
    pred = np.column_stack([lut[k, hx[:, k]] for k in range(3)])
    pre = float(np.abs(hx.astype(float)-hy).mean())
    post = float(np.abs(pred.astype(float)-hy).mean())
    # Deliberately conservative: only a near-global pointwise color mismatch.
    # Not a perceptual acceptability threshold. Geometry/complex edits must be regenerated.
    if pre <= post + 1e-6 or post > 1.0:
        raise ValueError(f"Calibration rejected: held-out RGB MAE {pre:.4f} -> {post:.4f}; require improvement and residual <= 1 code value.")
    out = candidate.copy()
    for k in range(3):
        out[..., k][patch] = lut[k, candidate[..., k][patch]]
    return out, {"experimental": True, "train_anchors": int(train.sum()), "heldout_anchors": int(hold.sum()),
                 "heldout_rgb_mae_before": pre, "heldout_rgb_mae_after": post,
                 "warning": "Patch color and semantic correctness still require review; quantization/clipping cannot be undone."}


def ensure_new(path):
    p = Path(path)
    if p.exists() or p.is_symlink():
        raise ValueError(f"Will not overwrite existing file: {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def save_png(path, rgba, info, **kwargs):
    pnginfo = PngImagePlugin.PngInfo()
    if "srgb" in info: pnginfo.add(b"sRGB", bytes([info["srgb"]]))
    if "gamma" in info: pnginfo.add(b"gAMA", round(info["gamma"]*100000).to_bytes(4,"big"))
    if "chromaticity" in info:
        pnginfo.add(b"cHRM", b"".join(round(x*100000).to_bytes(4,"big") for x in info["chromaticity"]))
    Image.fromarray(rgba).save(path, format="PNG", pnginfo=pnginfo, **kwargs)


def save_evidence(directory, stem, base, variant, heat, leaked, info):
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    # Red overlay only where protected pixels actually differ. Brightness
    # visualizes ΔE up to 3; even subthreshold/transparent alpha errors marked.
    overlay = np.zeros_like(base); overlay[..., 0] = 255
    overlay[..., 3] = np.where(leaked, np.maximum(64, np.minimum(255, heat/3*255)), 0).astype(np.uint8)
    h = ensure_new(directory / (stem + "_protected_leak.png"))
    Image.fromarray(overlay).save(h)
    p = ensure_new(directory / (stem + "_blink.png"))
    save_png(p, base, info, save_all=True, append_images=[Image.fromarray(variant)],
             duration=[450,450], loop=0, disposal=[0,0], blend=[0,0])
    return {"protected_leak_overlay": str(h), "blink_preview_apng": str(p)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    def common(p):
        p.add_argument("--reference", required=True, type=Path)
        p.add_argument("--edit-mask", required=True, type=Path)
        p.add_argument("--report", type=Path)
        p.add_argument("--evidence-dir", type=Path)
    check = sub.add_parser("check", help="Check one or more variants against independent edit support.")
    common(check); check.add_argument("--candidate", required=True, type=Path, nargs="+")
    cp = sub.add_parser("compose", help="Create a lossless localized patch, preserving the reference outside edit support.")
    common(cp); cp.add_argument("--candidate", required=True, type=Path)
    cp.add_argument("--blend-mask", type=Path); cp.add_argument("--output", required=True, type=Path)
    cp.add_argument("--experimental-global-lut", action="store_true", help="Opt in to conservative held-out color calibration; review patch afterward.")
    sub.add_parser("self-test")
    a = parser.parse_args(argv)
    if a.cmd == "self-test":
        self_test(); return 0
    try:
        base, info = load_png(a.reference); mask, _ = load_png(a.edit_mask, mask=True)
        allowed = mask > 0
        paths = a.candidate if a.cmd == "check" else [a.candidate]
        report = {"reference_sha256": digest(a.reference), "edit_mask_sha256": digest(a.edit_mask),
                  "canvas": list(base.shape[:2][::-1]), "color_space": "sRGB (assumed for untagged PNG)",
                  "variants": []}
        if a.report:
            ensure_new(a.report)
            if a.cmd == "compose" and a.report.resolve() == a.output.resolve():
                raise ValueError("Report and image output must be different files.")
        for index, path in enumerate(paths):
            candidate, ci = load_png(path)
            if ci != info:
                raise ValueError("PNG color metadata differs; normalize both to the same explicitly chosen sRGB encoding.")
            before, heat, leak = audit(base, candidate, allowed)
            result = {"candidate": path.name, "candidate_sha256": digest(path), "before": before}
            if a.cmd == "compose":
                if a.output.suffix.lower() != ".png":
                    raise ValueError("Image output must have a .png extension.")
                out_path = ensure_new(a.output)
                blend = load_png(a.blend_mask, mask=True)[0] if a.blend_mask else None
                if a.experimental_global_lut:
                    candidate, cal = experimental_lut(base, candidate, allowed); result["calibration"] = cal
                candidate = compose(base, candidate, allowed, blend)
                after, heat, leak = audit(base, candidate, allowed)
                result["after"] = after
                save_png(out_path, candidate, info)
                reloaded, output_info = load_png(out_path)
                if not np.array_equal(candidate, reloaded) or output_info != info:
                    raise ValueError("PNG round-trip changed pixels or color metadata.")
                result["output"] = str(out_path)
                result["output_sha256"] = digest(out_path)
            if a.evidence_dir:
                result["evidence"] = save_evidence(a.evidence_dir, f"{index:02d}_{path.stem}", base, candidate, heat, leak, info)
            report["variants"].append(result)
        statuses = [v.get("after", v["before"])["status"] for v in report["variants"]]
        report["status"] = "FAIL" if "FAIL" in statuses else ("WARN" if "WARN" in statuses else "PASS")
        payload = json.dumps(report, indent=2, allow_nan=False)
        if a.report:
            with a.report.open("x", encoding="utf-8") as f:
                f.write(payload+"\n")
        print(payload)
        return 1 if report["status"] == "FAIL" else 0
    except (ValueError, OSError) as e:
        print(json.dumps({"status":"INCOMPLETE","error":str(e)}, ensure_ascii=False))
        return 2


def self_test():
    check_reference_pairs()
    h, w = 128, 160
    y, x = np.indices((h,w))
    base = np.stack((x+30, y+20, (x+y)//2+40, np.full_like(x,253)),axis=-1).astype(np.uint8)
    base[:4, :, 3] = 0
    allowed = (x-82)**2+(y-68)**2 < 17**2
    good = base.copy(); good[allowed,:3] = [136,119,104]
    assert audit(base,good,allowed)[0]["status"] == "PASS"
    assert audit(base,base,allowed)[0]["status"] == "WARN"
    b = good.copy(); b[:4,:,:3] = 255
    assert audit(base,b,allowed)[0]["status"] == "PASS"
    warm = good.copy(); warm[...,0] += 2; warm[...,2] -= 2
    bright = good.copy(); bright[...,:3] += 1
    contrast = good.copy(); contrast[...,:3] = np.clip(np.rint(1.025*good[...,:3]-3.2),0,255).astype(np.uint8)
    shift = np.roll(good,1,axis=1)
    alpha = good.copy(); alpha[20,20,3] -= 1
    hair = good.copy(); hair[20,20,0] += 5
    for b in (warm, bright, contrast, shift, alpha, hair):
        assert audit(base,b,allowed)[0]["status"] == "FAIL"
        locked = compose(base,b,allowed)
        assert np.array_equal(locked[~allowed],base[~allowed])
        assert audit(base,locked,allowed)[0]["status"] == "PASS"
    inner = ndi.binary_erosion(allowed,iterations=3)
    crop = compose(base,warm,allowed)
    assert audit(base,crop,allowed)[0]["status"] == "PASS"
    assert audit(base,crop,inner)[0]["status"] == "FAIL"
    soft = allowed.astype(np.uint8)*128
    mixed = compose(base,good,allowed,soft)
    assert np.array_equal(mixed[~allowed],base[~allowed]) and np.any(mixed[allowed] != base[allowed])
    # Soft interpolation of opaque red to fully transparent blue: no blue halo.
    a=np.array([[[255,0,0,255],[255,0,0,255]]],dtype=np.uint8)
    b=np.array([[[0,0,255,0],[255,0,0,255]]],dtype=np.uint8)
    out=compose(a,b,np.array([[True,False]]),np.array([[128,0]],dtype=np.uint8))
    assert tuple(out[0,0]) == (255,0,0,127)
    for bad in (np.ones_like(allowed), np.zeros_like(allowed)):
        try: audit(base,good,bad)
        except ValueError: pass
        else: raise AssertionError("invalid mask accepted")
    try: compose(base,good,allowed,np.full_like(soft,255))
    except ValueError: pass
    else: raise AssertionError("out-of-support blend accepted")
    corrected, cal = experimental_lut(base,bright,allowed)
    assert cal["heldout_rgb_mae_after"] < cal["heldout_rgb_mae_before"]
    fixed=compose(base,corrected,allowed)
    assert np.array_equal(fixed[allowed],good[allowed])
    # End-to-end file IO, color metadata, CLI, exact APNG frame comparability.
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp); info={"srgb":0,"gamma":.45455}
        for path, img in ((p/"base.png",base),(p/"candidate.png",warm)):
            save_png(path,img,info)
        Image.fromarray(allowed.astype(np.uint8)*255).save(p/"mask.png")
        assert main(["check","--reference",str(p/"base.png"),"--candidate",str(p/"candidate.png"),"--edit-mask",str(p/"mask.png"),"--report",str(p/"bad.json")]) == 1
        assert main(["compose","--reference",str(p/"base.png"),"--candidate",str(p/"candidate.png"),"--edit-mask",str(p/"mask.png"),"--output",str(p/"fixed.png"),"--evidence-dir",str(p/"evidence"),"--report",str(p/"ok.json")])==0
        fixed, fi=load_png(p/"fixed.png")
        assert fi==info and np.array_equal(fixed[~allowed],base[~allowed])
        with Image.open(p/"evidence"/"00_candidate_blink.png") as blink:
            assert blink.n_frames==2
            first=np.array(blink.convert("RGBA"));blink.seek(1);second=np.array(blink.convert("RGBA"))
            assert np.array_equal(first,base) and np.array_equal(second,fixed)
    print("SELF-TEST PASSED: strict mask, negative cases, color references, soft alpha, calibration and PNG/APNG roundtrip")


if __name__ == "__main__":
    sys.exit(main())
