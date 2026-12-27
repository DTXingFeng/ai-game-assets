#!/usr/bin/env python3
"""Check declared 2D contact anchors, measured camera/layer transforms and layer-local pixels.
No engine/semantics inference: use independent visible-support masks and runtime telemetry.
"""
import argparse, hashlib, json, math, tempfile
from pathlib import Path
import numpy as np
from PIL import Image

def finite(x, name):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        raise ValueError(f"{name} must be a finite number")
    return float(x)

def vec(x, name, size=2):
    if not isinstance(x, list) or len(x) != size:
        raise ValueError(f"{name} must be a {size}-element list")
    return np.array([finite(v, name) for v in x], dtype=float)

def mask(path):
    with Image.open(path) as im:
        if im.format != "PNG" or getattr(im, "n_frames", 1) != 1:
            raise ValueError(f"Expected single-frame PNG mask: {path.name}")
        if im.mode == "L":
            return np.array(im)
        if "A" in im.getbands():
            return np.array(im.getchannel("A"))
        raise ValueError("Support must be an L or alpha-bearing PNG")

def rgba(path):
    with Image.open(path) as im:
        if im.format != "PNG" or im.n_frames != 1:
            raise ValueError("Expected single-frame PNG")
        if im.info.get("icc_profile"):
            raise ValueError("Normalize ICC profiles consistently before comparison")
        return np.array(im.convert("RGBA"))

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def resolve(root, value):
    if not isinstance(value, str) or not value:
        raise ValueError("Expected relative file path")
    # Inputs are explicitly declared by the caller; allow relative ../ for separate assets.
    return (root / value).resolve()

def status_row(name, kind, status, **kw):
    return dict(id=name, kind=kind, status=status, **kw)

def contact(entry, root):
    name = entry["id"]
    origin = vec(entry["surface_origin"], "surface_origin")
    size = vec(entry["surface_size"], "surface_size")
    anchor = vec(entry["anchor_world"], "anchor_world")
    if np.any(size <= 0):
        raise ValueError("surface_size must be positive")
    tol = finite(entry.get("tolerance", 1.0), "tolerance")
    radius = finite(entry.get("radius_px", 1), "radius_px")
    threshold = finite(entry.get("alpha_threshold", 128), "alpha_threshold")
    band = vec(entry.get("band", [0, 1]), "band")
    if tol < 0 or not (0 <= radius <= 32) or not 1 <= threshold <= 255 or not (0 <= band[0] < band[1] <= 1):
        raise ValueError("Invalid contact threshold, radius or band")
    path = resolve(root, entry["surface_mask"])
    a = mask(path)
    h, w = a.shape
    x = (anchor[0] - origin[0]) / size[0] * w
    if not 0 <= x < w:
        return status_row(name, "contact", "FAIL", reason="anchor outside support extent", anchor=anchor.tolist())
    lo = max(0, int(math.floor(x-radius))); hi = min(w, int(math.floor(x+radius))+1)
    y0 = max(0, int(math.floor(band[0]*h))); y1 = min(h, int(math.ceil(band[1]*h)))
    ys = []
    for col in range(lo, hi):
        pix = np.flatnonzero(a[y0:y1, col] >= threshold)
        if len(pix):
            ys.append(float(pix[0]+y0))
    if len(ys) < max(1, math.ceil((hi-lo)*0.5)):
        return status_row(name, "contact", "INCOMPLETE", reason="no reliable visible support in declared band", mask_sha256=digest(path))
    sy = float(origin[1] + np.median(ys)*size[1]/h)
    gap = sy - float(anchor[1]) # positive gap = hovering, negative = penetration
    return status_row(name, "contact", "PASS" if abs(gap)<=tol+1e-9 else "FAIL",
                      signed_gap_world=round(gap,6), surface_y=round(sy,6), anchor=anchor.tolist(),
                      tolerance=tol, support_columns=len(ys), checked_columns=hi-lo,
                      mask_sha256=digest(path))

def parallax(entry):
    name = entry["id"]
    factors = entry["factors"]
    if any(not isinstance(entry.get(k,False),bool) for k in ("require_depth","require_subpixel")):
        raise ValueError("Depth and subpixel policies must be booleans")
    samples = entry["samples"]
    tol = finite(entry.get("tolerance",0.075),"tolerance")
    if tol<0 or not isinstance(factors,dict) or not factors or len(samples)<3:
        raise ValueError("Need declared layer factors, >=3 samples and nonnegative tolerance")
    fac = {k:vec(v, "layer factor") for k,v in factors.items()}
    if any(np.any((f<0)|(f>1)) for f in fac.values()):
        raise ValueError("Factors must be in [0,1]")
    cam = np.array([vec(s["camera"],"camera") for s in samples])
    movement = cam-cam[0]
    if float(np.max(np.ptp(cam,axis=0))) < 1:
        return status_row(name,"parallax","INCOMPLETE",reason="camera displacement < 1 pixel")
    if any(set(s["layers"])!=set(fac) for s in samples):
        raise ValueError("Each sample must have all and only declared measured layer origins")
    details = {}
    for k,f in fac.items():
        obs=np.array([vec(s["layers"][k], "layer origin") for s in samples])
        exp = obs[0] - movement*f
        residual = np.linalg.norm(obs-exp,axis=1)
        # Measured position delta, not absolute fractional part (constant fractional origin is irrelevant).
        actual_delta=obs-obs[0]
        expected_delta=exp-exp[0]
        expected_fractional = np.any(np.abs(expected_delta-np.rint(expected_delta))>max(1e-6,min(tol,0.1)))
        quantized = bool(expected_fractional and np.all(np.abs(actual_delta-np.rint(actual_delta))<1e-6))
        need_subpixel=bool(entry.get("require_subpixel",False))
        s="PASS" if np.max(residual)<=tol+1e-9 and not (need_subpixel and quantized) else "FAIL"
        details[k]={"status":s,"max_error_world":round(float(np.max(residual)),6),"integer_delta_only":quantized,
                    "fractional_expected":bool(expected_fractional)}
    distinct = len({tuple(f.tolist()) for f in fac.values()})
    distinct_motion = len({tuple(np.round((movement*f).ravel(),6)) for f in fac.values()})
    enough_depth=not entry.get("require_depth",False) or distinct_motion>=2
    outcome="PASS" if enough_depth and all(v["status"]=="PASS" for v in details.values()) else "FAIL"
    if outcome=="PASS" and entry.get("require_subpixel",False) and not any(v["fractional_expected"] for v in details.values()):
        outcome="INCOMPLETE"
    return status_row(name,"parallax",outcome,distinct_factors=distinct,distinct_sampled_motions=distinct_motion,
                      depth_sufficient=enough_depth,samples=len(samples),layers=details,tolerance=tol)

def rigidity(entry, root):
    name=entry["id"]
    filepaths=[resolve(root,p) for p in entry["registered_frames"]]
    if len(filepaths)<2: raise ValueError("Need at least two registered, layer-local frames")
    ref=rgba(filepaths[0])
    region=mask(resolve(root,entry["unchanged_mask"]))>=128
    if region.shape!=ref.shape[:2] or not np.any(region):
        raise ValueError("Independent unchanged mask must match frames and be nonempty")
    if not np.any(region & (ref[:,:,3]>0)):
        raise ValueError("Unchanged region contains no visible reference pixels")
    limit=finite(entry.get("max_code_delta",0),"max_code_delta")
    if not 0<=limit<=255: raise ValueError("max_code_delta outside 0..255")
    diagnostics=[]
    for p in filepaths[1:]:
        cand=rgba(p)
        if cand.shape!=ref.shape: raise ValueError("Registered layer frames must match exactly")
        visible=region & ((ref[:,:,3]>0)|(cand[:,:,3]>0))
        diff=np.abs(ref.astype(np.int16)-cand.astype(np.int16))
        selected=diff[visible]
        mx=int(selected.max()) if len(selected) else 0
        count=int(np.count_nonzero(np.any(selected>limit,axis=1)))
        diagnostics.append({"sha256":digest(p),"max_rgba_delta":mx,"changed_pixels":count})
    return status_row(name,"rigidity","PASS" if all(d["changed_pixels"]==0 for d in diagnostics) else "FAIL",
                      reference_sha256=digest(filepaths[0]),mask_sha256=digest(resolve(root,entry["unchanged_mask"])),
                      scope="caller-registered layer-local samples; not arbitrary scene screenshots",comparisons=diagnostics)

def run(manifest):
    root=manifest.parent
    data=json.loads(manifest.read_text())
    if not isinstance(data,dict): raise ValueError("manifest must be an object")
    rows=[]
    ids=set()
    for kind,fn in (("contacts",lambda e:contact(e, root)),("parallax",parallax),("rigidity",lambda e:rigidity(e,root))):
        entries=data.get(kind,[])
        if not isinstance(entries,list): raise ValueError(f"{kind} must be a list")
        for i,e in enumerate(entries):
            name=e.get("id",f"{kind}:{i}") if isinstance(e,dict) else f"{kind}:{i}"
            try:
                if not isinstance(name,str) or not name or name in ids: raise ValueError("Missing or duplicate id")
                ids.add(name)
                rows.append(fn(e))
            except (KeyError,TypeError,ValueError,OSError,IndexError) as ex:
                rows.append(status_row(str(name),kind,"INCOMPLETE",reason=str(ex)))
    statuses=[row["status"] for row in rows]
    overall="INCOMPLETE" if not statuses or "INCOMPLETE" in statuses else "FAIL" if "FAIL" in statuses else "PASS"
    return {"status":overall,"checks":len(rows),"results":rows,
            "scope":"provided anchors, support geometry, transform telemetry and independently registered samples; no semantic inference or render certification"}

def self_test():
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)
        a=np.zeros((32,64),np.uint8); a[6:,:]=255; a[0,0]=255 # isolated decorative speck outside band
        Image.fromarray(a).save(p/"ground.png")
        base={"id":"good","surface_mask":"ground.png","surface_origin":[10,20],"surface_size":[128,64],
              "anchor_world":[60,32],"tolerance":.5,"band":[.10,.45]}
        assert contact(base,p)["status"]=="PASS"
        assert contact(dict(base,anchor_world=[60,27]),p)["signed_gap_world"]==5
        assert contact(dict(base,anchor_world=[60,35]),p)["signed_gap_world"]==-3
        assert contact(dict(base,anchor_world=[200,32]),p)["status"]=="FAIL"
        assert contact(dict(base,band=[0,.10]),p)["status"]=="INCOMPLETE"
        trace=[{"camera":[x,0],"layers":{"far":[20-x*.25,0],"near":[1-x*.75,0]}} for x in [0,1.25,3.5,7.25]]
        spec={"id":"parallax","factors":{"far":[.25,0],"near":[.75,0]},"samples":trace,
              "require_depth":True,"require_subpixel":True}
        assert parallax(spec)["status"]=="PASS"
        q=[dict(s,layers={k:[round(v[0]),0] for k,v in s["layers"].items()}) for s in trace]
        assert parallax(dict(spec,samples=q))["status"]=="FAIL"
        one={"id":"one","factors":{"far":[.25,0]},"samples":[dict(s,layers={"far":s["layers"]["far"]}) for s in trace],"require_depth":True}
        assert parallax(one)["status"]=="FAIL"
        ref=np.full((8,8,4),255,np.uint8); ref[0,0,3]=0
        drift=ref.copy(); drift[2,2,0]-=1
        same=ref.copy(); same[0,0,:3]=0
        for n,m in (("a",ref),("b",same),("c",drift)): Image.fromarray(m).save(p/f"{n}.png")
        Image.new("L",(8,8),255).save(p/"region.png")
        sp={"id":"rigid","registered_frames":["a.png","b.png"],"unchanged_mask":"region.png"}
        assert rigidity(sp,p)["status"]=="PASS"
        assert rigidity(dict(sp,registered_frames=["a.png","c.png"]),p)["status"]=="FAIL"
        f=p/"manifest.json"; f.write_text(json.dumps({"contacts":[base,dict(base,id="hover",anchor_world=[60,27])],"parallax":[spec],"rigidity":[sp]}))
        assert run(f)["status"]=="FAIL"
        f.write_text("{}"); assert run(f)["status"]=="INCOMPLETE"
    print("SELF-TEST PASSED: surface gap, penetration, missing support, parallax subpixels/depth, registered-light drift")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    s=sub.add_parser("check"); s.add_argument("manifest",type=Path); s.add_argument("--output",type=Path)
    sub.add_parser("self-test")
    args=parser.parse_args()
    if args.command=="self-test": self_test(); return 0
    try: report=run(args.manifest)
    except (ValueError,TypeError,OSError,KeyError) as ex: report={"status":"INCOMPLETE","reason":str(ex)}
    output=json.dumps(report,indent=2)
    if args.output: args.output.parent.mkdir(parents=True,exist_ok=True); args.output.write_text(output+"\n")
    print(output)
    return {"PASS":0,"FAIL":1,"INCOMPLETE":2}[report["status"]]
if __name__=="__main__": raise SystemExit(main())
