#!/usr/bin/env python3
"""Optional private Lanternfall fixture reducer. No generated art is bundled with the repo.
Run with an extracted user's Lanternfall Godot project (including qa/replay.json).
"""
import argparse, json, subprocess, sys
from pathlib import Path
import numpy as np
from PIL import Image

REPO=Path(__file__).resolve().parents[2]
GATE=REPO/"skills/game-2d-scene-qa/scripts/scene_qa.py"

def check(manifest, path):
    path.write_text(json.dumps(manifest,indent=2)+"\n")
    result=subprocess.run([sys.executable,str(GATE),"check",str(path)],capture_output=True,text=True)
    if result.returncode not in (0,1,2):raise RuntimeError(result.stderr)
    return json.loads(result.stdout)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("project",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();r=a.project.resolve();out=a.output.resolve()
    if out.exists():raise SystemExit("Refuse overwrite; use a new evidence folder")
    out.mkdir(parents=True)
    level=json.loads((r/"level.json").read_text())
    meta=json.loads((r/"assets/atlas/world.json").read_text())["frames"]
    atlas=Image.open(r/"assets/atlas/world.png").convert("RGBA")
    images={}
    for path,d in meta.items():
        name=Path(path).stem;f=d["frame"];o=d["spriteSourceSize"];s=d["sourceSize"]
        part=atlas.crop((f["x"],f["y"],f["x"]+f["w"],f["y"]+f["h"]))
        im=Image.new("RGBA",(s["w"],s["h"])); im.paste(part,(o["x"],o["y"])); images[name]=im
    images["platform"].getchannel("A").save(out/"support.png")
    def anchor(name,x,y,scale,offset):
        im=images[name];alpha=np.array(im.getchannel("A"))
        # Explicit base-center policy for these particular solid props, not generic semantic segmentation.
        bottom=np.where(alpha>=128)[0].max()+1
        return [float(x),float(y+offset+(bottom-im.height/2)*scale)]
    contacts=[]
    fixtures=[d for d in level["decorations"] if d[0]=="mushrooms"]
    fixtures+= [["checkpoint",*level["checkpoint"],.97],["gate",*level["exit"],1.06]]
    for n,x,y,s in fixtures:
        px,py,w,h=min(level["platforms"],key=lambda p:abs(y-p[1])+(0 if p[0]<=x<=p[0]+p[2] else 1000))
        for phase in ["baseline-formula","actual-final"]:
            if n=="mushrooms":offset=-images[n].height*s/2+(3 if phase=="actual-final" else 0)
            elif n=="checkpoint":offset=-55 if phase=="actual-final" else -64
            else:offset=-68 if phase=="actual-final" else -74
            dy=-4 if phase=="actual-final" else 0
            contacts.append({"id":f"{phase}-{n}-{x}","surface_mask":"support.png","surface_origin":[px,py+dy],
                             "surface_size":[w,h-dy],"anchor_world":anchor(n,x,y,s,offset),"tolerance":2.,
                             "radius_px":3,"band":[0,.22]})
    states=json.loads((r/"qa/replay.json").read_text())
    trace=[{"camera":s["player"],"layers":{"painted_bg":s["bg"]}} for s in states[::10] if not s["won"] and not s["failed"]]
    motion={"id":"actual-single-plate-depth","factors":{"painted_bg":[15/1280,0]},"samples":trace,"tolerance":.2,"require_depth":True,"require_subpixel":True}
    original=check({"contacts":contacts,"parallax":[motion]},out/"original.json")
    corrected=[]; gaps={x["id"]:x.get("signed_gap_world") for x in original["results"] if x["kind"]=="contact"}
    for c in contacts:
        if not c["id"].startswith("actual-final"):continue
        gap=gaps[c["id"]]
        if gap is None:raise ValueError("Cannot propose correction without measured support")
        corrected.append(dict(c,id=c["id"].replace("actual-final","proposed-correction"),
                              anchor_world=[c["anchor_world"][0],c["anchor_world"][1]+gap]))
    proposed=check({"contacts":corrected},out/"proposed.json")
    report={"actual_and_baseline":original,"proposed_only":proposed,"notes":"Baseline formula applied to final level layout; actual-final is the shipped scene placement. Proposed anchors changed only in manifest, not the scene. No private generated asset is redistributed."}
    (out/"comparison.json").write_text(json.dumps(report,indent=2)+"\n")
    for v in original["results"]+proposed["results"]: print(v["id"],v["status"],v.get("signed_gap_world",v.get("layers")))
    assert all(v["status"]=="PASS" for v in proposed["results"])
    return 0
if __name__=="__main__":raise SystemExit(main())
