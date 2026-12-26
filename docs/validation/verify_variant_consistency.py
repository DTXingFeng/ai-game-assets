#!/usr/bin/env python3
"""Reproducible CC0 real-sprite regression, no model inference or private art."""
import argparse
import importlib.util
import json
from pathlib import Path
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location("variants", ROOT/"skills/character-variant-consistency/scripts/variant_consistency.py")
v=importlib.util.module_from_spec(spec); spec.loader.exec_module(v)

def run(fixtures):
    results=[]
    manifest=json.loads((ROOT/"docs/validation/fixtures.json").read_text())
    selected=[a for a in manifest["assets"] if a["path"].startswith("kenney/")]
    for item in selected:
        path=fixtures/item["path"]
        assert v.digest(path)==item["sha256"], f"Fixture hash mismatch: {path.name}"
        base,_=v.load_png(path)
        # Define independent edit support before modifying a known source.
        y,x=np.where(base[...,3]>=250)
        assert len(y)>32,path
        iy,ix=y[len(y)//2],x[len(x)//2]
        yy,xx=np.indices(base.shape[:2])
        allowed=((yy-iy)**2+(xx-ix)**2<9)&(base[...,3]>=250)
        assert allowed.any() and ((~allowed)&(base[...,3]>0)).any()
        good=base.copy()
        good[allowed,0]=np.where(good[allowed,0]<254,good[allowed,0]+1,good[allowed,0]-1)
        assert v.audit(base,good,allowed)[0]["status"]=="PASS"
        drift=good.copy()
        visible=drift[...,3]>0
        drift[visible,2]=np.where(drift[visible,2]>0,drift[visible,2]-1,drift[visible,2]+1)
        before=v.audit(base,drift,allowed)[0]
        assert before["status"]=="FAIL"
        fixed=v.compose(base,drift,allowed)
        after=v.audit(base,fixed,allowed)[0]
        assert after["status"]=="PASS" and np.array_equal(base[~allowed],fixed[~allowed])
        results.append({"asset":path.name,"sha256":v.digest(path),"before":before,"after":after})
    assert len(results)==6
    print(json.dumps(results,indent=2))
    print("6 real CC0 sprites: local edit PASS, injected global drift FAIL, composed locked region PASS")
if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("fixtures",type=Path)
    run(parser.parse_args().fixtures)
