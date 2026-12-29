#!/usr/bin/env python3
"""Run independent saved-Blender-rig fixture regression for secondary motion QA."""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
SKILL=ROOT/"skills/game-secondary-motion-qa"

def run(blender, out):
    out = out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    base=[blender,"-b","--disable-autoexec","--python-exit-code","1"]
    subprocess.run([*base,"--python",str(SKILL/"tools/make_fixture.py"),"--",str(out)],check=True)
    for name in ("rigid","smooth","bad","smooth-reopened"):
        source="smooth" if name=="smooth-reopened" else name
        subprocess.run([*base,str(out/(source+".blend")),"--python",str(SKILL/"tools/sample_blender.py"),"--",
                        str(out/"manifest.json"),str(out/(name+".json"))],check=True)
    assert json.loads((out/"smooth.json").read_text())==json.loads((out/"smooth-reopened.json").read_text())
    for name,expected in (("smooth",0),("bad",1)):
        p=subprocess.run([sys.executable,str(SKILL/"scripts/secondary_motion_qa.py"),"audit",
                          str(out/"rigid.json"),str(out/(name+".json")),"--output",str(out/(name+"-report.json")),
                          "--root-limit-mm","0.1","--step-limit-mm","8","--main-limit-mm","0.01",
                          "--angle-limit-deg","0.1","--min-motion-mm","1"])
        assert p.returncode==expected,(name,p.returncode)
    ok=json.loads((out/"smooth-report.json").read_text());bad=json.loads((out/"bad-report.json").read_text())
    assert ok["status"]=="PASS"
    assert bad["checks"]["root_lock"]["status"]=="PASS" and bad["checks"]["main_action"]["status"]=="PASS"
    assert bad["checks"]["step_jump"]["status"]=="FAIL"
    assert bad["collision_pairs"]["hair:face"]["baked_hit_indices"]==[4]
    assert ok["strands"]["short_hair"]["max_step_mm"]<3
    print("BLENDER INTEGRATION PASSED (smooth accepted, jump and collision rejected, reopen exact)")

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--blender",default="blender");p.add_argument("--output",type=Path)
    args=p.parse_args()
    if args.output: run(args.blender,args.output)
    else:
        with tempfile.TemporaryDirectory(prefix="secondary-motion-qa-") as d: run(args.blender,Path(d))
if __name__=="__main__":main()
