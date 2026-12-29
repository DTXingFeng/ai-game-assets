#!/usr/bin/env python3
"""Compare a baked secondary-motion trace against the same rigid main action."""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

VERSION = 1

def array(value, shape, name):
    a = np.asarray(value, dtype=float)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"{name}: expected finite {shape}, got {a.shape}")
    return a

def validate(t):
    if t.get("version") != VERSION or t.get("units") != "m":
        raise ValueError("expected trace version 1, world metres")
    frames = t["frames"]
    fps = float(t["fps"])
    if not math.isfinite(fps) or fps <= 0 or len(frames) < 3:
        raise ValueError("need positive fps and at least 3 frames")
    times = np.array([float(f["time_s"]) for f in frames])
    if not np.isfinite(times).all() or not np.allclose(np.diff(times), 1/fps, rtol=1e-6, atol=1e-9):
        raise ValueError("frames must be consecutive uniform samples at declared fps")
    if not isinstance(t.get("stop_index"), int) or not 0 < t["stop_index"] < len(frames)-1:
        raise ValueError("stop_index must leave samples before and after stop")
    anchors = set(frames[0]["anchors"])
    strands = set(frames[0]["strands"])
    if not anchors or not strands:
        raise ValueError("declare at least one protected transform and strand")
    collision_ids = t.get("collision_pairs", [])
    if not isinstance(collision_ids, list) or not all(isinstance(x, str) and x for x in collision_ids) or len(set(collision_ids)) != len(collision_ids):
        raise ValueError("collision_pairs must be unique nonempty strings")
    for i, f in enumerate(frames):
        if set(f["anchors"]) != anchors or set(f["strands"]) != strands:
            raise ValueError(f"frame {i}: anchor/strand sets changed")
        for name, value in f["anchors"].items():
            m = array(value, (4,4), f"{name} transform")
            r = m[:3,:3]
            if not np.allclose(m[3], [0,0,0,1], atol=1e-7) or not np.allclose(r.T@r, np.eye(3), atol=1e-5) or not np.isclose(np.linalg.det(r), 1, atol=1e-5):
                raise ValueError(f"{name}: expected a proper rigid transform (no scale or shear)")
        for name, s in f["strands"].items():
            if s["anchor"] not in anchors or s["anchor"] != frames[0]["strands"][name]["anchor"]:
                raise ValueError(f"{name}: missing or changed anchor")
            array(s["root"], (3,), f"{name} root")
            array(s["tip"], (3,), f"{name} tip")
        obs = f.get("surface_overlap", {})
        if not isinstance(obs, dict) or set(obs) != set(collision_ids) or any(type(n) is not int or n < 0 for n in obs.values()):
            raise ValueError(f"frame {i}: incomplete or invalid collision observations")
    return frames, fps, times, sorted(anchors), sorted(strands), collision_ids

def local_point(s, m, which):
    return m[:3,:3].T @ (np.asarray(s[which], dtype=float)-m[:3,3])

def peak(v):
    i = int(np.argmax(v))
    return float(v[i]), i

def audit(rigid, baked, *, root_limit_mm, step_limit_mm, main_limit_mm, angle_limit_deg, min_motion_mm):
    rr, fps, times, anchors, strands, pairs = validate(rigid)
    bb, fps2, times2, anchors2, strands2, pairs2 = validate(baked)
    if fps != fps2 or times.shape != times2.shape or not np.allclose(times,times2,rtol=0,atol=1e-8) or rigid["stop_index"] != baked["stop_index"] or anchors != anchors2 or strands != strands2 or pairs != pairs2:
        raise ValueError("rigid and baked traces must share time grid, stop index, protected anchors, strands and collision pairs")
    if any(rr[0]["strands"][n]["anchor"] != bb[0]["strands"][n]["anchor"] for n in strands):
        raise ValueError("rigid and baked strand anchors differ")
    limits = [root_limit_mm, step_limit_mm, main_limit_mm, angle_limit_deg,min_motion_mm]
    if not all(math.isfinite(x) and x >= 0 for x in limits) or step_limit_mm == 0 or min_motion_mm == 0:
        raise ValueError("thresholds must be finite, non-negative; step and activity thresholds must be positive")
    stop = rigid["stop_index"]
    report = {"version": VERSION, "fps": fps, "frames": len(rr), "stop_index": stop,
              "thresholds": dict(zip(("root_mm","step_mm","main_mm","angle_deg","min_motion_mm"),limits)),
              "checks": {}, "strands": {}, "collision_pairs": {}}
    checks = report["checks"]
    ro = np.array([[f["anchors"][n] for n in anchors] for f in rr])
    bo = np.array([[f["anchors"][n] for n in anchors] for f in bb])
    dis = np.linalg.norm(ro[:,:,:3,3]-bo[:,:,:3,3],axis=-1)*1000
    rel = np.swapaxes(ro[:,:,:3,:3],-2,-1) @ bo[:,:,:3,:3]
    ang = np.degrees(np.arccos(np.clip((np.trace(rel,axis1=-2,axis2=-1)-1)/2,-1,1)))
    main_mm=float(dis.max()); main_deg=float(ang.max())
    checks["main_action"]={"status":"PASS" if main_mm<=main_limit_mm and main_deg<=angle_limit_deg else "FAIL","max_translation_mm":main_mm,"max_rotation_deg":main_deg}
    active = False; drift_fail = False; step_fail=False; rigid_fail=False
    for n in strands:
        anchor=rr[0]["strands"][n]["anchor"]
        rmat=ro[:,anchors.index(anchor)]; bmat=bo[:,anchors.index(anchor)]
        def track(frames,mats,key):
            return np.array([local_point(f["strands"][n],m,key) for f,m in zip(frames,mats)])
        rroot=track(rr,rmat,"root")
        broot=track(bb,bmat,"root")
        rtip=track(rr,rmat,"tip")
        btip=track(bb,bmat,"tip")
        # The reference is required to be actually rigid in anchor-space.
        rigid_drift=float(max(np.linalg.norm(rroot-rroot[0],axis=1).max(),
                              np.linalg.norm(rtip-rtip[0],axis=1).max())*1000)
        rigid_fail |= rigid_drift > root_limit_mm
        # All quantities are anchor-local; world translation/rotation alone cannot fake motion.
        root=np.linalg.norm(broot-rroot,axis=1)*1000
        offset=(btip-rtip)*1000
        motion=np.linalg.norm(offset,axis=1)
        step=np.linalg.norm(np.diff(offset,axis=0),axis=1)
        acc=np.linalg.norm(np.diff(offset,n=2,axis=0),axis=1)*fps**2
        max_motion, _=peak(motion); max_root, root_frame=peak(root)
        max_step, step_idx=peak(step)
        post_peak, post_idx=peak(motion[stop+1:])
        active |= max_motion>=min_motion_mm
        drift_fail |= max_root>root_limit_mm
        step_fail |= max_step>step_limit_mm
        report["strands"][n]={"anchor":anchor,"rigid_reference_drift_mm":rigid_drift,
                              "max_root_error_mm":max_root,"root_error_index":root_frame,
                              "max_offset_mm":max_motion,"max_step_mm":max_step,"step_end_index":step_idx+1,
                              "max_acceleration_mm_s2":float(acc.max()),
                              "post_stop_peak_mm":post_peak,"post_stop_peak_index":stop+1+post_idx,
                              "end_offset_mm":float(motion[-1])}
    checks["rigid_reference"]={"status":"FAIL" if rigid_fail else "PASS"}
    checks["root_lock"]={"status":"FAIL" if drift_fail else "PASS"}
    checks["step_jump"]={"status":"FAIL" if step_fail else "PASS"}
    checks["secondary_activity"]={"status":"PASS" if active else "FAIL","note":"nonzero motion is not proof of physically correct inertia or per-strand motion"}
    overlap_fail=False
    for pair in pairs:
        hit=[i for i,f in enumerate(bb) if f["surface_overlap"][pair]>0]
        baseline=[i for i,f in enumerate(rr) if f["surface_overlap"][pair]>0]
        overlap_fail |= bool(hit)
        report["collision_pairs"][pair]={"baked_hit_indices":hit,"rigid_hit_indices":baseline,
                                        "max_baked_triangle_pairs":max(f["surface_overlap"][pair] for f in bb)}
    checks["surface_overlap"]={"status":("FAIL" if overlap_fail else "PASS") if pairs else "NOT_EVALUATED",
                               "note":"declared evaluated triangle surface pairs only; containment or unsampled collisions not certified"}
    statuses=[x["status"] for x in checks.values()]
    report["status"]="FAIL" if "FAIL" in statuses else "WARN" if "NOT_EVALUATED" in statuses else "PASS"
    return report

def demo():
    def make(baked=False):
        frames=[]
        for i,x in enumerate([0,.03,.06,.06,.06,.06,.06]):
            a=i*.2 if i<3 else .4
            c,s=math.cos(a), math.sin(a)
            mat=np.array([[c,-s,0,x],[s,c,0,0],[0,0,1,0],[0,0,0,1]])
            delta=[0,0,.002,.006,.004,.002,0][i] if baked else 0
            to_world=lambda v: (mat[:3,:3]@v + mat[:3,3]).tolist()
            frames.append({"time_s":i/30,"anchors":{"head":mat.tolist()},
                           "strands":{"fringe":{"anchor":"head","root":to_world(np.array([0,.05,0])),
                                                "tip":to_world(np.array([delta,.05,-.1]))}},
                           "surface_overlap":{"hair:face":0}})
        return {"version":1,"units":"m","fps":30,"stop_index":2,"collision_pairs":["hair:face"],"frames":frames}
    return make(),make(True)

def self_test():
    from copy import deepcopy
    r,b=demo()
    kw=dict(root_limit_mm=.1,step_limit_mm=8,main_limit_mm=.01,angle_limit_deg=.01,min_motion_mm=1)
    a=audit(r,b,**kw)
    assert a["status"]=="PASS" and abs(a["strands"]["fringe"]["max_offset_mm"]-6)<1e-8
    assert audit(r,r,**kw)["checks"]["secondary_activity"]["status"]=="FAIL"
    bad=deepcopy(b);bad["frames"][3]["strands"]["fringe"]["tip"][0]+=.09
    assert audit(r,bad,**kw)["checks"]["step_jump"]["status"]=="FAIL"
    bad=deepcopy(b);bad["frames"][3]["strands"]["fringe"]["root"][0]+=.005
    assert audit(r,bad,**kw)["checks"]["root_lock"]["status"]=="FAIL"
    bad=deepcopy(b);bad["frames"][3]["anchors"]["head"][0][3]+=.005
    assert audit(r,bad,**kw)["checks"]["main_action"]["status"]=="FAIL"
    bad=deepcopy(b);bad["frames"][4]["surface_overlap"]["hair:face"]=3
    assert audit(r,bad,**kw)["collision_pairs"]["hair:face"]["baked_hit_indices"]==[4]
    for t in (r,b):
        t["collision_pairs"]=[]
        for f in t["frames"]: f["surface_overlap"]={}
    assert audit(r,b,**kw)["status"]=="WARN"
    bad=deepcopy(b);bad["frames"][4]["time_s"]+=.01
    try: audit(r,bad,**kw)
    except ValueError: pass
    else: raise AssertionError("irregular time accepted")
    print("SELF-TEST PASSED")

def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest="command",required=True)
    sub.add_parser("self-test")
    d=sub.add_parser("demo-input");d.add_argument("directory",type=Path)
    a=sub.add_parser("audit");a.add_argument("rigid",type=Path);a.add_argument("baked",type=Path);a.add_argument("--output",type=Path,required=True)
    for n in ("root-limit-mm","step-limit-mm","main-limit-mm","angle-limit-deg","min-motion-mm"):
        a.add_argument("--"+n,type=float,required=True)
    args=p.parse_args()
    if args.command=="self-test": self_test();return 0
    if args.command=="demo-input":
        args.directory.mkdir(parents=True,exist_ok=True)
        for name, t in zip(("rigid","baked"),demo()):
            (args.directory/(name+".json")).write_text(json.dumps(t,indent=2)+"\n")
        return 0
    try:
        r=json.loads(args.rigid.read_text());b=json.loads(args.baked.read_text())
        report=audit(r,b,**{k:getattr(args,k) for k in ("root_limit_mm","step_limit_mm","main_limit_mm","angle_limit_deg","min_motion_mm")})
    except (ValueError,KeyError,TypeError,OSError) as e:
        p.error(str(e))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(report["status"])
    return 1 if report["status"]=="FAIL" else 0

if __name__=="__main__":
    sys.exit(main())
