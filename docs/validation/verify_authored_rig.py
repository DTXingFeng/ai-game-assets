"""Use the official GBot tutorial archive without executing or redistributing it.

Usage: python verify_authored_rig.py cutout_animation_assets.zip output-project
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
modspec = importlib.util.spec_from_file_location("rig_part_cutter", ROOT/"skills/game-2d-rig-part-cutter/scripts/rig_part_cutter.py")
mod = importlib.util.module_from_spec(modspec)
sys.modules[modspec.name] = mod
modspec.loader.exec_module(mod)
CONTRACT = ROOT/"docs/validation/fixtures/gbot-rig"
ZIP_SHA = "81eb878a1fa28367a30278b83cc9167922da50d106015761f3c70c9ccbf2d0b6"


def main(archive, project):
    if hashlib.sha256(archive.read_bytes()).hexdigest() != ZIP_SHA:
        raise ValueError("GBot archive hash differs from pinned fixture.")
    project.mkdir(parents=True,exist_ok=True)
    fixture = project/"fixtures"
    fixture.mkdir(exist_ok=True)
    data = json.loads((CONTRACT/"layers.json").read_text())
    with zipfile.ZipFile(archive) as z:
        for p in data["parts"]:
            name = Path(p["texture"]).name
            # Read only the explicit basenames, not arbitrary archive paths.
            (fixture/name).write_bytes(z.read(f"cutout_animation_assets/gbot/{name}"))
    for name in ("layers.json","layers-wrong-pivot.json","poses.json"):
        (project/name).write_bytes((CONTRACT/name).read_bytes())
    healthy = mod.pack_layers(str(project/"layers.json"),str(project/"character_rig"))
    bad = mod.pack_layers(str(project/"layers-wrong-pivot.json"),str(project/"wrong_rig"),res_prefix="res://wrong_rig")
    for manifest,folder in [(healthy,"character_rig"),(bad,"wrong_rig")]:
        for p in manifest["parts"]:
            src=next(q["texture"] for q in data["parts"] if q["name"]==p["name"])
            assert np.array_equal(np.asarray(Image.open(project/src)),np.asarray(Image.open(project/folder/p["png"])))
    good_report=mod.audit_joints(str(project/"character_rig/rig_manifest.json"),str(project/"poses.json"))
    bad_report=mod.audit_joints(str(project/"wrong_rig/rig_manifest.json"),str(project/"poses.json"))
    assert good_report["status"]=="PASS" and len(good_report["checks"])==8
    wrong=[c for c in bad_report["checks"] if c["child"]=="arm_r"]
    assert len(wrong)==4 and all(c["status"]=="FAIL" and c["union_coverage"]==1 and c["pair_overlap"]==0 for c in wrong)
    for label,report in [("joint-pass",good_report),("joint-fail",bad_report)]:
        (project/f"{label}.json").write_text(json.dumps(report,indent=2))
    # FK oracle uses explicit authored rotations and source-coordinate math,
    # not values read from the generated Godot file.
    paths={"root":"Skeleton2D"}
    oracle={"root_pivot":healthy["root_pivot"],"parts":[],"poses":[]}
    for p in healthy["parts"]:
        node=mod.to_pascal_case(p["name"])
        paths[p["name"]]=paths[p["parent"]]+"/"+node
        oracle["parts"].append({"name":p["name"],"bone_path":paths[p["name"]],
            "sprite_name":node+"Sprite","size":p["size"],"draw_order":p["draw_order"]})
    for pose in json.loads((project/"poses.json").read_text())["poses"]:
        mats=mod.pose_transforms(healthy,pose["angles"])
        target={}
        for p in healthy["parts"]:
            x,y=p["bbox"][:2];w=p["size"][0]
            target[p["name"]]={"points":[(mats[p["name"]]@np.array([*pt,1]))[:2].tolist()
                 for pt in (p["pivot"],[x,y],[x+w,y])]}
        oracle["poses"].append({"name":pose["name"],"angles":pose["angles"],"expected":target})
    (project/"oracle.json").write_text(json.dumps(oracle,indent=2))
    (project/"project.godot").write_text('config_version=5\n[application]\nconfig/name="Layered rig validation"\n[rendering]\nrenderer/rendering_method="gl_compatibility"\n')
    (project/"verify_layered_rig_runtime.gd").write_bytes((ROOT/"docs/validation/verify_layered_rig_runtime.gd").read_bytes())
    print("PASS: 14 original RGBA layers, 8/8 corrected probes, 4/4 wrong-pivot false passes caught")


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
