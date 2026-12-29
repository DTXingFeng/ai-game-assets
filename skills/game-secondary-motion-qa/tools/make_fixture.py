"""Original geometric Blender rig fixture; keyed motion, NOT a physics simulation."""
import argparse
import json
import math
import sys
from pathlib import Path

import bpy

def create(out, kind):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene=bpy.context.scene
    scene.render.fps=30
    scene.render.fps_base=1
    scene.frame_start=1;scene.frame_end=9
    rig_data=bpy.data.armatures.new("FixtureSkeleton")
    rig=bpy.data.objects.new("FixtureRig",rig_data)
    scene.collection.objects.link(rig)
    bpy.context.view_layer.objects.active=rig;rig.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    head=rig_data.edit_bones.new("Head");head.head=(0,0,0);head.tail=(0,0,.2)
    hair=rig_data.edit_bones.new("Hair");hair.head=(.13,0,.15);hair.tail=(.13,0,-.05);hair.parent=head
    bpy.ops.object.mode_set(mode="OBJECT")
    def cube(name,center,size,bone):
        bpy.ops.mesh.primitive_cube_add(size=1,location=center)
        ob=bpy.context.object;ob.name=name
        ob.scale=size
        bpy.ops.object.transform_apply(location=True,rotation=False,scale=True)
        group=ob.vertex_groups.new(name=bone);group.add(list(range(len(ob.data.vertices))),1,"REPLACE")
        mod=ob.modifiers.new("Skin","ARMATURE");mod.object=rig
        return ob
    cube("Face",(0,0,.08),(.15,.12,.24),"Head")
    cube("HairMesh",(.13,0,.05),(.04,.04,.20),"Hair")
    ph=rig.pose.bones["Head"];ps=rig.pose.bones["Hair"]
    ph.rotation_mode=ps.rotation_mode="XYZ"
    for i in range(1,10):
        scene.frame_set(i)
        ph.rotation_euler=(0,min(i-1,3)*.3,0);ph.keyframe_insert("rotation_euler",frame=i)
        # Slowly displace then return; deliberately malformed variant snaps inward.
        amount=[0,0,.012,.025,.037,.025,.012,0,0][i-1] if kind!="rigid" else 0
        if kind=="bad" and i==5: amount=0.8
        ps.rotation_euler=(0,0,amount);ps.keyframe_insert("rotation_euler",frame=i)
    scene.frame_set(1)
    bpy.ops.wm.save_as_mainfile(filepath=str(out/(kind+".blend")))

def main():
    p=argparse.ArgumentParser();p.add_argument("out",type=Path)
    args=p.parse_args(sys.argv[sys.argv.index("--")+1:])
    args.out=args.out.resolve();args.out.mkdir(parents=True,exist_ok=True)
    for kind in ("rigid","smooth","bad"): create(args.out,kind)
    manifest={"armature":"FixtureRig","meters_per_blender_unit":1,"start_frame":1,"end_frame":9,"stop_index":3,
              "samples_per_frame":1,"protected_bones":["Head"],
              "strands":{"short_hair":{"anchor":"Head","root_bone":"Hair","tip_bone":"Hair"}},
              "surface_pairs":[{"id":"hair:face","a":"HairMesh","b":"Face"}]}
    (args.out/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
if __name__=="__main__": main()
