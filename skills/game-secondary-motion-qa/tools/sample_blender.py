"""Read-only Blender pose/mesh sampler. Run with --disable-autoexec and --python-exit-code 1."""
import argparse
import json
import sys
from pathlib import Path

import bpy
from mathutils.bvhtree import BVHTree

def sample(manifest):
    scene=bpy.context.scene
    arm=bpy.data.objects.get(manifest["armature"])
    if arm is None or arm.type!="ARMATURE":
        raise ValueError("armature not found")
    start,end=int(manifest["start_frame"]),int(manifest["end_frame"])
    sub=int(manifest.get("samples_per_frame",1))
    scale=float(manifest["meters_per_blender_unit"])
    if end<=start or sub<1 or sub>120 or not scale>0:
        raise ValueError("invalid frame range, samples_per_frame, or unit scale")
    fps=scene.render.fps/scene.render.fps_base*sub
    stop=int(manifest["stop_index"])
    names=manifest["protected_bones"]
    groups=manifest["strands"]
    pairs=manifest.get("surface_pairs",[])
    pair_names=[p["id"] for p in pairs]
    if len(set(names))!=len(names) or len(set(pair_names))!=len(pair_names):
        raise ValueError("duplicate protected bone or pair ID")
    if any(p["a"]==p["b"] for p in pairs):
        raise ValueError("self-collision is not supported; split mesh groups explicitly")
    if not all(g["anchor"] in names for g in groups.values()):
        raise ValueError("all strand anchors must be protected bones")
    frames=[]
    for index in range((end-start)*sub+1):
        whole,rest=divmod(index,sub)
        scene.frame_set(start+whole,subframe=rest/sub)
        dg=bpy.context.evaluated_depsgraph_get()
        obj=arm.evaluated_get(dg)
        def bone(name):
            if name not in obj.pose.bones:
                raise ValueError(f"missing pose bone {name}")
            return obj.pose.bones[name]
        def world(v):
            return [float(x)*scale for x in obj.matrix_world@v]
        anchors={}
        for name in names:
            m=obj.matrix_world@bone(name).matrix
            m.translation*=scale
            anchors[name]=[[float(x) for x in row] for row in m]
        strands={}
        for name,g in groups.items():
            strands[name]={"anchor":g["anchor"],"root":world(bone(g["root_bone"]).head),
                           "tip":world(bone(g["tip_bone"]).tail)}
        trees={}
        def tree(name):
            if name not in trees:
                source=bpy.data.objects.get(name)
                if source is None or source.type!="MESH":
                    raise ValueError(f"missing mesh {name}")
                ev=source.evaluated_get(dg)
                mesh=ev.to_mesh()
                try:
                    if not mesh.vertices or not mesh.polygons:
                        raise ValueError(f"empty evaluated mesh {name}")
                    verts=[(ev.matrix_world@v.co)*scale for v in mesh.vertices]
                    mesh.calc_loop_triangles()
                    tris=[tuple(x.vertices) for x in mesh.loop_triangles]
                    trees[name]=BVHTree.FromPolygons(verts,tris,all_triangles=True,epsilon=0.0)
                finally:
                    ev.to_mesh_clear()
            return trees[name]
        observations={p["id"]:len(tree(p["a"]).overlap(tree(p["b"]))) for p in pairs}
        frames.append({"time_s":index/fps,"anchors":anchors,"strands":strands,"surface_overlap":observations})
    return {"version":1,"units":"m","fps":fps,"stop_index":stop,"collision_pairs":pair_names,"frames":frames,
            "sampling":{"blender":bpy.app.version_string,"start_frame":start,"end_frame":end,
                        "samples_per_frame":sub,"collision_method":"evaluated world-metre triangulated BVHTree.overlap"}}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args(sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else [])
    trace=sample(json.loads(args.manifest.read_text()))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(trace,indent=2,allow_nan=False)+"\n")
    print(f"sampled {len(trace['frames'])} evaluated frames: {args.output}")

if __name__=="__main__":
    main()
