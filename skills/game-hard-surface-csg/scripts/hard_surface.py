#!/usr/bin/env python3
"""Optional external Sculta adapter. Strict CSG, independent export audit, atomic deliverables."""
import argparse, hashlib, json, os, shutil, struct, subprocess, tempfile
from pathlib import Path
import numpy as np
import trimesh
from PIL import Image

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def audit(path, minimum_parts=1, minimum_materials=1):
    if isinstance(minimum_parts,bool) or minimum_parts<1 or minimum_materials<0:
        raise ValueError("Invalid part/material budget")
    payload=path.read_bytes()
    if len(payload)<20: raise ValueError("Truncated GLB")
    magic,version,length=struct.unpack_from("<4sII",payload)
    if magic!=b"glTF" or version!=2 or length!=len(payload):raise ValueError("Invalid GLB header")
    n,kind=struct.unpack_from("<I4s",payload,12)
    if kind!=b"JSON" or n>len(payload)-20:raise ValueError("Invalid GLB JSON chunk")
    gltf=json.loads(payload[20:20+n])
    if any("uri" in b for b in gltf.get("buffers",[])) or any("uri" in x for x in gltf.get("images",[])):
        raise ValueError("Adapter only accepts self-contained GLB")
    scene=trimesh.load(path,force="scene",process=False)
    if not isinstance(scene,trimesh.Scene):raise ValueError("No GLB scene")
    parts=[]
    for name,mesh in scene.geometry.items():
        if not isinstance(mesh,trimesh.Trimesh) or len(mesh.faces)==0 or not np.all(np.isfinite(mesh.vertices)):
            raise ValueError(f"Invalid mesh: {name}")
        # Split vertices at hard normals/UV seams are normal in GLB. Weld only a diagnostic copy.
        m=mesh.copy();m.merge_vertices(merge_tex=True,merge_norm=True)
        inv=np.bincount(m.edges_unique_inverse,minlength=len(m.edges_unique))
        watertight=bool(m.is_watertight)
        winding=bool(m.is_winding_consistent)
        volume=float(m.volume)
        degenerate=int(np.count_nonzero(m.area_faces<=1e-16))
        row={"mesh":str(name),"triangles":int(len(m.faces)),"source_vertices":int(len(mesh.vertices)),
             "welded_vertices":int(len(m.vertices)),"watertight":watertight,"consistent_winding":winding,
             "non_manifold_edges":int(np.count_nonzero(inv>2)),"boundary_edges":int(np.count_nonzero(inv==1)),
             "degenerate_faces":degenerate,"signed_volume":volume}
        row["status"]="PASS" if watertight and winding and math_ok(volume) and degenerate==0 else "FAIL"
        parts.append(row)
    mat_count=len(gltf.get("materials",[]))
    bounds=np.asarray(scene.bounds)
    if bounds.shape!=(2,3) or not np.isfinite(bounds).all():raise ValueError("Invalid scene bounds")
    # Count distinct materials actually used on primitives, not unused material declarations.
    used={p.get("material") for mesh in gltf.get("meshes",[]) for p in mesh.get("primitives",[]) if isinstance(p.get("material"),int)}
    if any(i<0 or i>=mat_count for i in used):raise ValueError("Invalid material index")
    passed=len(parts)>=minimum_parts and len(used)>=minimum_materials and all(p["status"]=="PASS" for p in parts)
    return {"status":"PASS" if passed else "FAIL","sha256":sha(path),"parts":parts,
            "part_count":len(parts),"material_count":mat_count,"used_materials":len(used),
            "triangles":sum(p["triangles"] for p in parts),"bounds_y_up":bounds.tolist(),
            "scope":"per-geometry position-welded topology; no assembly collision, manufacturing tolerance, texture quality or visual certification"}

def math_ok(x): return np.isfinite(x) and x>0
def strict_observation(raw):
    # Output of the external CLI must independently state no approximate boolean.
    data=json.loads(raw)
    if data.get("ok") is not True or data.get("boolean_approximate") is not False:
        raise ValueError("Strict CSG failed or approximation was reported")
    parts=data.get("parts")
    if not isinstance(parts,dict) or not parts:
        raise ValueError("No part observations")
    for name,p in parts.items():
        checks=("non_manifold_edges","non_manifold_verts","boundary_edges","degenerate_faces","nan_verts")
        if (p.get("watertight") is not True or p.get("consistent_winding") is not True
                or any(type(p.get(k))!=int or p[k]!=0 for k in checks) or not math_ok(p.get("volume",0))):
            raise ValueError(f"Strict observation rejected part {name}")
    return data

def run(source, tool, output, expected_version, node, min_parts, min_materials, timeout):
    source=source.resolve(); tool=tool.resolve(); output=output.resolve()
    if output.exists(): raise ValueError("Output directory already exists; refuse overwrite")
    if not source.is_file() or not tool.is_file():raise ValueError("Source or installed external tool missing")
    if source.stat().st_size>1024*1024:raise ValueError("Source exceeds 1MiB limit")
    if not 0<timeout<=180:raise ValueError("Timeout must be in 1..180 seconds")
    argv=[str(tool)]
    if tool.suffix==".mjs":
        exe=shutil.which(node)
        if not exe:raise ValueError("Node not available for installed WASM CLI")
        argv=[exe,str(tool)]
    # Use a fresh staging directory; output is published only after checks pass.
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".csg-stage-",dir=output.parent) as stage:
        s=Path(stage)
        # Explicit tool, caller-reviewed declarative source. No automatic downloads or shell.
        version=subprocess.run(argv+["--version"],cwd=s,capture_output=True,text=True,timeout=timeout)
        if version.returncode!=0 or version.stdout.strip()!=f"sculta {expected_version}":
            raise ValueError("Unexpected external CLI/version; verify pinned install first")
        src=s/"source.sculta"; shutil.copyfile(source,src)
        result=subprocess.run(argv+["eval","--strict","--scene","--json","--out","asset.glb",
                                   "--render","preview.png","--size","512","source.sculta"],
                              cwd=s,capture_output=True,text=True,timeout=timeout)
        if result.returncode:raise ValueError(f"Strict CSG rejected source (exit {result.returncode}): {result.stdout[:300]}")
        obs=strict_observation(result.stdout)
        report=audit(s/"asset.glb",min_parts,min_materials)
        if report["status"]!="PASS":raise ValueError("Independent GLB topology/material audit failed")
        if len(obs["parts"])!=report["part_count"]:
            raise ValueError("Observation and exported geometry counts differ; review explicit instances/multi-primitive parts")
        with Image.open(s/"preview.png") as im:
            im.verify()
        report.update({"tool":version.stdout.strip(),"source_sha256":sha(src),"strict_observation":obs,
                       "preview_sha256":sha(s/"preview.png")})
        # The external source is user input; do not distribute the external executable or vendored GPL code.
        deliver=s/"delivery";deliver.mkdir()
        for name in ["source.sculta","asset.glb","preview.png"]:shutil.move(str(s/name),deliver/name)
        (deliver/"hard_surface_report.json").write_text(json.dumps(report,indent=2)+"\n")
        if output.exists(): raise ValueError("Output appeared during build; refusing to overwrite")
        os.rename(deliver,output)
    return report

def self_test():
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)
        m=trimesh.creation.box(extents=[1,2,3])
        a=p/"closed.glb";a.write_bytes(m.export(file_type="glb"))
        assert audit(a,minimum_materials=0)["status"]=="PASS"
        m.update_faces(np.arange(len(m.faces))!=0);m.remove_unreferenced_vertices()
        b=p/"open.glb";b.write_bytes(m.export(file_type="glb"))
        assert audit(b,minimum_materials=0)["status"]=="FAIL"
        assert audit(a,minimum_parts=2,minimum_materials=0)["status"]=="FAIL"
        for raw in ['{"ok":false}','{"ok":true,"boolean_approximate":true,"parts":{}}']:
            try: strict_observation(raw)
            except ValueError: pass
            else: raise AssertionError("Invalid observation accepted")
    print("SELF-TEST PASSED: independent GLB topology gate rejects open geometry and missing parts; strict observation gate")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    s=p.add_subparsers(dest="command",required=True)
    v=s.add_parser("audit");v.add_argument("glb",type=Path);v.add_argument("--min-parts",type=int,default=1);v.add_argument("--min-materials",type=int,default=0)
    g=s.add_parser("generate");g.add_argument("source",type=Path);g.add_argument("output",type=Path)
    g.add_argument("--tool",required=True,type=Path);g.add_argument("--version",required=True);g.add_argument("--node",default="node")
    g.add_argument("--min-parts",type=int,default=1);g.add_argument("--min-materials",type=int,default=1);g.add_argument("--timeout",type=int,default=90)
    s.add_parser("self-test");a=p.parse_args()
    if a.command=="self-test":self_test();return 0
    try:
        r=audit(a.glb,a.min_parts,a.min_materials) if a.command=="audit" else run(a.source,a.tool,a.output,a.version,a.node,a.min_parts,a.min_materials,a.timeout)
    except (OSError,ValueError,TypeError,KeyError,AttributeError,subprocess.TimeoutExpired) as ex:r={"status":"FAIL","reason":str(ex)}
    print(json.dumps(r,indent=2));return 0 if r["status"]=="PASS" else 1
if __name__=="__main__":raise SystemExit(main())
