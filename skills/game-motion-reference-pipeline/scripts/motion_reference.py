#!/usr/bin/env python3
"""Fixed orthographic camera, neutral 3D capsule proxy and explicit contact/length/loop checks.
Proxy guides a later video/image model; does not infer motion or generate final character art.
"""
import argparse, hashlib, json, math, tempfile
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

def vector(v,n,name):
    if not isinstance(v,list) or len(v)!=n or any(isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x) for x in v):
        raise ValueError(f"{name} must contain {n} finite numbers")
    return np.array(v,float)
def number(v,name,minval,maxval):
    if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or not minval<=v<=maxval:
        raise ValueError(f"{name} outside {minval}..{maxval}")
    return float(v)
def load_clip(data):
    if not isinstance(data,dict):raise ValueError("Clip must be an object")
    fps=number(data["fps"],"fps",1,120)
    frames=data["frames"]
    if not isinstance(frames,list) or not 2<=len(frames)<=240:
        raise ValueError("Require 2..240 poses")
    cam=data["camera"]
    if not isinstance(data.get("loop",False),bool):raise ValueError("loop must be boolean")
    size=vector(cam["size"],2,"size")
    if any(v!=int(v) or v<64 or v>768 for v in size): raise ValueError("Camera size must be integer 64..768")
    scale=number(cam["pixels_per_unit"],"pixels_per_unit",8,1024)
    angle=math.radians(number(cam.get("azimuth_deg",0),"azimuth",-360,360))
    target=vector(cam["target"],3,"target")
    # Camera is immutable for the whole sequence. World Y up.
    axes=np.array([[math.cos(angle),0,-math.sin(angle)],[0,1,0],[math.sin(angle),0,math.cos(angle)]],float)
    nodes=set(frames[0]["joints"])
    if not nodes or len(nodes)>80:raise ValueError("Require 1..80 joints")
    poses=[];contacts=[]
    for f in frames:
        if "camera" in f:raise ValueError("Per-frame camera overrides prohibited")
        if set(f["joints"])!=nodes:raise ValueError("All poses must have identical joint names")
        poses.append({k:vector(x,3,k) for k,x in f["joints"].items()})
        cs=f.get("contacts",[])
        if not isinstance(cs,list) or len(cs)!=len(set(cs)) or not set(cs)<=set(data.get("contact_markers",{})):
            raise ValueError("Contacts must name declared markers exactly once")
        contacts.append(cs)
    edges=[]
    for e in data["bones"]:
        a,b=e["from"],e["to"]
        if a==b or a not in nodes or b not in nodes:raise ValueError("Bone endpoints must be distinct known joints")
        radius=number(e["radius"],"radius",.005,2.0)
        edges.append((a,b,radius))
    if not edges or len(edges)>100:raise ValueError("Require 1..100 bones")
    balls=[]
    for b in data.get("spheres",[]):
        if b["joint"] not in nodes:raise ValueError("Unknown sphere joint")
        balls.append((b["joint"],number(b["radius"],"radius",.005,2)))
    if len(balls)>100:raise ValueError("Too many spheres")
    markers={}
    for k,v in data.get("contact_markers",{}).items():
        if v["joint"] not in nodes:raise ValueError("Unknown contact joint")
        markers[k]=(v["joint"],vector(v.get("offset",[0,0,0]),3,"marker offset"))
    ground=number(data.get("ground_y",0),"ground_y",-10000,10000)
    ground_tol=number(data.get("ground_tolerance",.015),"ground tolerance",0,10)
    slip_tol=number(data.get("slip_tolerance",.015),"slip tolerance",0,10)
    length_tol=number(data.get("length_relative_tolerance",.025),"length tolerance",0,1)
    loop_tol=number(data.get("loop_tolerance",.0001),"loop tolerance",0,10)
    space=data.get("contact_space","world")
    if space not in ("world","root-motion-compensated"):raise ValueError("contact_space must be explicit supported mode")
    offsets=[]
    for f in frames:
        if space=="root-motion-compensated": offsets.append(vector(f["root_motion"],3,"root_motion"))
        else: offsets.append(np.zeros(3))
    return dict(fps=fps,frames=frames,poses=poses,contacts=contacts,edges=edges,balls=balls,markers=markers,ground=ground,
                ground_tol=ground_tol,slip_tol=slip_tol,length_tol=length_tol,loop_tol=loop_tol,space=space,offsets=offsets,
                camera=cam,size=tuple(map(int,size)),scale=scale,axes=axes,target=target,loop=bool(data.get("loop",False)))

def project(clip,p):
    v=clip["axes"]@(p-clip["target"])
    w,h=clip["size"];s=clip["scale"]
    return np.array([w/2+v[0]*s,h/2-v[1]*s,v[2]*s])

def audit(clip):
    poses=clip["poses"];edges=clip["edges"];markers=clip["markers"]
    length=[];contact=[];clipped=[]
    for a,b,r in edges:
        lens=np.array([np.linalg.norm(p[a]-p[b]) for p in poses])
        ref=float(lens[0])
        if ref<1e-9:drift=None;status="FAIL"
        else:drift=float(np.max(np.abs(lens-ref)/ref));status="PASS" if drift<=clip["length_tol"]+1e-9 else "FAIL"
        length.append({"bone":[a,b],"reference_length":ref,"max_relative_drift":drift,"status":status})
    for i,p in enumerate(poses):
        for marker in clip["contacts"][i]:
            joint,offset=markers[marker]; q=p[joint]+offset+clip["offsets"][i]
            gap=float(q[1]-clip["ground"])
            slip=None
            if i and marker in clip["contacts"][i-1]:
                prior=poses[i-1][joint]+offset+clip["offsets"][i-1]
                slip=float(np.linalg.norm((q-prior)[[0,2]]))
            c="PASS" if abs(gap)<=clip["ground_tol"]+1e-9 and (slip is None or slip<=clip["slip_tol"]+1e-9) else "FAIL"
            contact.append({"frame":i,"marker":marker,"signed_ground_gap":gap,"adjacent_planted_slip":slip,"status":c})
        # Fixed framing check; convex segment projected circle bounds are covered by endpoints.
        limits=[(k,r) for a,b,r in edges for k in (a,b)]+clip["balls"]
        w,h=clip["size"]
        for k,r in limits:
            x,y,_=project(clip,p[k]);rr=r*clip["scale"]
            if x-rr<0 or x+rr>w or y-rr<0 or y+rr>h:clipped.append({"frame":i,"joint":k})
    loop=None
    if clip["loop"]:
        loop=max(float(np.linalg.norm(poses[-1][k]-poses[0][k])) for k in poses[0])
    failed=any(x["status"]=="FAIL" for x in length+contact) or bool(clipped) or (loop is not None and loop>clip["loop_tol"])
    # No explicit contacts means motion alone doesn't prove planted feet; report N/A, not PASS for foot contact.
    return {"status":"FAIL" if failed else "PASS","fps":clip["fps"],"pose_count":len(poses),
            "contact_space":clip["space"],"contact_status":("NOT_EVALUATED" if not contact else "FAIL" if any(c["status"]=="FAIL" for c in contact) else "PASS"),
            "bone_checks":length,"contact_checks":contact,"clipping":clipped,"loop_requested":clip["loop"],"loop_joint_delta":loop,
            "scope":"explicit joint, contact and camera geometry only; no motion inference, video-model fidelity or final animation approval"}

def render(clip,pose):
    w,h=clip["size"];s=clip["scale"]
    bg=Image.new("RGB",(w,h),(31,39,49)); d=ImageDraw.Draw(bg)
    y=project(clip,np.array([0,clip["ground"],0]))[1]
    if 0<=y<h:d.line((0,round(y),w-1,round(y)),fill=(117,141,148),width=1)
    rgb=np.array(bg); zbuf=np.full((h,w),-np.inf)
    # Rasterize analytic sphere surfaces along each capsule centerline into a z-buffer.
    # Spheres sampled <= radius/3: this is a neutral proxy, not a production skin or perfect capsule renderer.
    def ball(center,r):
        cx,cy,cz=project(clip,center); rr=r*s
        x0=max(0,math.floor(cx-rr));x1=min(w,math.ceil(cx+rr)+1)
        y0=max(0,math.floor(cy-rr));y1=min(h,math.ceil(cy+rr)+1)
        if x0>=x1 or y0>=y1:return
        yy,xx=np.mgrid[y0:y1,x0:x1]
        dx=(xx+.5-cx)/rr;dy=(yy+.5-cy)/rr
        m=dx*dx+dy*dy<=1
        nz=np.sqrt(np.maximum(0,1-dx*dx-dy*dy));depth=cz+rr*nz
        z=zbuf[y0:y1,x0:x1]; visible=m & (depth>z)
        shade=np.rint(164+91*np.clip(-.30*dx-.42*dy+.77*nz,0,1)).astype(np.uint8)
        patch=rgb[y0:y1,x0:x1]
        patch[visible]=np.repeat(shade[visible,None],3,axis=1);z[visible]=depth[visible]
    for a,b,r in clip["edges"]:
        start,end=pose[a],pose[b]; dist=np.linalg.norm(end-start)
        steps=max(1,math.ceil(dist/(r/3)))
        if steps>200:raise ValueError("Proxy bone too long for its declared radius; adjust ratio")
        for t in np.linspace(0,1,steps+1):ball(start+(end-start)*t,r)
    for k,r in clip["balls"]:ball(pose[k],r)
    return Image.fromarray(rgb)

def generate(source,out):
    data=json.loads(source.read_text());clip=load_clip(data)
    report=audit(clip)
    if report["status"]!="PASS":return report
    if out.exists():raise ValueError("Output already exists; refuse overwrite")
    # Render all frames before publishing.
    if len(clip["poses"])*clip["size"][0]*clip["size"][1]>30_000_000:raise ValueError("Reference frame budget exceeded")
    images=[render(clip,p) for p in clip["poses"]]
    out.mkdir(parents=True);frames=[]
    for i,im in enumerate(images):
        p=out/f"frame_{i:04d}.png";im.save(p)
        frames.append({"name":p.name,"seconds":i/clip["fps"],"sha256":hashlib.sha256(p.read_bytes()).hexdigest()})
    w,h=clip["size"];cols=min(5,len(images));rows=math.ceil(len(images)/cols)
    thumb=Image.new("RGB",(w*cols,h*rows),(20,20,20))
    for i,im in enumerate(images):thumb.paste(im,((i%cols)*w,(i//cols)*h))
    thumb.save(out/"contact_sheet.png")
    report.update({"camera":clip["camera"],"frames":frames,"source_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),
                   "render_contract":"orthographic fixed camera; simplified neutral 3D sphere-swept capsules, no final artwork"})
    (out/"motion_reference.json").write_text(json.dumps(report,indent=2)+"\n")
    return report

def demo():
    # Original simple fixed-length reaching proxy: both feet stay fixed.
    rows=[]; n=9
    for i in range(n):
        theta=(math.pi/3)*math.sin(2*math.pi*i/(n-1))
        shoulder=np.array([0,1.38,.18])
        elbow=shoulder+np.array([.27*math.sin(theta),-.27*math.cos(theta),0])
        hand=elbow+np.array([.24*math.sin(theta+.4),-.24*math.cos(theta+.4),0])
        j={"pelvis":[0,.88,0],"neck":[0,1.39,0],"head":[0,1.57,0],
           "left_hip":[0,.88,-.15],"left_knee":[0,.48,-.15],"left_foot":[0,.08,-.15],
           "right_hip":[0,.88,.15],"right_knee":[0,.48,.15],"right_foot":[0,.08,.15],
           "shoulder":shoulder.tolist(),"elbow":elbow.tolist(),"hand":hand.tolist(),
           "other_shoulder":[0,1.38,-.18],"other_elbow":[0,1.11,-.18],"other_hand":[0,.87,-.18]}
        if i==n-1:j=rows[0]["joints"]
        rows.append({"joints":j,"contacts":["left","right"]})
    edges=[("pelvis","neck",.15),("neck","head",.07),("pelvis","left_hip",.1),("pelvis","right_hip",.1)]
    for side in ["left","right"]:edges.extend([(f"{side}_hip",f"{side}_knee",.082),(f"{side}_knee",f"{side}_foot",.075)])
    edges += [("neck","shoulder",.075),("shoulder","elbow",.065),("elbow","hand",.052),
              ("neck","other_shoulder",.075),("other_shoulder","other_elbow",.065),("other_elbow","other_hand",.052)]
    return {"fps":12,"loop":True,"camera":{"size":[192,192],"pixels_per_unit":92,"target":[0,.86,0],"azimuth_deg":30},
            "bones":[{"from":a,"to":b,"radius":r} for a,b,r in edges],
            "spheres":[{"joint":"head","radius":.14},{"joint":"left_foot","radius":.08},{"joint":"right_foot","radius":.08}],
            "contact_markers":{"left":{"joint":"left_foot","offset":[0,-.08,0]},"right":{"joint":"right_foot","offset":[0,-.08,0]}},
            "ground_tolerance":.001,"slip_tolerance":.001,"length_relative_tolerance":.001,"contact_space":"world","frames":rows}

def demo_step():
    """Original one-step guide: left sole planted, right sole lifts and lands.
    The two-leg chain uses circle intersections, so knee placement preserves
    both segment lengths rather than shrinking the limbs halfway through.
    """
    data=demo()
    data["loop"]=False
    rows=[]
    length=.46
    n=13
    def knee(hip,foot):
        a=np.array(hip[:2],float); b=np.array(foot[:2],float)
        delta=b-a; dist=np.linalg.norm(delta)
        if not 0<dist<2*length: raise ValueError("Demo IK target out of reach")
        mid=(a+b)/2
        perp=np.array([-delta[1],delta[0]])/dist
        result=mid+perp*math.sqrt(length*length-dist*dist/4)
        return [float(result[0]),float(result[1]),hip[2]]
    for i in range(n):
        t=i/(n-1);smooth=t*t*(3-2*t)
        x=-.05+.12*smooth;y=.91
        right_x=-.24+.53*smooth
        lift=0.0 if i in (0,n-1) else .13*math.sin(math.pi*t)
        hips={"left":[x,y,-.15],"right":[x,y,.15]}
        feet={"left":[-.18,.08,-.15],"right":[right_x,.08+lift,.15]}
        j={"pelvis":[x,y,0],"neck":[x,y+.51,0],"head":[x,y+.69,0]}
        for side in hips:
            j[f"{side}_hip"]=hips[side];j[f"{side}_foot"]=feet[side]
            j[f"{side}_knee"]=knee(hips[side],feet[side])
        for side,z,sgn in [("",.18,1),("other_",- .18,-1)]:
            shoulder=np.array([x,y+.50,z]);ang=sgn*(.32-.64*t)
            elbow=shoulder+np.array([.27*math.sin(ang),-.27*math.cos(ang),0])
            hand=elbow+np.array([.24*math.sin(ang+.25),-.24*math.cos(ang+.25),0])
            j[f"{side}shoulder"]=shoulder.tolist();j[f"{side}elbow"]=elbow.tolist();j[f"{side}hand"]=hand.tolist()
        rows.append({"joints":j,"contacts":["left","right"] if i in (0,n-1) else ["left"]})
    data["frames"]=rows
    data["camera"]["target"]=[0,.9,0]
    data["camera"]["pixels_per_unit"]=84
    return data

def self_test():
    import copy
    data=demo();c=load_clip(data);report=audit(c)
    assert report["status"]=="PASS" and report["contact_status"]=="PASS" and report["loop_joint_delta"]==0
    step=audit(load_clip(demo_step()));assert step["status"]=="PASS" and step["contact_status"]=="PASS" and len(step["contact_checks"])==15
    bad=copy.deepcopy(data);bad["frames"][2]["joints"]["left_foot"][0]=.12
    q=audit(load_clip(bad));assert q["status"]=="FAIL" and q["contact_status"]=="FAIL"
    bad=copy.deepcopy(data);bad["frames"][2]["joints"]["left_foot"][1]=.13
    assert audit(load_clip(bad))["contact_status"]=="FAIL"
    bad=copy.deepcopy(data);bad["frames"][-1]["joints"]["hand"][0]+=.05
    assert audit(load_clip(bad))["status"]=="FAIL"
    bad=copy.deepcopy(data);bad["camera"]["size"]=[64,64]
    assert audit(load_clip(bad))["clipping"]
    with tempfile.TemporaryDirectory() as d:
        p=Path(d);src=p/"input.json";src.write_text(json.dumps(data))
        r=generate(src,p/"output");assert r["status"]=="PASS"
        assert r["frames"][0]["sha256"]==r["frames"][-1]["sha256"] # exact loop image in fixed projection
        assert len(set(v["sha256"] for v in r["frames"]))>2
    print("SELF-TEST PASSED: planted contacts, bone lengths, fixed projection, clipped frame rejection, byte-exact loop")

def main():
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest="command",required=True)
    x=s.add_parser("audit");x.add_argument("source",type=Path)
    g=s.add_parser("generate");g.add_argument("source",type=Path);g.add_argument("output",type=Path)
    d=s.add_parser("demo-input");d.add_argument("output",type=Path);d.add_argument("--kind",choices=["reach","step"],default="reach")
    s.add_parser("self-test");a=p.parse_args()
    if a.command=="self-test":self_test();return 0
    if a.command=="demo-input":
        if a.output.exists():raise SystemExit("Refuse overwrite")
        a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(demo_step() if a.kind=="step" else demo(),indent=2));return 0
    try:r=audit(load_clip(json.loads(a.source.read_text()))) if a.command=="audit" else generate(a.source,a.output)
    except (ValueError,TypeError,KeyError,OSError,AttributeError) as ex:r={"status":"INCOMPLETE","reason":str(ex)}
    print(json.dumps(r,indent=2));return {"PASS":0,"FAIL":1,"INCOMPLETE":2}[r["status"]]
if __name__=="__main__":raise SystemExit(main())
