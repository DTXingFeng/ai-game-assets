#!/usr/bin/env python3
"""Original CPU particle primitives with fixed-step timelines and separate color/additive light atlases."""
import argparse, hashlib, json, math, tempfile
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

TICK_HZ=120
def color(s):
    s=s.lstrip("#")
    if len(s)!=6: raise ValueError("Expected #RRGGBB palette color")
    return tuple(int(s[i:i+2],16) for i in (0,2,4))

def settings(effect, size, fps, seconds, seed):
    if effect not in ("spark-burst","pulse-ring"): raise ValueError("Unknown primitive")
    if size<32 or size>512: raise ValueError("Size must be 32..512")
    if fps<1 or fps>120 or TICK_HZ%fps: raise ValueError("FPS must divide 120")
    if not math.isfinite(seconds) or not .25<=seconds<=4: raise ValueError("Seconds must be .25..4")
    ticks=round(seconds*TICK_HZ)
    if abs(seconds*TICK_HZ-ticks)>1e-7 or ticks%(TICK_HZ//fps):
        raise ValueError("Duration must align with fixed-step and output-frame grids")
    return ticks

def particles(seed, scale, ticks):
    rng=np.random.default_rng(seed)
    n=42
    angles=rng.uniform(0,2*np.pi,n)
    speed=rng.uniform(20,57,n)*scale
    velocities=np.column_stack((np.cos(angles)*speed,np.sin(angles)*speed))
    life=rng.uniform(.25,.88,n)*ticks
    size=rng.integers(1,4,n)*scale
    return velocities,life,size

def draw_frame(effect, size, tick, total, particle_data, tint, scale):
    canvas=Image.new("RGBA",(size,size)); light=np.zeros((size,size,3),np.float32)
    center=np.array([size/2,size/2],np.float64); clipped=0
    progress=tick/total
    def splat(pos,r,opacity,glow):
        nonlocal clipped
        if opacity<=0 and glow<=0: return
        x,y=pos
        rr=max(1,int(math.ceil(r*2.6)))
        if x-rr<0 or y-rr<0 or x+rr>=size or y+rr>=size: clipped += 1
        # Position rounded only at raster stage, the physics is fixed-step floating point.
        xi,yi=int(round(x)),int(round(y))
        rad=max(1,int(round(r)))
        dot=Image.new("RGBA",(2*rad+1,2*rad+1))
        d=ImageDraw.Draw(dot)
        a=round(255*min(1.0,max(0,opacity)))
        d.polygon([(rad,0),(2*rad,rad),(rad,2*rad),(0,rad)],fill=tuple(tint)+(a,))
        canvas.alpha_composite(dot,(xi-rad,yi-rad))
        x0=max(0,xi-rr); x1=min(size,xi+rr+1); y0=max(0,yi-rr); y1=min(size,yi+rr+1)
        if x1<=x0 or y1<=y0: return
        yy,xx=np.mgrid[y0:y1,x0:x1]
        gauss=np.exp(-((xx-xi)**2+(yy-yi)**2)/(2*max(1,r*.9)**2))
        light[y0:y1,x0:x1]+=gauss[:,:,None]*(np.array(tint,dtype=np.float32)/255)*glow
    if tick>=total: return np.array(canvas),np.zeros((size,size,3),np.uint8),0,0
    if effect=="spark-burst":
        velocities,lives,rs=particle_data
        ago=tick/TICK_HZ
        # Solve semi-implicit Euler exactly for constant acceleration at a fixed tick.
        # The discrete result is independent of how many export frames are requested.
        gravity=np.array([0,38.0*scale])
        positions=center+velocities*ago+gravity*(tick*(tick+1)/(2*TICK_HZ*TICK_HZ))
        for i,(p,l,r) in enumerate(zip(positions,lives,rs)):
            if tick>=l: continue
            a=(1-tick/l)**.72
            splat(p,max(.8,r*a),a,.32*a)
    else:
        # Expanding pulse made from uniformly sampled arcs; stable phase and color.
        radius=(4+33*(1-(1-progress)**2))*scale
        fade=(1-progress)**1.4
        count=48
        for i in range(count):
            a=2*np.pi*i/count
            wobble=1+.035*math.sin(5*a+progress*np.pi*2)
            pos=center+np.array([math.cos(a),math.sin(a)])*radius*wobble
            splat(pos,max(.8,2.1*scale*(1-progress)),fade,.12*fade)
    saturated=int(np.count_nonzero(np.max(light,axis=2)>1))
    out=np.rint(np.clip(light,0,1)*255).astype(np.uint8)
    rgba=np.array(canvas)
    # Frame-local invisible RGB bleed; the uniform authored tint is the exact
    # nearest visible RGB, so this preserves alpha and all visible pixels.
    ring=ndimage.binary_dilation(rgba[...,3]>12,iterations=2)&(rgba[...,3]==0)
    rgba[ring,:3]=tint
    return rgba,out,clipped,saturated

def frame_sequence(effect,size,fps,seconds,seed,tint):
    total=settings(effect,size,fps,seconds,seed)
    # Physical scale fits most content on the chosen canvas; long-duration burst
    # may exceed it and is explicitly rejected rather than silently crop.
    scale=(size/128)*min(1,1/seconds)
    pdata=particles(seed,scale,total)
    for tick in range(0,total+1,TICK_HZ//fps):
        yield tick,draw_frame(effect,size,tick,total,pdata,tint,scale)

def export(effect, output, size=128,fps=24,seconds=1,seed=17,tint=(255,184,85)):
    # Preflight before creating destination, and refuse overwrite.
    total=settings(effect,size,fps,seconds,seed)
    count=total//(TICK_HZ//fps)+1
    cols=min(8,count); rows=math.ceil(count/cols)
    if max(rows*size,cols*size)>8192: raise ValueError("Atlas exceeds 8192px; use shorter/smaller capture")
    if output.exists(): raise ValueError("Output directory already exists")
    rgba=np.zeros((rows*size,cols*size,4),np.uint8)
    rgb=np.zeros((rows*size,cols*size,3),np.uint8)
    frames=[]; clipped=0; saturation=0
    for i,(tick,(c,l,clip,sat)) in enumerate(frame_sequence(effect,size,fps,seconds,seed,tint)):
        x=(i%cols)*size; y=(i//cols)*size
        rgba[y:y+size,x:x+size]=c; rgb[y:y+size,x:x+size]=l
        clipped+=clip; saturation+=sat
        frames.append({"index":i,"tick":tick,"seconds":tick/TICK_HZ,"rect":[x,y,size,size],"clipped_primitive_count":clip})
    if clipped: raise ValueError(f"{clipped} primitive supports touch/exceed canvas; reject clipped export")
    # Terminal frame must be empty so one-shot assets can finish without residual glow.
    lx,ly,_,_=frames[-1]["rect"]
    assert not np.any(rgba[ly:ly+size,lx:lx+size,3]) and not np.any(rgb[ly:ly+size,lx:lx+size])
    output.mkdir(parents=True)
    col=output/"color.png"; lit=output/"light.png"
    Image.fromarray(rgba).save(col); Image.fromarray(rgb).save(lit)
    # Explicit contract: light is encoded linear intensity with zero black; not alpha or a physically calibrated HDR buffer.
    report={"status":"PASS","effect":effect,"fixed_tick_hz":TICK_HZ,"fps":fps,"seed":seed,
            "size":[size,size],"atlas_size":[cols*size,rows*size],"pivot_px":[size/2,size/2],
            "loop":False,"duration_seconds":seconds,"frame_count_including_terminal":count,
            "color":{"path":col.name,"mode":"straight RGBA; frame-local 2px invisible RGB bleed","sha256":hashlib.sha256(col.read_bytes()).hexdigest()},
            "light":{"path":lit.name,"mode":"RGB additive linear intensity 0..1 encoded 8-bit, black = no contribution",
                     "sha256":hashlib.sha256(lit.read_bytes()).hexdigest(),"saturated_pixels":saturation},
            "clipped_primitive_count":clipped,"frames":frames}
    (output/"vfx_manifest.json").write_text(json.dumps(report,indent=2)+"\n")
    return report

def self_test():
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)
        a=export("spark-burst",p/"a")
        b=export("spark-burst",p/"b")
        c=export("spark-burst",p/"c",seed=99)
        assert a["color"]["sha256"]==b["color"]["sha256"] and a["light"]["sha256"]==b["light"]["sha256"]
        assert a["color"]["sha256"]!=c["color"]["sha256"]
        # Same tick renders exactly the same pixels when output fps differs.
        f24=dict(frame_sequence("spark-burst",128,24,1,17,(255,184,85)))
        f30=dict(frame_sequence("spark-burst",128,30,1,17,(255,184,85)))
        for tick in set(f24)&set(f30):
            for i in range(2): assert np.array_equal(f24[tick][i],f30[tick][i])
        col=np.array(Image.open(p/"a/color.png")); lit=np.array(Image.open(p/"a/light.png"))
        assert np.any(lit) and np.any(col[:,:,3]) and np.any((col[:,:,3]==0)&np.any(lit>0,axis=2))
        ring=export("pulse-ring",p/"r",fps=30)
        assert ring["frame_count_including_terminal"]==31 and ring["clipped_primitive_count"]==0
        for args in [(128,29,1),(20,24,1)]:
            try: export("spark-burst",p/"invalid",size=args[0],fps=args[1],seconds=args[2])
            except ValueError: pass
            else: raise AssertionError("Invalid config accepted")
        assert not (p/"invalid").exists()
        bad=(np.array([[1000.,0.]]),np.array([120.]),np.array([3.]))
        assert draw_frame("spark-burst",128,25,120,bad,(255,100,20),1)[2]>0
    print("SELF-TEST PASSED: independent color/light, deterministic seed, fps-invariant shared ticks, terminal frame and invalid grid rejection")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    e=sub.add_parser("generate"); e.add_argument("effect",choices=["spark-burst","pulse-ring"]);e.add_argument("output",type=Path)
    e.add_argument("--size",type=int,default=128);e.add_argument("--fps",type=int,default=24)
    e.add_argument("--seconds",type=float,default=1);e.add_argument("--seed",type=int,default=17)
    e.add_argument("--color",default="#ffb855")
    sub.add_parser("self-test"); args=p.parse_args()
    if args.command=="self-test":self_test(); return 0
    try: r=export(args.effect,args.output,args.size,args.fps,args.seconds,args.seed,color(args.color))
    except (ValueError,OSError,OverflowError) as ex: print(json.dumps({"status":"FAIL","reason":str(ex)}));return 1
    print(json.dumps(r,indent=2));return 0
if __name__=="__main__":raise SystemExit(main())
