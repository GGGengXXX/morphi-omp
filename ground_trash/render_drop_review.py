"""Render a cutaway of the original and corrected USD stages for side-by-side inspection."""
import argparse
from pathlib import Path
import subprocess
import tempfile
import traceback

import numpy as np
from isaacsim import SimulationApp

parser=argparse.ArgumentParser()
parser.add_argument("--experience",required=True)
parser.add_argument("previous",type=Path)
parser.add_argument("corrected",type=Path)
parser.add_argument("output",type=Path)
args=parser.parse_args()
app=SimulationApp({"headless":True,"multi_gpu":False,"active_gpu":0,"renderer":"RayTracedLighting"},experience=args.experience)
try:
    import cv2
    import omni.replicator.core as rep
    import omni.timeline
    import omni.usd
    from pxr import UsdGeom, Gf

    # 1/60 s between samples played at 15 fps, with a short hold on the final pose.
    frames=np.arange(1346,1384.1,.5)
    with tempfile.TemporaryDirectory() as tmp:
        for side,source in enumerate([args.previous,args.corrected]):
            ctx=omni.usd.get_context()
            assert ctx.open_stage(str(source.resolve()))
            for _ in range(6): app.update()
            stage=ctx.get_stage()
            for name in ["Robot","Room","SecondBottle"]:
                UsdGeom.Imageable(stage.GetPrimAtPath("/World/"+name)).MakeInvisible()
            bowl=UsdGeom.Mesh(stage.GetPrimAtPath("/World/Bin/Bowl"))
            pts=np.array(bowl.GetPointsAttr().Get()); quads=np.array(bowl.GetFaceVertexIndicesAttr().Get()).reshape(-1,4)
            back=quads[pts[quads,1].mean(axis=1)>0]
            bowl.CreateFaceVertexCountsAttr([4]*len(back));bowl.CreateFaceVertexIndicesAttr(back.flatten().astype(np.int32))
            camera=UsdGeom.Camera.Define(stage,"/World/Bin/Inspection")
            camera.CreateClippingRangeAttr(Gf.Vec2f(.01,5))
            camera.CreateFocalLengthAttr(49)
            camera.CreateHorizontalApertureAttr(36)
            camera.CreateVerticalApertureAttr(36)
            camera.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(.03,-.84,.18),Gf.Vec3d(0,0,-.005),Gf.Vec3d(0,0,1)).GetInverse())
            timeline=omni.timeline.get_timeline_interface()
            timeline.pause();timeline.set_auto_update(False)
            product=rep.create.render_product(str(camera.GetPath()),(510,510))
            reader=rep.AnnotatorRegistry.get_annotator("rgb")
            reader.attach(product)
            for i,frame in enumerate(frames):
                timeline.set_current_time((frame-1020)/30)
                timeline.commit();app.update()
                rep.orchestrator.step(rt_subframes=8 if i==0 else 3,delta_time=0.,pause_timeline=True)
                image=cv2.cvtColor(reader.get_data()[:,:,:3],cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(Path(tmp)/f"{side}_{i}.png"),image)
            reader.detach(product);product.destroy()
        cmd=["ffmpeg","-loglevel","error","-y","-f","rawvideo","-pix_fmt","bgr24","-s","1020x584","-r","15","-i","-",
             "-c:v","libx264","-threads","2","-crf","17","-pix_fmt","yuv420p","-movflags","+faststart",str(args.output)]
        writer=subprocess.Popen(cmd,stdin=subprocess.PIPE)
        for i,frame in enumerate(frames):
            panel=np.full((584,1020,3),27,np.uint8)
            for side,label in enumerate(["Previous replay","Corrected  /  PhysX"]):
                x=510*side
                panel[37:547,x:x+510]=cv2.imread(str(Path(tmp)/f"{side}_{i}.png"))
                cv2.putText(panel,label,(x+16,25),0,.66,(240,240,240),1,cv2.LINE_AA)
            cv2.putText(panel,f"Bin cutaway   |   0.25x speed   |   source frame {frame:.1f}",(16,572),0,.57,(220,220,220),1,cv2.LINE_AA)
            writer.stdin.write(panel.tobytes())
        for _ in range(15):
            writer.stdin.write(panel.tobytes())
        writer.stdin.close()
        assert writer.wait()==0
        print("COMPARISON SAVED",flush=True)
except Exception:
    traceback.print_exc()
    raise
finally:
    app.close()
