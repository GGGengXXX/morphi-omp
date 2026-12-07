"""Render the baked USD timeline through two Isaac Sim RTX cameras."""
import argparse
from pathlib import Path
import subprocess
import sys

import numpy as np
from isaacsim import SimulationApp

parser=argparse.ArgumentParser()
parser.add_argument("--experience",required=True)
parser.add_argument("--preview",action="store_true")
args=parser.parse_args()
root=Path(__file__).resolve().parent
app=SimulationApp({"headless":True,"multi_gpu":False,"active_gpu":0,"renderer":"RayTracedLighting",
                   "width":540,"height":540,"sync_loads":True},experience=args.experience)
try:
    import cv2
    import omni.replicator.core as rep
    import omni.timeline
    import omni.usd

    ctx=omni.usd.get_context()
    assert ctx.open_stage(str(root/"replay.usda"))
    for _ in range(12): app.update()
    timeline=omni.timeline.get_timeline_interface()
    timeline.pause()
    timeline.set_auto_update(False)
    products=[]; readers=[]
    for name in ["HeadReplay","ExternalReplay"]:
        product=rep.create.render_product("/World/"+name,(540,540))
        reader=rep.AnnotatorRegistry.get_annotator("rgb")
        reader.attach(product)
        products.append(product); readers.append(reader)
    frames=np.load(root/"measured.npz")["frames"]
    out=root/"video"
    out.mkdir(exist_ok=True)
    if not args.preview:
        cmd=["ffmpeg","-loglevel","error","-y","-f","rawvideo","-pixel_format","rgb24","-video_size","1620x610",
             "-framerate","15","-i","-","-c:v","libx264","-threads","3","-crf","18","-preset","fast","-pix_fmt","yuv420p",
             "-movflags","+faststart",str(out/"ground-trash-replay.mp4")]
        writer=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    for i in ([12,88,138,164,190] if args.preview else range(len(frames))):
        timeline.set_current_time(i/15)
        timeline.commit()
        app.update()
        rep.orchestrator.step(rt_subframes=4 if i else 12,delta_time=0.0,pause_timeline=True)
        real=cv2.cvtColor(cv2.imread(str(root/"real_head"/f"{frames[i]:04}.jpg")),cv2.COLOR_BGR2RGB)
        views=[real]+[np.ascontiguousarray(r.get_data()[:,:,:3]) for r in readers]
        if any(f.shape!=(540,540,3) or f.std()<4 for f in views):
            raise RuntimeError(f"Invalid image at source frame {frames[i]}")
        panel=np.full((610,1620,3),(29,32,35),np.uint8)
        for j,(label,img) in enumerate(zip(["Real  /  head camera","Isaac Sim  /  matched head camera","Isaac Sim  /  external view"],views)):
            x=540*j
            cv2.putText(panel,label,(x+14,25),cv2.FONT_HERSHEY_SIMPLEX,.63,(238,241,244),1,cv2.LINE_AA)
            panel[36:576,x:x+540]=img
        cv2.putText(panel,f"MQ03   /   ground trash     |     episode 0   /   frame {frames[i]}   /   {frames[i]/30:.2f} s",
                    (14,600),cv2.FONT_HERSHEY_SIMPLEX,.55,(215,220,225),1,cv2.LINE_AA)
        if args.preview or frames[i]==1290:
            cv2.imwrite(str(out/f"frame-{frames[i]}.jpg"),cv2.cvtColor(panel,cv2.COLOR_RGB2BGR))
        if not args.preview: writer.stdin.write(panel.tobytes())
    if not args.preview:
        writer.stdin.close()
        if writer.wait()!=0: raise RuntimeError("ffmpeg encoding failed")
    print("FINISHED",len(frames),flush=True)
except Exception:
    import traceback
    traceback.print_exc()
    raise
finally:
    app.close()
