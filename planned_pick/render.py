"""Render synchronous overview and grasp close-up from the new Isaac rollout."""
import argparse
from pathlib import Path
import subprocess, traceback
import numpy as np
from isaacsim import SimulationApp

parser=argparse.ArgumentParser()
parser.add_argument("--experience",required=True)
args=parser.parse_args()
root=Path(__file__).resolve().parent
app=SimulationApp({"headless":True,"multi_gpu":False,"renderer":"RayTracedLighting","sync_loads":True},experience=args.experience)
try:
    import cv2
    import omni.replicator.core as rep
    import omni.usd, omni.timeline
    assert omni.usd.get_context().open_stage(str(root/"planned-pick.usda"))
    for _ in range(12): app.update()
    tl=omni.timeline.get_timeline_interface()
    tl.pause(); tl.set_auto_update(False)
    readers=[]; products=[]
    for camera in ["TaskOverview","ManipulationView"]:
        prod=rep.create.render_product("/World/"+camera,(640,640))
        reader=rep.AnnotatorRegistry.get_annotator("rgb")
        reader.attach(prod); readers.append(reader); products.append(prod)
    plan=np.load(root/"plan.npz")
    output=root/"planned-pick.mp4"
    writer=subprocess.Popen(["ffmpeg","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","1280x688","-r","20","-i","-","-c:v","libx264","-crf","18","-threads","3","-preset","fast","-pix_fmt","yuv420p","-movflags","+faststart",str(output)],stdin=subprocess.PIPE)
    for i,t in enumerate(plan["times"]):
        tl.set_current_time(float(t)); tl.commit(); app.update()
        rep.orchestrator.step(rt_subframes=4 if i else 12,delta_time=0.0,pause_timeline=True)
        panel=np.full((688,1280,3),(29,32,35),np.uint8)
        for j,reader in enumerate(readers):
            img=reader.get_data()[:,:,:3]
            if img.shape!=(640,640,3) or img.std()<4: raise RuntimeError(f"Invalid image at {i}")
            panel[:640,640*j:640*(j+1)]=img
        cv2.putText(panel,"MQ03   /   Planned pick and drop",(16,671),cv2.FONT_HERSHEY_SIMPLEX,.7,(239,242,245),1,cv2.LINE_AA)
        cv2.putText(panel,f"{plan['phases'][i]}    /    {t:05.2f} s",(657,671),cv2.FONT_HERSHEY_SIMPLEX,.7,(239,242,245),1,cv2.LINE_AA)
        if i in [0,67,100,170,205,248]:
            cv2.imwrite(str(root/f"view-{i:03d}.jpg"),cv2.cvtColor(panel,cv2.COLOR_RGB2BGR))
        writer.stdin.write(panel.tobytes())
    writer.stdin.close()
    if writer.wait(): raise RuntimeError("Video encoding failed")
    print("RENDERED",output,flush=True)
except Exception:
    traceback.print_exc()
    raise
finally:
    app.close()
