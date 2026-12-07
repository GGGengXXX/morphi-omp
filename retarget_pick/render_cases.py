"""Record the calibrated head RGB and a synchronous external view for each passing run."""
from pathlib import Path
import argparse, subprocess
import numpy as np
from isaacsim import SimulationApp
import json

parser=argparse.ArgumentParser()
parser.add_argument('--experience',required=True)
parser.add_argument('--cases',nargs='+',required=True)
args=parser.parse_args()
root=Path(__file__).resolve().parent
app=SimulationApp({'headless':True,'multi_gpu':False,'renderer':'RayTracedLighting','sync_loads':True},experience=args.experience)
try:
    import omni.usd, omni.timeline, omni.replicator.core as rep
    for name in args.cases:
        case=root/name
        if not json.loads((case/'result.json').read_text())['passed']: continue
        assert omni.usd.get_context().open_stage(str(case/'planned-pick.usda'))
        for _ in range(10): app.update()
        tl=omni.timeline.get_timeline_interface(); tl.pause(); tl.set_auto_update(False)
        products=[]; readers=[]; writers=[]
        for camera,filename in [('HeadReplay','head.mp4'),('TaskOverview','overview.mp4')]:
            prod=rep.create.render_product('/World/'+camera,(540,540))
            rd=rep.AnnotatorRegistry.get_annotator('rgb');rd.attach(prod)
            products.append(prod);readers.append(rd)
            cmd=['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','540x540','-r','20','-i','-','-an','-c:v','libx264','-threads','2','-preset','fast','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(case/filename)]
            writers.append(subprocess.Popen(cmd,stdin=subprocess.PIPE))
        for i,t in enumerate(np.load(case/'plan.npz')['times']):
            tl.set_current_time(float(t));tl.commit();app.update()
            rep.orchestrator.step(rt_subframes=3 if i else 12,delta_time=0.0,pause_timeline=True)
            for rd,writer in zip(readers,writers):
                img=np.ascontiguousarray(rd.get_data()[:,:,:3]); assert img.shape==(540,540,3) and img.std()>4
                writer.stdin.write(img.tobytes())
        for wr in writers:
            wr.stdin.close()
            if wr.wait(): raise RuntimeError("ffmpeg failed")
        for rd in readers: rd.detach()
        print('RENDERED',name,flush=True)
except Exception:
    import traceback
    traceback.print_exc()
    raise
finally: app.close()
