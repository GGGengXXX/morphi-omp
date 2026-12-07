"""Render the three raw-sensor training crops on a synchronized 30 Hz clock."""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from isaacsim import SimulationApp

parser = argparse.ArgumentParser()
parser.add_argument("--experience", required=True)
parser.add_argument("--cases", nargs="+", required=True)
args = parser.parse_args()
root = Path(__file__).resolve().parent
app = SimulationApp({"headless": True, "multi_gpu": False, "renderer": "RayTracedLighting", "sync_loads": True}, experience=args.experience)
try:
    import cv2
    import omni.replicator.core as rep
    import omni.timeline
    import omni.usd
    from pxr import Gf, UsdGeom

    cv2.setNumThreads(1)
    calibration = json.loads((root / "cal.json").read_text())
    for name in args.cases:
        src = root.parent / "retarget_pick" / name
        target = root / "rgb" / name
        target.mkdir(parents=True, exist_ok=True)
        assert json.loads((src / "result.json").read_text())["passed"]
        assert omni.usd.get_context().open_stage(str(src / "planned-pick.usda"))
        for _ in range(12):
            app.update()
        stage = omni.usd.get_context().get_stage()
        stage.SetEditTarget(stage.GetSessionLayer())
        plan = np.load(src / "plan.npz")
        timeline = omni.timeline.get_timeline_interface()
        timeline.pause()
        timeline.set_auto_update(False)
        streams = []
        for view in ("head", "left", "right"):
            cal = calibration[view]["intr"]["calibration"]
            bounds = (152,1048,512,1408) if view == "head" else (230,1030,560,1360)
            y, x = np.indices((448,448), dtype=float)
            y = bounds[0] + (y+.5)*(bounds[1]-bounds[0])/448-.5
            x = bounds[2] + (x+.5)*(bounds[3]-bounds[2])/448-.5
            K = np.asarray(cal["k"])
            xd, yd = (x-K[0,2])/K[0,0], (y-K[1,2])/K[1,1]
            a,b,c,d,p1,p2 = cal["d"]
            u,v = xd.copy(),yd.copy()
            for _ in range(24):
                r = u*u+v*v
                s = 1+r*(a+r*(b+r*(c+r*d)))
                u,v = (xd-2*p1*u*v-p2*(r+2*u*u))/s,(yd-p1*(r+2*v*v)-2*p2*u*v)/s
            xi = cal["omni_xi"]
            q = (xi+np.sqrt(1+(1-xi*xi)*(u*u+v*v)))/(1+u*u+v*v)
            assert (q-xi).min() > 0
            rays = np.stack((u*q/(q-xi), v*q/(q-xi)))
            size = 768
            focal = (size/2-2)/np.abs(rays).max()
            maps = (rays*focal+(size-1)/2).astype(np.float32)
            link = ("L" if view=="left" else "R")+"gripper_Link"
            parent = "/World/HeadReplay" if view=="head" else "/World/Robot/root_joint/"+link
            cam = UsdGeom.Camera.Define(stage, parent+"/TrainingOptical")
            cam.CreateHorizontalApertureAttr(36)
            cam.CreateVerticalApertureAttr(36)
            cam.CreateFocalLengthAttr(float(focal*36/size))
            cam.CreateClippingRangeAttr(Gf.Vec2f(.008,70))
            local = np.eye(4)
            if view != "head":
                ext = next(t["T_target_source"] for t in calibration[view]["extr"] if t["target_frame"]=="camera4")
                local = np.linalg.inv(ext) @ np.diag([1,-1,-1,1])
            parent_matrix = np.array(UsdGeom.XformCache(0).GetLocalToWorldTransform(stage.GetPrimAtPath(parent))).T
            local = np.diag([*np.reciprocal(np.linalg.norm(parent_matrix[:3,:3], axis=0)), 1]) @ local
            cam.MakeMatrixXform().Set(Gf.Matrix4d(local.T.tolist()))
            prod = rep.create.render_product(str(cam.GetPath()),(size,size))
            rd = rep.AnnotatorRegistry.get_annotator("rgb")
            rd.attach(prod)
            wr = subprocess.Popen(["ffmpeg","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","448x448","-r","30","-i","-","-an","-c:v","libx264","-threads","2","-preset","fast","-crf","16","-pix_fmt","yuv420p","-movflags","+faststart",str(target/(view+".mp4"))],stdin=subprocess.PIPE)
            streams.append((prod,rd,wr,maps))
        for i in range(391):
            timeline.set_current_time(i/30)
            timeline.commit()
            app.update()
            rep.orchestrator.step(rt_subframes=12 if i==0 else 2,delta_time=0.,pause_timeline=True)
            for _,rd,wr,maps in streams:
                rgb=cv2.remap(rd.get_data()[:,:,:3],maps[0],maps[1],cv2.INTER_LINEAR)
                assert rgb.shape == (448,448,3) and np.isfinite(rgb).all()
                if rgb.std() < 2:
                    print("LOW_CONTRAST",name,i,wr.args[-1],round(float(rgb.mean()),2),flush=True)
                wr.stdin.write(rgb.tobytes())
        for prod,rd,wr,_ in streams:
            wr.stdin.close()
            assert wr.wait()==0

        print("RENDERED",name,flush=True)
except BaseException:
    import traceback
    traceback.print_exc()
    raise
finally:
    app.close()
