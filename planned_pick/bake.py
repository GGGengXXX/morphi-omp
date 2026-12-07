"""Build a portable Isaac playback layer from the simulated robot and dynamic bottle."""
from pathlib import Path
import os, sys, argparse
import numpy as np
from pxr import Gf, Usd, UsdGeom
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/"ground_trash"
sys.path.insert(0,str(SOURCE))
from geometry import transforms

parser=argparse.ArgumentParser()
parser.add_argument("--case-dir",type=Path,default=ROOT)
case=parser.parse_args().case_dir.resolve()
plan=np.load(case/"plan.npz")
run=np.load(case/"execution.npz")
source=Usd.Stage.Open(str(SOURCE/"replay.usda"))
out=case/"planned-pick.usda"
stage=Usd.Stage.CreateNew(str(out))
stage.GetRootLayer().subLayerPaths=[os.path.relpath(SOURCE/"replay.usda",case)]
stage.SetTimeCodesPerSecond(20); stage.SetFramesPerSecond(20)
stage.SetStartTimeCode(0); stage.SetEndTimeCode(len(plan["times"])-1)
stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage,1)
ref=float(plan["reference"])
world=plan["world_from_robot"]
def pose(path,matrices,times=None):
    prim=stage.GetPrimAtPath(path)
    xf=UsdGeom.Xformable(prim)
    op=xf.MakeMatrixXform(); xf.SetResetXformStack(True)
    for i,m in enumerate(matrices):
        val=Gf.Matrix4d(m.T.tolist())
        if i==0: op.Set(val)
        if times is not None: op.Set(val,float(times[i]))
def source_pose(path):
    return np.array(UsdGeom.Xformable(source.GetPrimAtPath(path)).GetLocalTransformation(ref)).T
grip_paths=list(run["links"])
arm_matrices=plan["link_matrices"]
grip_matrices=world@transforms(run["poses"])
for j,path in enumerate(plan["links"]):
    if path in grip_paths:
        matrices=grip_matrices[:,grip_paths.index(path)].copy()
    else:
        matrices=arm_matrices[:,j].copy()
    scales=np.linalg.norm(source_pose(path)[:3,:3],axis=0)
    matrices[:,:3,:3]*=scales
    pose(str(path),matrices,range(len(matrices)))
pose("/World/PickedBottle",world@transforms(run["bottle"]),np.arange(len(run["bottle"]))*20/int(run["rate"]))
for path in ["/World/SecondBottle","/World/Bin","/World/HeadReplay"]:
    pose(path,[source_pose(path)])
handle=UsdGeom.BasisCurves(stage.GetPrimAtPath("/World/BinHandle"))
handle.GetPointsAttr().Set([Gf.Vec3f(*map(float,v)) for v in plan["handle"]])
if "bin_path" in plan.files:
    timeline=range(len(plan["times"]))
    moving_bin=np.repeat(np.eye(4)[None],len(timeline),axis=0)
    moving_bin[:,:3,3]=plan["bin_path"]
    pose("/World/Bin",moving_bin,timeline)
    pose("/World/HeadReplay",plan["head_camera"],timeline)
    for i,pts in enumerate(plan["handle_path"]):
        handle.GetPointsAttr().Set([Gf.Vec3f(*map(float,v)) for v in pts],float(i))
def camera(name,eye,look,focal):
    cam=UsdGeom.Camera.Define(stage,"/World/"+name)
    cam.CreateHorizontalApertureAttr(36); cam.CreateVerticalApertureAttr(36)
    cam.CreateFocalLengthAttr(focal); cam.CreateClippingRangeAttr(Gf.Vec2f(.02,70))
    val=Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*look),Gf.Vec3d(0,0,1)).GetInverse()
    cam.MakeMatrixXform().Set(val)
camera("TaskOverview",(1.87,-1.17,.83),(.43,-.028,-.015),35)
# Follow the working area, then look into the bucket so the resting bottle stays visible.
detail=UsdGeom.Camera.Define(stage,"/World/ManipulationView")
detail.CreateHorizontalApertureAttr(36); detail.CreateVerticalApertureAttr(36)
detail.CreateFocalLengthAttr(48); detail.CreateClippingRangeAttr(Gf.Vec2f(.02,70))
op=detail.MakeMatrixXform()
bottle_world=world@transforms(run["bottle"][::int(run["rate"])//20])
centres=(bottle_world@np.array([0,0,-.092,1]))[:,:3]
window=np.hanning(19); window/=window.sum()
smooth=np.column_stack([np.convolve(np.pad(col,9,mode="edge"),window,"valid") for col in centres.T])
bin_track=plan["bin_path"] if "bin_path" in plan.files else np.broadcast_to(plan["bin"],centres.shape)
for i,(t,point) in enumerate(zip(plan["times"],smooth)):
    w=np.clip((t-7.9)/2.15,0,1); w=w*w*(3-2*w)
    above_bin=bin_track[i]+[0,0,-.10]
    target=(1-w)*(point+[0,0,.068])+w*above_bin
    offset=(1-w)*np.array([.285,-.48,.45])+w*np.array([.12,-.235,.77])
    pose_cam=Gf.Matrix4d().SetLookAt(Gf.Vec3d(*(target+offset)),Gf.Vec3d(*target),Gf.Vec3d(0,0,1)).GetInverse()
    op.Set(pose_cam,float(i))
    if i==0: op.Set(pose_cam)
stage.GetRootLayer().Save()
print(out)
