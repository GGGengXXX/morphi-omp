"""Build the scene and bake a 15 Hz visual replay. Object poses are estimated."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from geometry import ROOT, load, project

from drop_geometry import BIN_PROFILE, HANDLE_RADIUS, RATE, SIDES, bottle_matrix, bottle_profiles

parser = argparse.ArgumentParser()
parser.add_argument("--prepare-drop",action="store_true",help="Write release inputs for simulate_drop.py")
args = parser.parse_args()
data, links, cameras, K = load()
frames = data["frames"]
index = {int(f):i for i,f in enumerate(frames)}
count = len(frames)
world = np.repeat(np.eye(4)[None],count,axis=0)
right = links["/World/Robot/Native_right/Links/base"]
left = links["/World/Robot/Native_left/Links/base"]
def xyz(matrix, point):
    return (matrix @ np.r_[point,1])[..., :3]

def estimate(observations, space):
    def errors(point):
        return np.concatenate([project(xyz(space[index[f]],point), cameras[index[f]], K)-uv for f,uv in observations.items()])
    return least_squares(errors,[0,0,0],loss="soft_l1",f_scale=3).x

# Red-cap centres picked in the 540 px rectified images. The four-digit keys are source frames.
before = {1020:(343,315),1060:(328,333),1090:(325,348),1130:(394,306),1160:(444,283),1194:(466,275)}
held = {1224:(472,264),1250:(420,326),1290:(372,359),1320:(287,334),1346:(223,360)}
other = {1020:(416,360),1060:(406,372),1090:(405,387),1224:(505,338),1290:(403,383),1380:(404,384)}
rim = {1020:(254,375),1090:(253,374),1160:(313,301),1194:(335,300),1224:(301,305),1290:(247,386),1404:(248,384)}
cap0, cap_in_hand = estimate(before,world), estimate(held,right)
cap2 = estimate(other,world)
rim_centres = xyz(left,estimate(rim,left))
# A band near the bottom of the bottle is also visible before pickup.
band0 = estimate({1020:(333,330),1060:(319,351),1090:(317,368),1130:(377,327),1160:(420,308)},world)
axis = cap0-band0
axis /= np.linalg.norm(axis)
length = np.clip(1.37*np.linalg.norm(cap0-band0),.16,.24)
grasp, release = 1196,1352
grasp_axis = right[index[grasp],:3,:3].T @ axis
band_hand = estimate({1250:(408,359),1290:(373,396),1320:(314,360),1346:(262,374),1350:(259,379)},right)
local_axis = cap_in_hand-band_hand
local_axis /= np.linalg.norm(local_axis)
cap_positions, directions = [],[]
for i,f in enumerate(frames):
    cap = cap0.copy()
    direction = axis.copy()
    if grasp <= f <= release:
        blend = min(1,(f-grasp)/12)
        original_local = xyz(np.linalg.inv(right[index[grasp]]),cap0)
        cap = xyz(right[i],(1-blend)*original_local + blend*cap_in_hand)
        direction = right[i,:3,:3] @ ((1-blend)*grasp_axis + blend*local_axis)
    cap_positions.append(cap)
    directions.append(direction/np.linalg.norm(direction))

release_index = index[release]
release_times = np.arange(count-release_index)/15
lp=(links["/World/Robot/Native_left/Links/pos_pad"][:,:3,3]+links["/World/Robot/Native_left/Links/neg_pad"][:,:3,3])/2
release_inputs = dict(
    previous=bottle_matrix(cap_positions[release_index-1],directions[release_index-1]),
    initial=bottle_matrix(cap_positions[release_index],directions[release_index]),
    length=np.array(length), centres=rim_centres[release_index:], hand=lp[release_index:],
    times=release_times,
)
fingerprint=hashlib.sha256(b"".join(np.asarray(v,dtype="<f8").tobytes() for v in release_inputs.values())).hexdigest()
if args.prepare_drop:
    np.savez_compressed(ROOT/"drop_inputs.npz",**release_inputs,fingerprint=fingerprint)
    raise SystemExit(0)
with np.load(ROOT/"physx_drop.npz") as result:
    if str(result["fingerprint"])!=fingerprint or int(result["rate"])!=RATE:
        raise ValueError("Re-run simulate_drop.py for the current release inputs")
    drop_poses=result["poses"]
expected=(count-1-release_index)*(RATE//15)+1
if drop_poses.shape!=(expected,4,4) or not np.allclose(drop_poses[0],release_inputs["initial"],atol=1e-6):
    raise ValueError("Unexpected PhysX trajectory or discontinuity at release")

out = ROOT/"replay.usda"
stage = Usd.Stage.CreateNew(str(out))
asset = ROOT.parent/"assets/morphic-v1.2-native-gripper/preview.usda"
stage.GetRootLayer().subLayerPaths = [os.path.relpath(asset,ROOT)]
stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
stage.SetTimeCodesPerSecond(15)
stage.SetFramesPerSecond(15)
stage.SetStartTimeCode(0)
stage.SetEndTimeCode(count-1)
UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage,1)
cache = UsdGeom.XformCache()
def write_pose(prim, matrices, scale=(1,1,1), times=None):
    xf = UsdGeom.Xformable(prim)
    op = xf.MakeMatrixXform()
    xf.SetResetXformStack(True)
    for i,m in enumerate(matrices):
        value = Gf.Matrix4d((m @ np.diag([*scale,1])).T.tolist())
        if i == 0: op.Set(value)
        op.Set(value,i if times is None else float(times[i]))

# Preserve composed mesh scale while replacing rigid-body origins with measured motion.
for path, matrices in links.items():
    prim = stage.GetPrimAtPath(path)
    scale = tuple(Gf.Transform(cache.GetLocalToWorldTransform(prim)).GetScale())
    write_pose(prim,matrices,scale)
for prim in stage.Traverse():
    if prim.HasAPI(UsdPhysics.RigidBodyAPI):
        UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
    if prim.IsA(UsdPhysics.Joint):
        UsdPhysics.Joint(prim).CreateJointEnabledAttr(False)
stage.GetPrimAtPath("/World/Floor").SetActive(False)
def colour(geom, rgb):
    geom.CreateDisplayColorAttr([Gf.Vec3f(*rgb)])
    return geom

def block(name, centre, size, rgb, yaw=0):
    box = colour(UsdGeom.Cube.Define(stage,"/World/Room/"+name),rgb)
    box.CreateSizeAttr(1)
    box.AddTranslateOp().Set(Gf.Vec3d(*centre))
    box.AddRotateZOp().Set(float(yaw))
    box.AddScaleOp().Set(Gf.Vec3f(*size))
    return box

# Fit visible room boundaries approximately using the frame-1090 head image.
def along(a,b,width,height,z,rgb,name):
    a,b=np.array(a),np.array(b)
    axis=b-a
    return block(name,[*((a+b)/2),z+height/2],[np.linalg.norm(axis),width,height],rgb,np.rad2deg(np.arctan2(axis[1],axis[0])))

floor_z=-.577
bench_a,bench_b=(-.72,1.69),(1.97,.46)
along(bench_a,bench_b,.60,.36,floor_z,(.48,.47,.43),"BenchBase")
along(bench_a,bench_b,.61,.075,floor_z+.36,(.19,.16,.108),"BenchSeat")
along((-.59,1.99),(2.09,.80),.10,.37,floor_z+.46,(.21,.18,.13),"BenchBack")
along((1.99,.34),(1.66,-.46),.095,2.25,floor_z,(.54,.54,.52),"DoorwayLeft")
along((1.22,-1.47),(.78,-2.63),.095,2.25,floor_z,(.54,.54,.52),"DoorwayRight")
along((2.21,.94),(-1.36,2.41),.09,2.25,floor_z,(.54,.54,.52),"BenchWall")

# Orthorectify a clean patch of the observed floor and tile it in world coordinates.
real = cv2.imread(str(ROOT/"real_head/1090.jpg"))
from room_capture import floor_atlas
floor_atlas(ROOT,real,cameras[index[1090]],K,floor_z)
floor=UsdGeom.Mesh.Define(stage,"/World/Room/Floor")
floor.CreatePointsAttr([(-2,-3,floor_z),(4,-3,floor_z),(4,2.5,floor_z),(-2,2.5,floor_z)])
floor.CreateFaceVertexCountsAttr([4]);floor.CreateFaceVertexIndicesAttr([0,1,2,3]);floor.CreateSubdivisionSchemeAttr("none")
UsdGeom.PrimvarsAPI(floor).CreatePrimvar("st",Sdf.ValueTypeNames.TexCoord2fArray,"vertex").Set([(0,0),(1,0),(1,1),(0,1)])
mat=UsdShade.Material.Define(stage,"/World/Room/FloorMat")
def shader(name,kind):
    sh=UsdShade.Shader.Define(stage,str(mat.GetPath())+"/"+name);sh.CreateIdAttr(kind);return sh
st=shader("ST","UsdPrimvarReader_float2");st.CreateInput("varname",Sdf.ValueTypeNames.Token).Set("st")
tx=shader("Texture","UsdUVTexture");tx.CreateInput("file",Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("./floor.jpg"))
tx.CreateInput("st",Sdf.ValueTypeNames.Float2).ConnectToSource(st.ConnectableAPI(),"result")
for wrap in ["wrapS","wrapT"]: tx.CreateInput(wrap,Sdf.ValueTypeNames.Token).Set("repeat")
sh=shader("Surface","UsdPreviewSurface");sh.CreateInput("diffuseColor",Sdf.ValueTypeNames.Color3f).ConnectToSource(tx.ConnectableAPI(),"rgb")
sh.CreateInput("roughness",Sdf.ValueTypeNames.Float).Set(.85)
mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(),"surface");UsdShade.MaterialBindingAPI.Apply(floor.GetPrim()).Bind(mat)

def shell(path, profile, rgb):
    # Radial profile with explicit inside faces where the vessel is open.
    obj=colour(UsdGeom.Mesh.Define(stage,path),rgb)
    n=SIDES; points=[]; faces=[]
    for radius,z in profile:
        points.extend([(radius*np.cos(a),radius*np.sin(a),z) for a in np.arange(n)*2*np.pi/n])
    for j in range(len(profile)-1):
        for k in range(n):
            h=(k+1)%n;faces.extend([j*n+k,j*n+h,(j+1)*n+h,(j+1)*n+k])
    obj.CreatePointsAttr(points);obj.CreateFaceVertexIndicesAttr(faces);obj.CreateFaceVertexCountsAttr([4]*(len(faces)//4))
    obj.CreateSubdivisionSchemeAttr("none");obj.CreateDoubleSidedAttr(True)

def bottle(name, positions, axes):
    path="/World/"+name
    prim=UsdGeom.Xform.Define(stage,path)
    colours={"Plastic":(.51,.62,.61),"Label":(.85,.86,.80),"LabelStripe":(.13,.37,.39),"Cap":(.65,.018,.035)}
    for part,profile in bottle_profiles(length).items():
        shell(path+"/"+part,profile,colours[part])
    pose=np.array([bottle_matrix(point,z) for point,z in zip(positions,axes)])
    if name=="PickedBottle":
        times=np.r_[np.arange(release_index),release_index+np.arange(len(drop_poses))*15/RATE]
        write_pose(prim.GetPrim(),np.concatenate([pose[:release_index],drop_poses]),times=times)
    else:
        write_pose(prim.GetPrim(),pose)
bottle("PickedBottle",cap_positions,directions)
bottle("SecondBottle",np.tile(cap2,(count,1)),np.tile(axis,(count,1)))

bucket=UsdGeom.Xform.Define(stage,"/World/Bin")
shell("/World/Bin/Bowl",BIN_PROFILE,(.025,.024,.021))
bt=world.copy();bt[:,:3,3]=rim_centres;write_pose(bucket.GetPrim(),bt)
# The handle runs between the left fingertips and the rim.
handle = UsdGeom.BasisCurves.Define(stage,"/World/BinHandle")
handle.CreateTypeAttr("linear");handle.CreateCurveVertexCountsAttr([3]);handle.CreateWidthsAttr([2*HANDLE_RADIUS]);handle.SetWidthsInterpolation("constant")
colour(handle,(.05,.045,.04))
for i,ctr in enumerate(rim_centres):
    pts=[Gf.Vec3f(*p) for p in [ctr+[.097,0,-.008],lp[i],ctr+[-.097,0,-.008]]]
    handle.CreatePointsAttr().Set(pts,i)
    if i==0: handle.GetPointsAttr().Set(pts)

cam=UsdGeom.Camera.Define(stage,"/World/HeadReplay")
cam.CreateHorizontalApertureAttr(36);cam.CreateVerticalApertureAttr(36)
cam.CreateFocalLengthAttr(float(36*K[0,0]/540));cam.CreateClippingRangeAttr(Gf.Vec2f(.025,80))
write_pose(cam.GetPrim(),cameras@np.diag([1,-1,-1,1]))
ext=UsdGeom.Camera.Define(stage,"/World/ExternalReplay")
ext.CreateFocalLengthAttr(24);ext.CreateHorizontalApertureAttr(36);ext.CreateVerticalApertureAttr(36)
ext.CreateClippingRangeAttr(Gf.Vec2f(.02,80))
ext.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(1.46,-1.17,.76),Gf.Vec3d(.43,0,.025),Gf.Vec3d(0,0,1)).GetInverse())
from room_capture import add_static_surfaces
add_static_surfaces(stage,ROOT,cameras[index[1090]],K)
key=UsdLux.DistantLight(stage.GetPrimAtPath("/World/Key"))
key.GetIntensityAttr().Set(580.)
key.GetAngleAttr().Set(18.)
UsdLux.DomeLight(stage.GetPrimAtPath("/World/Dome")).GetIntensityAttr().Set(490.)
stage.GetRootLayer().Save()
holdout={1120:(369,313),1180:(458,280),1270:(391,357),1310:(311,337),1334:(245,340)}
errs={f:float(np.linalg.norm(project(cap_positions[index[f]],cameras[index[f]],K)-uv)) for f,uv in holdout.items()}
report={"first_frame":int(frames[0]),"last_sampled_frame":int(frames[-1]),"render_fps":15,"frame_count":count,
        "grasp_frame":grasp,"release_frame":release,"object_length_m_estimate":float(length),
        "cap_holdout_error_px_540":errs,"cap_holdout_median_px":float(np.median(list(errs.values()))),
        "cap_world_before_m":cap0.tolist(),"estimated_bin_radius_m":.105,"estimated_bin_depth_m":.22,
        "method":"Measured joints and planar odometry. Head-camera extrinsics and undistorted intrinsics from this episode. Bottle cap and bin landmarks fitted to the head video. Grip attachment is fitted visually. The released bottle is simulated with PhysX against the moving bin and handle at 480 Hz."}
(ROOT/"validation.json").write_text(json.dumps(report,indent=2))
print(report)
