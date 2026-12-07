"""Retarget an observed ground pick, retaining the waist, shoulder and elbow posture prior."""
import argparse
from pathlib import Path
import sys

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / 'ground_trash'
sys.path.insert(0, str(SOURCE))
from geometry import load

# World XY in metres, same flat bottle heading in each case.
CASES = {'near': (.54,-.31), 'front': (.70,-.26), 'right': (.70,-.38), 'left': (.79,-.18), 'holdout': (.64,-.35)}
parser=argparse.ArgumentParser()
parser.add_argument('--cases',nargs='+',choices=list(CASES),default=list(CASES))
selected=parser.parse_args().cases
data, tracks, source_camera, _ = load()
stage = Usd.Stage.Open(str(SOURCE/'replay.usda'))
source_frames = data['frames']
names = list(data['names'])
paths = list(tracks)
joints = [names.index(f'Rarm{i}_Joint') for i in range(1,8)]
arm = '/World/Robot/root_joint/'
grip = '/World/Robot/Native_right/Links/base'
shoulder = arm+'Rarm_base_link'
tip = np.array([0.,-.099,0.])
anchor = int(np.where(source_frames==1196)[0][0])
home = tracks[grip][anchor]
seed = data['joints'][anchor,joints]
origins, axes, lower, upper = [], [], [], []
for i in range(1,8):
    joint = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath(arm+f'joints/Rarm{i}_Joint'))
    parent = tracks[str(joint.GetBody0Rel().GetTargets()[0])][anchor]
    v = Gf.Vec3f(*np.eye(3)['XYZ'.index(joint.GetAxisAttr().Get())])
    axes.append(parent[:3,:3] @ joint.GetLocalRot0Attr().Get().Transform(v))
    origins.append((parent @ np.r_[joint.GetLocalPos0Attr().Get(),1])[:3])
    lower.append(np.deg2rad(joint.GetLowerLimitAttr().Get()))
    upper.append(np.deg2rad(joint.GetUpperLimitAttr().Get()))
axes,origins=np.array(axes),np.array(origins)
def fk(q):
    mats = np.zeros((8,4,4))
    mats[0] = np.eye(4)
    rots = Rotation.from_rotvec(axes*(q-seed)[:,None]).as_matrix()
    for i,(r,o) in enumerate(zip(rots,origins)):
        pivot = np.eye(4)
        pivot[:3,:3] = r
        pivot[:3,3] = o-r@o
        mats[i+1] = mats[i]@pivot
    return mats

def ease(x):
    w=np.clip(x,0,1)
    return w*w*(3-2*w)

fps=20
times=np.arange(261)/fps
# Slow the measured close/release transitions to let the fingers build and shed contact.
keys=[(0,1060),(3,1160),(4,1196),(4.9,1196),(6.2,1224),(7.7,1264),
      (9,1306),(10.25,1348),(11.05,1348),(12.2,1370),(13,1370)]
frames=np.interp(times,*np.array(keys).T)
def sample(vals):
    lo=np.clip(np.searchsorted(source_frames,frames,side='right')-1,0,len(source_frames)-2)
    w=((frames-source_frames[lo])/(source_frames[lo+1]-source_frames[lo])).reshape((-1,)+(1,)*(vals.ndim-1))
    return (1-w)*vals[lo]+w*vals[lo+1]
def sample_pose(seq):
    mats=np.repeat(np.eye(4)[None],len(frames),axis=0)
    mats[:,:3,3]=sample(seq[:,:3,3])
    mats[:,:3,:3]=Slerp(source_frames,Rotation.from_matrix(seq[:,:3,:3]))(frames).as_matrix()
    return mats
base_links={path:sample_pose(tracks[path]) for path in paths}
real_arm=sample(data['joints'])[:,joints]
real_wrist=base_links[grip]
real_tip=real_wrist[:,:3,3]+real_wrist[:,:3,:3]@tip
pick_idx=round(4*fps); drop_idx=round(10.25*fps)
floor=-.577
orig=np.array(UsdGeom.Xformable(stage.GetPrimAtPath('/World/PickedBottle')).GetLocalTransformation(0)).T
bowl=UsdGeom.Xformable(stage.GetPrimAtPath('/World/Bin'))
handle=UsdGeom.BasisCurves(stage.GetPrimAtPath('/World/BinHandle'))
h_ref=np.array(handle.GetPointsAttr().Get(float((1348-1020)/2)))
bin_ref=np.array(bowl.GetLocalTransformation(float((1348-1020)/2)).ExtractTranslation())
left_mid=(base_links['/World/Robot/Native_left/Links/pos_pad'][:,:3,3]+base_links['/World/Robot/Native_left/Links/neg_pad'][:,:3,3])/2
# A rigid handle follows the left fingertips, with the vessel upright under gravity.
base_bin=left_mid+(bin_ref-h_ref[1])
length=float(np.load(SOURCE/'drop_inputs.npz')['length'])
phases=np.select([times<4,times<4.9,times<7.7,times<10.25,times<11.05],['Approach','Close','Lift','Carry','Release'],default='Retreat')
opens=1-ease((times-4)/.55)+ease((times-10.25)/.5)
for label in selected:
    xy=CASES[label]
    dest=ROOT/label; dest.mkdir(exist_ok=True)
    body=np.array([*xy,floor+.0355])
    initial=np.eye(4);initial[:3,:3]=np.eye(3)[:,[1,2,0]];initial[:3,3]=body+[.092,0,0]
    delta=body-real_tip[pick_idx]
    # Alter parking position during the recorded approach; the arm supplies the residual reach.
    chassis=(.67*ease((times-.1)/2.7))[:,None]*np.r_[delta[:2],0.]
    # Adjust the linear waist axis vertically by up to 2 cm around the low grasp.
    waist_delta=-.02*ease(times/3)*(1-ease((times-4.9)/2))
    bin_pos=base_bin+chassis; bin_pos[:,2]+=waist_delta
    handles=bin_pos[:,None,:]+(h_ref-bin_ref)
    link_mats=np.stack([base_links[k] for k in paths],axis=1)
    link_mats[:,:,:3,3]+=chassis[:,None,:]
    for j,path in enumerate(paths):
        if not any(n in path for n in ['base_link','tire','turn']) or path==shoulder or path.endswith('Larm_base_link'):
            link_mats[:,j,2,3]+=waist_delta
    shoulder_motion=link_mats[:,paths.index(shoulder)]@np.linalg.inv(tracks[shoulder][anchor])
    pick_correction=delta-chassis[pick_idx]-[0,0,waist_delta[pick_idx]]
    release_goal=bin_pos[drop_idx]+[.003,-.020,.105]
    release_correction=release_goal-real_tip[drop_idx]-chassis[drop_idx]
    poses=[]; qs=[]; errors=[]
    for k,t in enumerate(times):
        # The source grasp offset fades out during lift. The bin-relative target takes over at transfer.
        pick_w=ease(t/2.8)*(1-ease((t-4.9)/2.5))
        drop_w=ease((t-8.2)/1.9)*(1-ease((t-11.05)/1.15))
        goal=real_tip[k]+chassis[k]+[0,0,waist_delta[k]]+pick_w*pick_correction+drop_w*release_correction
        # Raise slightly on the way to the rim and approach from the near side.
        goal[2]+=.035*ease((t-7.7)/1.0)*(1-ease((t-9.6)/.65))
        ori=real_wrist[k,:3,:3] @ Rotation.from_euler("x",-14*drop_w,degrees=True).as_matrix()
        prior=real_arm[k]; prev=qs[-1] if qs else prior
        def residual(q):
            m=shoulder_motion[k]@fk(q)[-1]@home
            p=m[:3,3]+m[:3,:3]@tip
            return np.r_[p-goal,.12*Rotation.from_matrix(m[:3,:3]@ori.T).as_rotvec(),
                         .018*(q-prior)*[1,1,1,2.6,1,1,1],.007*(q-prev)]
        q=least_squares(residual,np.clip(prev,lower,upper),bounds=(lower,upper),max_nfev=25).x
        chain=fk(q);qs.append(q)
        wrist=shoulder_motion[k]@chain[-1]@home
        poses.append(wrist);errors.append(np.linalg.norm(wrist[:3,3]+wrist[:3,:3]@tip-goal))
        for j,path in enumerate(paths):
            name=path.rsplit('/',1)[-1]
            if name.startswith('Rarm') and name.endswith('_Link') and name[4:-5].isdigit(): n=int(name[4:-5])
            elif name=='Rgripper_Link' or '/Native_right/' in path: n=7
            else: continue
            link_mats[k,j]=shoulder_motion[k]@chain[n]@tracks[path][anchor]
    robot=sample(data['joints']);robot[:,joints]=qs;robot[:,names.index('Waist1_Joint')]+=waist_delta
    robot[:,names.index('Rgripper_Joint')]=opens
    plan=dict(links=paths,link_matrices=link_mats,times=times,q=qs,open_fraction=opens,phases=phases,wrists=poses,
              initial=initial,original=orig,bin=bin_pos[0],handle=handles[0],bin_path=bin_pos,handle_path=handles,
              length=length,reference=anchor,world_from_robot=np.eye(4),floor_z=floor,errors=errors,
              source_frames=frames,joint_names=names,joint_targets=robot,source_arm=real_arm,
              head_camera=sample_pose(source_camera)@np.diag([1,-1,-1,1]),chassis_offset=chassis)
    plan['head_camera'][:,:3,3]+=chassis;plan['head_camera'][:,2,3]+=waist_delta
    np.savez_compressed(dest/'plan.npz',**plan)
    print(label,'pick/drop errors mm',np.round(np.array(errors)[[pick_idx,drop_idx]]*1000,1),
          'elbow range',np.degrees(np.array(qs)[pick_idx:drop_idx+1,3]).min(),flush=True)
