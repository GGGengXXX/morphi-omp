"""Screen a physically executed trial before exporting aligned observations and actions."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/'ground_trash'
sys.path.insert(0,str(SOURCE))
from geometry import transforms
from check_contacts import inspect

parser=argparse.ArgumentParser()
parser.add_argument('case',type=Path)
case=parser.parse_args().case.resolve()
p=np.load(case/'plan.npz'); run=np.load(case/'execution.npz')
rate=int(run['rate'])
steps=np.arange(len(run['bottle']))/rate
bottle=transforms(run['bottle'])
xyz=(bottle@np.array([0,0,-.092,1]))[:,:3]
lift=xyz[:,2]-xyz[0,2]
carry=(steps>=5.2)&(steps<10.25)
bilateral=np.all(run['pad_forces']>.03,axis=1)
elbow=np.degrees(p['q'][:,3]); ref=np.degrees(p['source_arm'][:,3]); hold=(p['times']>=4)&(p['times']<=10.25)
speed=np.linalg.norm(run['bottle_velocity'][-240:,:3],axis=1)
inspect(case/'planned-pick.usda',case/'mesh-check.json')
mesh=json.loads((case/'mesh-check.json').read_text())
waist=np.degrees(p['joint_targets'][:,list(p['joint_names']).index('Waist2_Joint')])
metrics={'bottle_xy_m':xyz[0,:2].tolist(),'offset_from_original_cm':float(np.linalg.norm(xyz[0,:2]-(p['original']@np.array([0,0,-.092,1]))[:2])*100),
         'lift_cm_at_7s':float(lift[7*rate]*100),'carry_bilateral_fraction':float(bilateral[carry].mean()),
         'max_elbow_error_degrees_vs_demo':float(np.max(abs(elbow[hold]-ref[hold]))),
         'elbow_min_max_degrees':[float(elbow[hold].min()),float(elbow[hold].max())],
         'waist_pick_release_deg':waist[[80,205]].tolist(),'last_half_sec_max_speed_m_s':float(speed.max()),
         'bin_intersections':mesh['intersecting_samples'],'below_rim_cm':-mesh['final_highest_point_from_rim_mm']/10}
checks={'physical_lift':metrics['lift_cm_at_7s']>15,'grip':metrics['carry_bilateral_fraction']>.90,
        'elbow_reference':metrics['max_elbow_error_degrees_vs_demo']<25,
        'bin_mesh_and_containment':bool(mesh['passed']), 'at_rest':speed.max()<.02}
clearance_file=case/'clearance.json'
checks['arm_clearance']=not json.loads(clearance_file.read_text())['intersections_first_last_count']
report={'case':case.name,'passed':all(checks.values()),'checks':{k:bool(v) for k,v in checks.items()},**metrics}
(case/'result.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report),flush=True)
if report['passed']:
    take=np.arange(0,len(steps),rate//20)
    base=p['link_matrices'][:,list(p['links']).index('/World/Robot/root_joint/base_link')]
    root_xy_yaw=np.column_stack([base[:,0,3],base[:,1,3],np.arctan2(base[:,1,0],base[:,0,0])])
    # Wheel encoders belong to the original odometry. Represent retargeted base motion directly.
    names=p['joint_names']
    used=[i for i,n in enumerate(names) if n.startswith(('Rarm','Larm','Waist','Head','Rgripper','Lgripper'))]
    q=p['joint_targets'][:,used]
    from pxr import Usd,UsdGeom
    camera_stage=Usd.Stage.Open(str(case/'planned-pick.usda'))
    camera=UsdGeom.Camera(camera_stage.GetPrimAtPath('/World/HeadReplay'))
    focal=camera.GetFocalLengthAttr().Get(); aperture=camera.GetHorizontalApertureAttr().Get()
    kv=540*focal/aperture
    intrinsics=np.array([[kv,0,269.5],[0,kv,269.5],[0,0,1.]])
    np.savez_compressed(case/'trajectory.npz',time_s=p['times'],joint_names=names[used],head_rgb_K=intrinsics,
                        next_base_xy_yaw=np.r_[root_xy_yaw[1:],root_xy_yaw[-1:]],
                        joint_target=q,next_joint_target=np.concatenate([q[1:],q[-1:]]),
                        base_xy_yaw=root_xy_yaw,bottle_pose_xyzw=run['bottle'][take],
                        bin_xyz=p['bin_path'],pad_contact_N=run['pad_forces'][take],
                        camera_world_from_usd=p['head_camera'],source_frame=p['source_frames'])
