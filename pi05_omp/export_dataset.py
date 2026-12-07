"""Export accepted OMP runs using the MZ-2501 mobile64 source and 23D policy conventions."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation, Slerp

NAMES = ("near", "right", "left", "holdout")
CAMERAS = ("left", "right", "head")
T = np.arange(391)/30
TASK = "酒店捡垃圾"

def poses(x):
    m = np.broadcast_to(np.eye(4), x.shape[:-1]+(4,4)).copy()
    m[..., :3, 3] = x[..., :3]
    m[..., :3, :3] = Rotation.from_quat(x[...,3:].reshape(-1,4)).as_matrix().reshape(x.shape[:-1]+(3,3))
    return m

def interpolate_pose(t,m):
    out=np.tile(np.eye(4),(len(T),1,1))
    out[:,:3,:3]=Slerp(t,Rotation.from_matrix(m[:,:3,:3]))(T).as_matrix()
    out[:,:3,3]=np.stack([np.interp(T,t,col) for col in m[:,:3,3].T],axis=-1)
    return out

def pose9(m):
    return np.concatenate((m[...,:3,3],m[...,:3,0],m[...,:3,1]),axis=-1)

def stats(x):
    return {**{k:v.tolist() for k,v in zip(("min","max","mean","std","q01","q10","q50","q90","q99"),
             (x.min(0),x.max(0),x.mean(0),x.std(0),*np.quantile(x,[.01,.10,.50,.90,.99],axis=0)))}, "count":[len(x)]}

def write_json(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--runs",type=Path,required=True)
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--package",type=Path,required=True)
    a=p.parse_args()
    root=a.package/"dataset"
    for sub in ["data/chunk-000","meta/episodes/chunk-000"]:
        (root/sub).mkdir(parents=True,exist_ok=True)
    ref=json.loads((a.reference/"meta/info.json").read_text())
    layout=ref["mobile_manipulation_64_conversion"]
    tool=np.array(layout["T_flange_tcp"])
    features={k:ref["features"][k] for k in ["observation.state","action","timestamp","episode_index","frame_index","task_index","index","next.done"]}
    for v in CAMERAS:
        key="observation.images."+v
        features[key]={"dtype":"video","shape":[448,448,3],"names":["height","width","channels"],
                       "info":{"video.height":448,"video.width":448,"video.codec":"h264","video.pix_fmt":"yuv420p","video.is_depth_map":False,"video.fps":30,"video.channels":3,"has_audio":False}}
    episodes=[]; rows=[]; all_states=[]; all_actions=[]
    base="\u002fWorld/Robot/root_joint/"
    (a.package/"verification").mkdir(exist_ok=True)
    for ep,name in enumerate(NAMES):
        case=a.runs/name
        outcome=json.loads((case/"result.json").read_text()); assert outcome["passed"]
        plan=np.load(case/"plan.npz"); run=np.load(case/"execution.npz")
        t=plan["times"]; links=list(plan["links"]); matrices=plan["link_matrices"]; joints=list(plan["joint_names"])
        chassis=interpolate_pose(t,matrices[:,links.index(base+"base_link")])
        ref_from_world=np.linalg.inv(chassis[0])
        chassis=ref_from_world@chassis
        head=ref_from_world@interpolate_pose(t,plan["head_camera"]@np.diag([1,-1,-1,1]))
        states=np.zeros((len(T),64),np.float32)
        states[:,61:]=np.c_[chassis[:,:2,3],np.arctan2(chassis[:,1,0],chassis[:,0,0])]
        right=poses(run["poses"])
        commands={}
        for offset,side,english in [(0,"L","left"),(26,"R","right")]:
            flange=matrices[:,links.index(base+side+"gripper_Link")]
            states[:,offset+1:offset+10]=pose9(head)
            tcp=ref_from_world@interpolate_pose(t,flange)@tool
            states[:,offset+10:offset+19]=pose9(tcp)
            for j in range(7):
                states[:,offset+19+j]=np.interp(T,t,plan["joint_targets"][:,joints.index(f"{side}arm{j+1}_Joint")])
            # The native mimic joint moves the nut -0.06666667 mm per degree.
            # -120 deg (closed) gives +8 mm, +180 deg (open) gives -12 mm.
            link_root=f"/World/Robot/Native_{english}/Links/"
            if side=="R":
                basis=right[:,list(run["links"]).index(link_root+"base")]
                slider=right[:,list(run["links"]).index(link_root+"slider")]
            else:
                basis=matrices[:,links.index(link_root+"base")]
                slider=matrices[:,links.index(link_root+"slider")]
            nut=(np.linalg.inv(basis)@slider)[:,1,3]
            states[:,offset]=np.clip(np.interp(T,t,(.008-nut)/.020),0,1)
            commands[offset]=np.clip(np.interp(T,t,plan["joint_targets"][:,joints.index(side+"gripper_Joint")]),0,1)
        actions=states[np.minimum(np.arange(len(T))+1,len(T)-1)].copy()
        for dim,cmd in commands.items():actions[:,dim]=cmd
        assert np.isfinite(states).all() and np.isfinite(actions).all()
        all_states.append(states);all_actions.append(actions)
        # Full unnormalized policy targets, including an explicit validity mask for episode padding.
        tc=np.arange(len(T)); offsets=np.arange(50); idx=tc[:,None]+offsets
        valid=idx+1<len(T); future=np.minimum(idx+1,len(T)-1); command=np.minimum(idx,len(T)-1)
        local=np.linalg.inv(chassis)[:,None]
        xyz=[]
        for side in ("L","R"):
            flange=matrices[:,links.index(base+side+"gripper_Link")]
            tcp=ref_from_world@interpolate_pose(t,flange)@tool
            dim=0 if side=="L" else 26
            xyz.extend((commands[dim][command,None],pose9(local@tcp[future])))
        rel=local@chassis[future]
        chunk=np.concatenate((*xyz,rel[...,:2,3],np.arctan2(rel[...,1,0],rel[...,0,0])[...,None]),axis=-1).astype(np.float32)
        (a.package/"actions23").mkdir(exist_ok=True)
        np.savez_compressed(a.package/"actions23"/(name+".npz"),action=chunk,valid=valid,time_s=T)
        table=pa.table({"episode_index":np.full(len(T),ep,np.int64),"frame_index":tc,"timestamp":T.astype(np.float32),"task_index":np.zeros(len(T),np.int64),"index":ep*len(T)+tc,
                        "observation.state":pa.array(states.tolist(),type=pa.list_(pa.float32(),64)),"action":pa.array(actions.tolist(),type=pa.list_(pa.float32(),64)),"next.done":tc==len(T)-1})
        rows.append(table)
        e={"episode_index":ep,"tasks":[TASK],"length":len(T),"data/chunk_index":0,"data/file_index":0,"dataset_from_index":ep*len(T),"dataset_to_index":(ep+1)*len(T),"meta/episodes/chunk_index":0,"meta/episodes/file_index":0}
        for v in CAMERAS:
            key=f"videos/observation.images.{v}/"
            e.update({key+"chunk_index":0,key+"file_index":ep,key+"from_timestamp":0.,key+"to_timestamp":len(T)/30})
        episodes.append(e)
        write_json(a.package/"verification"/(name+"-physics.json"),outcome)
    pq.write_table(pa.concat_tables(rows),root/"data/chunk-000/file-000.parquet")
    pq.write_table(pa.Table.from_pylist(episodes),root/"meta/episodes/chunk-000/file-000.parquet")
    pd.DataFrame({"task_index":[0]},index=pd.Index([TASK],name="task")).to_parquet(root/"meta/tasks.parquet")
    info={k:ref[k] for k in ["codebase_version","data_path","video_path"]}
    info.update(robot_type="MZ2501-V1.2",fps=30,total_tasks=1,total_episodes=4,total_frames=4*len(T),splits={"train":"0:4"},features=features,chunks_size=1000,data_files_size_in_mb=100,video_files_size_in_mb=200,
                mobile_manipulation_64_conversion={k:layout[k] for k in ["tcp_pose_reference_frame","head_camera_pose_reference_frame","T_flange_tcp","head_cam_storage_semantics","tcp_storage_semantics"]})
    write_json(root/"meta/info.json",info)
    write_json(root/"meta/stats.json",{"observation.state":stats(np.concatenate(all_states)),"action":stats(np.concatenate(all_actions))})
if __name__=="__main__":
    main()
