"""Exact Mobile64 quantiles from valid same-episode targets, with Morphi's torch transforms."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import torch
from lerobot.processor.chunk_reference_action_processor import (
    head_cam_world_to_camera, transform_chunk_reference_actions, transform_chunk_reference_state,
)

def main():
    root=Path(__file__).resolve().parent
    ds=root/"dataset"
    src=ds/"data/chunk-000/file-000.parquet"
    rows=pq.read_table(src)
    states=[]; actions=[]
    for episode in np.unique(rows["episode_index"]):
        table=rows.filter(__import__("pyarrow").compute.equal(rows["episode_index"],int(episode)))
        state=torch.tensor(np.stack(table["observation.state"].to_pylist()),dtype=torch.float32)
        cmd=torch.tensor(np.stack(table["action"].to_pylist()),dtype=torch.float32)
        cam=head_cam_world_to_camera(state)
        opts={"tcp_reference_frame":"chunk_start_base_link"}
        states.append(transform_chunk_reference_state(state,cam,root_state_chunk_reference=True,**opts).numpy())
        grid=torch.arange(len(state))[:,None]+torch.arange(50)
        targets=state[(grid+1).clamp(max=len(state)-1)].clone()
        targets[:,:,[0,26]]=cmd[grid.clamp(max=len(state)-1)][:,:,[0,26]]
        x=transform_chunk_reference_actions(targets,state,cam,root_actions_chunk_reference=True,**opts)
        actions.append(x[grid+1<len(state)].numpy())
    results={}
    for key,r in [("observation.state",states),("action",actions)]:
        x=np.concatenate(r).astype(np.float64)
        keys=("min","max","mean","std","q01","q10","q50","q90","q99")
        results[key]={k:v.tolist() for k,v in zip(keys,[x.min(0),x.max(0),x.mean(0),x.std(0),*np.quantile(x,[.01,.1,.5,.9,.99],axis=0)])}
        results[key]["count"]=[len(x)]
    path=ds/"meta/chunk_reference.json"
    path.write_text(json.dumps(results,indent=2)+"\n")
    meta_path=path.with_suffix(".metadata.json")
    meta=json.loads(meta_path.read_text())
    meta.update(dataset_root=str(ds),quantile_algorithm="numpy exact linear quantile over every valid same-episode step")
    meta_path.write_text(json.dumps(meta,indent=2)+"\n")
    files=[src,path,meta_path]
    (root/"source_hashes.json").write_text(json.dumps({str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files},indent=2)+"\n")
if __name__=="__main__":
    main()
