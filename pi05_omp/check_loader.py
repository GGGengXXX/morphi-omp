"""Compare actual video-decoding loader targets to the shipped unnormalized policy chunks."""
import argparse
import json
import tempfile
import hashlib
from pathlib import Path
import draccus
import numpy as np
import torch
from lerobot.configs.train import TrainPipelineConfig
from lerobot.scripts.lerobot_train import make_dataset
from lerobot.processor.chunk_reference_action_processor import head_cam_world_to_camera, transform_chunk_reference_actions

p=argparse.ArgumentParser();p.add_argument("--first-only",action="store_true");args=p.parse_args()
root=Path(__file__).resolve().parent
cfg=draccus.parse(TrainPipelineConfig,config_path=str(root/"train_template.json"),args=[])
cfg.dataset.root=str(root/"dataset")
tmp=tempfile.TemporaryDirectory(prefix="omp-loader-")
stats=root/"dataset/meta/chunk_reference.json"
source=stats.with_suffix(".metadata.json")
for file,h in json.loads((root/"source_hashes.json").read_text()).items():
    assert hashlib.sha256((root/file).read_bytes()).hexdigest()==h,file
meta=json.loads(source.read_text())
meta["dataset_root"]=cfg.dataset.root
cache=Path(tmp.name)/stats.name
cache.write_bytes(stats.read_bytes())
cache.with_suffix(".metadata.json").write_text(json.dumps(meta))
cfg.dataset.chunk_reference_stats_path=str(cache)
if args.first_only:cfg.dataset.episodes=[0]
dataset=make_dataset(cfg)
log=[]
for ep,name in enumerate(("near","right","left","holdout")[:1 if args.first_only else 4]):
    stored=np.load(root/"actions23"/(name+".npz"))
    for frame in [0,120,210,305,380]:
        item=dataset[ep*391+frame]; state=item["observation.state"].unsqueeze(0)
        assert item["task"]=="酒店捡垃圾" and int(item["frame_index"])==frame and int(item["episode_index"])==ep
        out=transform_chunk_reference_actions(item["action"].unsqueeze(0),state,head_cam_world_to_camera(state),
                root_actions_chunk_reference=True,tcp_reference_frame="chunk_start_base_link")[0,:,cfg.policy.action_feature_indices].numpy()
        valid=stored["valid"][frame]
        diff=float(np.abs(out[valid]-stored["action"][frame,valid]).max())
        assert diff<3e-5, (name,frame,diff)
        assert all(tuple(item["observation.images."+v].shape)==(3,448,448) for v in ["left","right","head"])
        log.append({"case":name,"frame":frame,"valid_steps":int(valid.sum()),"max_abs_action_error":diff})
        print(name,frame,diff,flush=True)
if not args.first_only:(root/"verification/loader.json").write_text(json.dumps(log,indent=2)+"\n")
