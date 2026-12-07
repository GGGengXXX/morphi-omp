"""Cross-check all valid 23D targets and every RGB timestamp in the delivered dataset."""
from pathlib import Path
import json

import av
import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image, ImageDraw
from lerobot.processor.chunk_reference_action_processor import head_cam_world_to_camera, transform_chunk_reference_actions

root=Path(__file__).resolve().parent
template=json.loads((root/"train_template.json").read_text())
cols=template["policy"]["action_feature_indices"]
episodes=pq.read_table(root/"dataset/data/chunk-000/file-000.parquet")
report={}
preview=Image.new("RGB",(5*145,4*(3*130+25)),"white")
paint=ImageDraw.Draw(preview)
for ep,name in enumerate(["near","right","left","holdout"]):
    episode=episodes.slice(ep*391,391)
    arr=lambda k:torch.from_numpy(np.stack(episode[k].to_pylist()).astype("float32"))
    states=arr("observation.state"); commands=arr("action")
    actual=np.load(root/"actions23"/(name+".npz"))
    grid=torch.arange(391)[:,None]+torch.arange(50)
    mask=(grid+1)<391
    assert np.array_equal(mask.numpy(),actual["valid"])
    target=states[(grid+1).clamp(max=390)].clone()
    target[:,:, [0,26]]=commands[grid.clamp(max=390)][:,:,[0,26]]
    x=transform_chunk_reference_actions(target,states,head_cam_world_to_camera(states),root_actions_chunk_reference=True,tcp_reference_frame="chunk_start_base_link")[:,:,cols]
    diff=np.abs(x.numpy()[mask]-actual["action"][mask])
    assert diff.max()<3e-5, (name,diff.max())
    record={"valid_action_steps":int(mask.sum()),"max_action_error":float(diff.max()),"videos":{}}
    paint.text((4,ep*415+4),name+"    0s                 4s                 7s                10s               13s",fill="black")
    for j,v in enumerate(["head","left","right"]):
        path=root/"dataset/videos"/("observation.images."+v)/"chunk-000"/f"file-{ep:03d}.mp4"
        with av.open(str(path)) as clip:
            times=[]; contrasts=[]; means=[]
            for k,frame in enumerate(clip.decode(video=0)):
                times.append(float(frame.pts*frame.time_base))
                im=frame.to_ndarray(format="rgb24")
                assert im.shape==(448,448,3)
                img=im[::8,::8]
                contrasts.append(float(img.std())); means.append(float(img.mean()))
                if k in [0,120,210,300,390]:
                    at=[0,120,210,300,390].index(k)
                    preview.paste(Image.fromarray(im).resize((130,130)),(at*145,ep*415+25+j*130))
            assert len(times)==391 and np.allclose(times,np.arange(391)/30,atol=1e-6)
            assert min(contrasts)>2 and min(means)>3, (name,v,min(means),min(contrasts))
            record["videos"][v]={"frames":len(times),"min_spatial_std":min(contrasts),"min_mean_rgb":min(means),"max_abs_time_error_s":float(np.max(np.abs(times-np.arange(391)/30)))}
    report[name]=record
(root/"verification/media_and_actions.json").write_text(json.dumps(report,indent=2)+"\n")
preview.save(root/"verification/three_views.jpg",quality=89)
