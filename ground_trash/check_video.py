"""Compare visible cap centres in the two encoded views on held-out frames."""
import json
from pathlib import Path

import cv2
import numpy as np

root = Path(__file__).resolve().parent
report = json.loads((root / "validation.json").read_text())
clip = cv2.VideoCapture(str(root / "video/ground-trash-replay.mp4"))
assert int(clip.get(cv2.CAP_PROP_FRAME_COUNT)) == report["frame_count"]
# Source annotations specify the search windows independently of the rendered image.
holdout = {1120:(369,313),1180:(458,280),1270:(391,357),1310:(311,337),1334:(245,340)}
comparisons = {}
for frame,(x,y) in holdout.items():
    clip.set(cv2.CAP_PROP_POS_FRAMES,(frame-report["first_frame"])//2)
    valid,image=clip.read()
    assert valid
    centers=[]
    for offset_x in (0,540):
        region=image[y+36-15:y+36+16,x+offset_x-15:x+offset_x+16]
        h,s,v=cv2.split(cv2.cvtColor(region,cv2.COLOR_BGR2HSV))
        rows,cols=np.where(((h<10)|(h>165))&(s>52)&(v>35))
        if len(rows)<5:
            raise RuntimeError(f"Could not find cap at frame {frame}")
        centers.append(np.array([x+cols.mean()-15,y+rows.mean()-15]))
    comparisons[frame]=float(np.linalg.norm(centers[0]-centers[1]))
report["rendered_cap_holdout_error_px_540"]=comparisons
report["rendered_cap_holdout_median_px"]=float(np.median(list(comparisons.values())))
(root/"validation.json").write_text(json.dumps(report,indent=2))
