"""Extract exact 1344x768 3-panel SolarRenderer reference frame (f=0, both hands empty + bin on floor)
from real ep28 video streams on ali.
"""
import argparse
from pathlib import Path
import cv2
import numpy as np

DATA = Path("/mnt/data/cpfs/b5/post_train_data/lijixiang/ground_trash/raw/ground_trash_DC-20260924-004_gen1110_ep28")
HEAD_RECT = (96, 0, 768, 768)
LEFT_RECT = (864, 0, 384, 384)
RIGHT_RECT = (864, 384, 384, 384)


def grab_frame(mp4_path: Path, frame_idx: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(mp4_path))
    assert cap.isOpened(), f"Failed to open {mp4_path}"
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, bgr = cap.read()
    cap.release()
    assert ok, f"Failed to read frame {frame_idx} from {mp4_path}"
    return bgr


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path, default=DATA)
    p.add_argument("--frame", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("/tmp/omp-mq03-v12/v2_full_horizon/proto01/real_ref_f0.png"))
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    vdir = args.dataset / "videos"
    v_head = next(vdir.glob("*head*/chunk-000/*.mp4"))
    v_left = next(vdir.glob("*left*/chunk-000/*.mp4"))
    v_right = next(vdir.glob("*right*/chunk-000/*.mp4"))

    canvas = np.zeros((768, 1344, 3), dtype=np.uint8)
    specs = [
        (v_head, (152, 1048, 512, 1408), HEAD_RECT),
        (v_left, (230, 1030, 560, 1360), LEFT_RECT),
        (v_right, (230, 1030, 560, 1360), RIGHT_RECT),
    ]
    for path, (y0, y1, x0, x1), (cx, cy, cw, ch) in specs:
        bgr = grab_frame(path, args.frame)
        crop = bgr[y0:y1, x0:x1]
        resized = cv2.resize(crop, (cw, ch), interpolation=cv2.INTER_AREA)
        canvas[cy : cy + ch, cx : cx + cw] = resized

    cv2.imwrite(str(args.out), canvas)
    print(f"SAVED {args.out} ({args.out.stat().st_size/1e3:.1f} KB)")


if __name__ == "__main__":
    main()
