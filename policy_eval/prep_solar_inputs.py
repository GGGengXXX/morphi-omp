"""Prepare clean 1344x768 3-panel structure video + real f1060 reference image for SolarRenderer."""
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

REAL_DS = Path("/mnt/data/cpfs/b5/post_train_data/lijixiang/ground_trash/raw/ground_trash_DC-20260924-004_gen1110_ep28")
SIM_DS = Path("/mnt/workspace/zgx/omp/omp-pi05-4/dataset")
OUT_DIR = Path("/tmp/omp-mq03-v12/solar_inputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

CROP_BOUNDS = {
    "head": (152, 1048, 512, 1408),
    "left": (230, 1030, 560, 1360),
    "right": (230, 1030, 560, 1360),
}

# Token-aligned (all multiples of 32px) 1344x768 canvas preserving 1:1 square aspect of all 3 MQ03 fisheye crops:
#   Head:        x=[96, 864],   y=[0, 768]   (768x768)
#   Left Wrist:  x=[864, 1248], y=[0, 384]   (384x384)
#   Right Wrist: x=[864, 1248], y=[384, 768] (384x384)
CANVAS_W, CANVAS_H = 1344, 768
BOXES = {
    "head": (96, 0, 768, 768),
    "left": (864, 0, 384, 384),
    "right": (864, 384, 384, 384),
}
NUM_FRAMES = 158
FPS = 24


def compose_canvas(views: dict[str, np.ndarray]) -> np.ndarray:
    canvas = np.zeros((CANVAS_H, CANVAS_W, 3), dtype=np.uint8)
    for k, (x, y, w, h) in BOXES.items():
        interp = cv2.INTER_CUBIC if w > views[k].shape[1] else cv2.INTER_AREA
        canvas[y : y + h, x : x + w] = cv2.resize(views[k], (w, h), interpolation=interp)
    return canvas


def main():
    # 1. Extract clean real MQ03 frame 1060 (no text overlays) -> real_ref_f1060.png
    real_views = {}
    for cam in ("head", "left", "right"):
        vp = REAL_DS / f"videos/observation.images.{cam}/chunk-000/file-000.mp4"
        cap = cv2.VideoCapture(str(vp))
        cap.set(cv2.CAP_PROP_POS_FRAMES, 1060)
        ok, bgr = cap.read()
        cap.release()
        assert ok, f"Failed to read real {cam} f1060"
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        y0, y1, x0, x1 = CROP_BOUNDS[cam]
        real_views[cam] = cv2.resize(rgb[y0:y1, x0:x1], (448, 448), interpolation=cv2.INTER_AREA)
    real_canvas = compose_canvas(real_views)
    cv2.imwrite(str(OUT_DIR / "real_ref_f1060.png"), cv2.cvtColor(real_canvas, cv2.COLOR_RGB2BGR))

    # 2. Extract 158 frames uniformly covering episode 0 (near, 391 frames @ 30Hz = 13.0s)
    caps = {
        cam: cv2.VideoCapture(str(SIM_DS / f"videos/observation.images.{cam}/chunk-000/file-000.mp4"))
        for cam in ("head", "left", "right")
    }
    sim_indices = np.round(np.linspace(0, 390, NUM_FRAMES)).astype(int).tolist()
    struct_path = OUT_DIR / "structure_near.mp4"
    writer = subprocess.Popen(
        [
            "ffmpeg", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{CANVAS_W}x{CANVAS_H}", "-r", str(FPS), "-i", "-",
            "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "14", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(struct_path),
        ],
        stdin=subprocess.PIPE,
    )
    frame_cache = {cam: {} for cam in ("head", "left", "right")}
    wanted = set(sim_indices)
    for fi in range(391):
        for cam, cap in caps.items():
            ok, bgr = cap.read()
            assert ok, f"Short read on {cam} at {fi}"
            if fi in wanted:
                frame_cache[cam][fi] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    for cap in caps.values():
        cap.release()

    for idx_out, fi in enumerate(sim_indices):
        canvas = compose_canvas({cam: frame_cache[cam][fi] for cam in ("head", "left", "right")})
        if idx_out == 0:
            cv2.imwrite(str(OUT_DIR / "sim_near_f0.png"), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
        writer.stdin.write(canvas.tobytes())
    writer.stdin.close()
    assert writer.wait() == 0

    meta = {
        "canvas_wh": [CANVAS_W, CANVAS_H],
        "boxes": BOXES,
        "fps": FPS,
        "num_frames": NUM_FRAMES,
        "sim_episode": 0,
        "sim_mode": "near",
        "sim_frame_indices": sim_indices,
    }
    (OUT_DIR / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Prepared {struct_path} ({NUM_FRAMES} frames @ {FPS}fps) and {OUT_DIR / 'real_ref_f1060.png'}", flush=True)


if __name__ == "__main__":
    main()
