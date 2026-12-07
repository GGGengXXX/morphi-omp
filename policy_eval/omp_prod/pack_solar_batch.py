"""Pack synchronized 3-view 448x448 RGB renders into SolarRenderer 1344x768x158 structure videos."""
import argparse
import subprocess
from pathlib import Path

import cv2
import numpy as np

W, H = 1344, 768
HEAD_RECT = (96, 0, 768, 768)
LEFT_RECT = (864, 0, 384, 384)
RIGHT_RECT = (864, 384, 384, 384)
N_FRAMES = 158
OUT_FPS = 24


def read_all_frames(path: Path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, img = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    cap.release()
    assert len(frames) > 0, f"Empty video: {path}"
    return frames


def pack_canvas(head_rgb, left_rgb, right_rgb):
    canvas = np.zeros((H, W, 3), dtype=np.uint8)
    hx, hy, hw, hh = HEAD_RECT
    lx, ly, lw, lh = LEFT_RECT
    rx, ry, rw, rh = RIGHT_RECT
    canvas[hy : hy + hh, hx : hx + hw] = cv2.resize(head_rgb, (hw, hh), interpolation=cv2.INTER_AREA)
    canvas[ly : ly + lh, lx : lx + lw] = cv2.resize(left_rgb, (lw, lh), interpolation=cv2.INTER_AREA)
    canvas[ry : ry + rh, rx : rx + rw] = cv2.resize(right_rgb, (rw, rh), interpolation=cv2.INTER_AREA)
    return canvas


def pack_one(name: str, rgb_dir: Path, out_mp4: Path):
    heads = read_all_frames(rgb_dir / "head.mp4")
    lefts = read_all_frames(rgb_dir / "left.mp4")
    rights = read_all_frames(rgb_dir / "right.mp4")
    n = min(len(heads), len(lefts), len(rights))
    idxs = np.round(np.linspace(0, n - 1, N_FRAMES)).astype(int)

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(OUT_FPS), "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", "-preset", "fast",
        "-movflags", "+faststart", str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in idxs:
        frame = pack_canvas(heads[i], lefts[i], rights[i])
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    assert proc.wait() == 0, f"ffmpeg failed for {name}"
    print(f"[PACKED] {name}: {n}f -> {N_FRAMES}f ({out_mp4.stat().st_size/1e6:.2f} MB)", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rgb-dirs", nargs="+", required=True, help="Pairs of name=dir or plain dirs")
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for spec in args.rgb_dirs:
        if "=" in spec:
            name, d = spec.split("=", 1)
            rgb_dir = Path(d)
        else:
            rgb_dir = Path(spec)
            name = rgb_dir.name
        pack_one(name, rgb_dir, args.out_dir / f"structure_{name}.mp4")


if __name__ == "__main__":
    main()
