"""Build visual QC contact sheets and side-by-side comparison videos for SolarRenderer OMP batches."""
import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np


def sample_frames(mp4: Path, indices):
    cap = cv2.VideoCapture(str(mp4))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    for idx in indices:
        i = min(max(int(idx), 0), max(total - 1, 0))
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, bgr = cap.read()
        if not ok:
            raise RuntimeError(f"Failed reading frame {i} from {mp4}")
        out.append(bgr)
    cap.release()
    return out


def make_contact_sheet(cases, solar_dir: Path, out_jpg: Path):
    # 4 key timestamps across 158 frames (13.0s): start(0), grasp(55 ~4.5s), lift/carry(91 ~7.5s), drop/bin(134 ~11.0s)
    key_idxs = [0, 55, 91, 134]
    key_labels = ["t=0.0s Start", "t=4.5s Grasp", "t=7.5s Lift/Carry", "t=11.0s Drop"]
    thumb_w, thumb_h = 336, 192  # 1344x768 / 4
    label_w = 110
    header_h = 32
    rows = len(cases)
    canvas = np.full((header_h + rows * thumb_h, label_w + len(key_idxs) * thumb_w, 3), 24, dtype=np.uint8)

    for c, lbl in enumerate(key_labels):
        cv2.putText(canvas, lbl, (label_w + c * thumb_w + 10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1, cv2.LINE_AA)

    for r, name in enumerate(cases):
        mp4 = solar_dir / f"solar_{name}.mp4"
        y0 = header_h + r * thumb_h
        cv2.putText(canvas, name, (10, y0 + thumb_h // 2 + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 210, 80), 2, cv2.LINE_AA)
        frames = sample_frames(mp4, key_idxs)
        for c, bgr in enumerate(frames):
            thumb = cv2.resize(bgr, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA)
            x0 = label_w + c * thumb_w
            canvas[y0 : y0 + thumb_h, x0 : x0 + thumb_w] = thumb

    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_jpg), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    print(f"Wrote contact sheet ({rows} cases, {canvas.shape[1]}x{canvas.shape[0]}) -> {out_jpg}", flush=True)


def make_comparison_mp4(name: str, struct_mp4: Path, solar_mp4: Path, out_mp4: Path):
    cap_a = cv2.VideoCapture(str(struct_mp4))
    cap_b = cv2.VideoCapture(str(solar_mp4))
    w, h = 672, 384  # half-res side-by-side -> 1344x384
    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w*2}x{h}", "-r", "24", "-i", "-",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "fast",
            "-movflags", "+faststart", str(out_mp4),
        ],
        stdin=subprocess.PIPE,
    )
    while True:
        oka, fa = cap_a.read()
        okb, fb = cap_b.read()
        if not (oka and okb):
            break
        ra = cv2.resize(fa, (w, h), interpolation=cv2.INTER_AREA)
        rb = cv2.resize(fb, (w, h), interpolation=cv2.INTER_AREA)
        cv2.putText(ra, f"Isaac Sim ({name})", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(rb, f"SolarRenderer 4-step ({name})", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80, 255, 160), 2, cv2.LINE_AA)
        proc.stdin.write(np.hstack([ra, rb]).tobytes())
    cap_a.release()
    cap_b.release()
    proc.stdin.close()
    assert proc.wait() == 0
    print(f"Wrote comparison video -> {out_mp4}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--solar-dir", type=Path, required=True)
    p.add_argument("--struct-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--cases", nargs="+", required=True)
    p.add_argument("--compare-cases", nargs="*", default=[])
    args = p.parse_args()

    # Split contact sheets into chunks of at most 12 rows so images stay readable
    chunk = 12
    for idx in range(0, len(args.cases), chunk):
        sub = args.cases[idx : idx + chunk]
        suffix = "" if len(args.cases) <= chunk else f"_part{idx // chunk + 1}"
        make_contact_sheet(sub, args.solar_dir, args.out_dir / f"qc_overview{suffix}.jpg")

    for name in args.compare_cases:
        make_comparison_mp4(
            name,
            args.struct_dir / f"structure_{name}.mp4",
            args.solar_dir / f"solar_{name}.mp4",
            args.out_dir / f"compare_{name}.mp4",
        )


if __name__ == "__main__":
    main()
