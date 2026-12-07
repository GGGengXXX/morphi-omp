"""Run 2-chunk seamless SolarRenderer 4-step generation on B20Z for v2 full-horizon (20.0s = 315 frames):
  1. Chunk 1 (t=0..10s, 158f): structure_chunk1.mp4 + real_ref_f0_clean.png (appearance reference, frames=None)
  2. Extract exact final rendered frame of Chunk 1 (frame 157 -> chunk1_last.png)
  3. Chunk 2 (t=10..20s, 158f): structure_chunk2.mp4 + chunk1_last.png (EXACT first-frame lock, bind_first=True!)
  4. Stitch Chunk 1 [0..157] + Chunk 2 [1..157] = 315 seamless frames into solar_full_20s.mp4
     and generate side-by-side compare_sim_vs_solar_full_20s.mp4 + dense QC contact sheets!

Uses only stdlib + numpy + PIL + ffmpeg (no OpenCV dependency).
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def read_all_frames_rgb(mp4_path: Path, width: int = 1344, height: int = 768):
    cmd = [
        "ffmpeg", "-loglevel", "error", "-i", str(mp4_path),
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    raw = subprocess.check_output(cmd)
    frame_bytes = width * height * 3
    n = len(raw) // frame_bytes
    assert n > 0, f"Empty video {mp4_path}"
    arr = np.frombuffer(raw[: n * frame_bytes], dtype=np.uint8).reshape(n, height, width, 3)
    return arr.copy()


def write_mp4_rgb(frames: np.ndarray, out_mp4: Path, fps: float = 15.75):
    _, h, w, _ = frames.shape
    proc = subprocess.Popen(
        [
            "ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{w}x{h}", "-r", f"{fps:.4f}", "-i", "-", "-an",
            "-c:v", "libx264", "-crf", "17", "-preset", "fast",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_mp4),
        ],
        stdin=subprocess.PIPE,
    )
    for f in frames:
        proc.stdin.write(f.tobytes())
    proc.stdin.close()
    assert proc.wait() == 0, f"ffmpeg failed writing {out_mp4}"


def make_contact_sheet(frames: np.ndarray, indices, out_jpg: Path, cols: int = 4, seam_indices=()):
    n_total = len(frames)
    tiles = []
    for idx in indices:
        idx = min(idx, n_total - 1)
        t_s = idx * 20.0 / max(1, n_total - 1)
        im = Image.fromarray(frames[idx]).resize((448, 256), Image.BILINEAR)
        draw = ImageDraw.Draw(im)
        lbl = f"f={idx:03d} t={t_s:.2f}s"
        if idx in seam_indices:
            lbl += " [SEAM]"
        draw.rectangle([4, 4, 210, 26], fill=(15, 18, 22))
        draw.text((10, 8), lbl, fill=(0, 255, 160) if idx not in seam_indices else (0, 220, 255))
        tiles.append(np.array(im))
    rows = []
    for r in range(0, len(tiles), cols):
        rows.append(np.hstack(tiles[r : r + cols]))
    Image.fromarray(np.vstack(rows)).save(out_jpg, quality=90)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--worker", type=Path, required=True, help="Path to batch_solar_multiscene_b20z.py")
    p.add_argument("--work-dir", type=Path, default=Path("/dev/shm/v2_full_horizon"))
    p.add_argument("--cache-dir", type=Path, default=Path("/mnt/data/omp_v2_cache"))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed1", type=int, default=2001)
    p.add_argument("--seed2", type=int, default=2002)
    args = p.parse_args()

    t0 = time.time()
    in_dir = args.work_dir / "in"
    out_dir = args.work_dir / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Render Chunk 1 (t=0..10s, empty hands -> walk -> left grasp bin rim -> lift & carry)
    j1_path = args.work_dir / "job_chunk1.json"
    j1 = [
        {
            "out_name": "v2_proto01_chunk1",
            "structure": "proto01/structure_chunk1.mp4",
            "first": "proto01/real_ref_f0_clean.png",
            "prompt": "prompt_v2_chunk1.txt",
            "seed": args.seed1,
            "bind_first": False,
        }
    ]
    j1_path.write_text(json.dumps(j1, indent=2) + "\n")
    print(f"=== [STEP 1/3] Running SolarRenderer Chunk 1 on {args.device} ===", flush=True)
    subprocess.run(
        [
            sys.executable, str(args.worker),
            "--jobs-json", str(j1_path),
            "--input-dir", str(in_dir),
            "--scenes-dir", str(in_dir),
            "--cache-dir", str(args.cache_dir),
            "--out-dir", str(out_dir),
            "--device", args.device,
            "--skip-existing",
        ],
        check=True,
    )

    c1_mp4 = out_dir / "solar_v2_proto01_chunk1.mp4"
    r1 = read_all_frames_rgb(c1_mp4)
    c1_last = in_dir / "proto01/chunk1_last.png"
    Image.fromarray(r1[-1]).save(c1_last)
    print(f"[CHAIN] Extracted last frame ({len(r1)-1}/{len(r1)}) -> {c1_last.name}", flush=True)

    # Step 2: Render Chunk 2 (t=10..20s, PIXEL-LOCKED Frame 0 from Chunk 1 last frame!)
    j2_path = args.work_dir / "job_chunk2.json"
    j2 = [
        {
            "out_name": "v2_proto01_chunk2",
            "structure": "proto01/structure_chunk2.mp4",
            "first": "proto01/chunk1_last.png",
            "prompt": "prompt_v2_chunk2.txt",
            "seed": args.seed2,
            "bind_first": True,
        }
    ]
    j2_path.write_text(json.dumps(j2, indent=2) + "\n")
    print(f"=== [STEP 2/3] Running SolarRenderer Chunk 2 (--bind-first) on {args.device} ===", flush=True)
    subprocess.run(
        [
            sys.executable, str(args.worker),
            "--jobs-json", str(j2_path),
            "--input-dir", str(in_dir),
            "--scenes-dir", str(in_dir),
            "--cache-dir", str(args.cache_dir),
            "--out-dir", str(out_dir),
            "--device", args.device,
            "--skip-existing",
        ],
        check=True,
    )

    # Step 3: Stitch Chunk 1 [0..157] + Chunk 2 [1..157] = 315 seamless frames = 20.0s @ 15.75 fps!
    print("=== [STEP 3/3] Stitching seamless 20.0s video + Sim-vs-Solar comparison ===", flush=True)
    c2_mp4 = out_dir / "solar_v2_proto01_chunk2.mp4"
    s1 = read_all_frames_rgb(in_dir / "proto01/structure_chunk1.mp4")
    s2 = read_all_frames_rgb(in_dir / "proto01/structure_chunk2.mp4")
    r2 = read_all_frames_rgb(c2_mp4)

    sim_full = np.concatenate([s1, s2[1:]], axis=0)
    sol_full = np.concatenate([r1, r2[1:]], axis=0)
    n_total = min(len(sim_full), len(sol_full))
    sim_full = sim_full[:n_total]
    sol_full = sol_full[:n_total]

    seam_mae = float(np.abs(r1[-1].astype(np.float32) - r2[0].astype(np.float32)).mean())
    print(f"[SEAM] Chunk1[-1] vs Chunk2[0] MAE = {seam_mae:.2f} / 255 (frames={n_total})", flush=True)

    full_mp4 = out_dir / "solar_full_20s.mp4"
    write_mp4_rgb(sol_full, full_mp4, fps=15.75)

    comp_list = []
    for i in range(n_total):
        t_s = i * 20.0 / max(1, n_total - 1)
        left = np.array(Image.fromarray(sim_full[i]).resize((672, 384), Image.BILINEAR))
        right = np.array(Image.fromarray(sol_full[i]).resize((672, 384), Image.BILINEAR))
        bar_im = Image.new("RGB", (1344, 34), (22, 24, 28))
        dr = ImageDraw.Draw(bar_im)
        dr.text((12, 10), f"Isaac Sim 480Hz Dual-Hand PhysX  |  t={t_s:05.2f}s (f={i:03d}/{n_total-1})", fill=(225, 230, 235))
        tag = "Chunk 1 (0..10s)" if i <= 157 else "Chunk 2 (10..20s, --bind-first)"
        dr.text((684, 10), f"SolarRenderer 4-step  |  {tag}", fill=(130, 240, 180))
        comp_list.append(np.vstack([np.hstack([left, right]), np.array(bar_im)]))
    comp_mp4 = out_dir / "compare_sim_vs_solar_full_20s.mp4"
    write_mp4_rgb(np.asarray(comp_list), comp_mp4, fps=15.75)

    make_contact_sheet(sol_full, [0, 28, 60, 82, 96, 118, 155, 158, 210, 248, 288, 312], out_dir / "qc_solar_overview.jpg")
    make_contact_sheet(
        sol_full,
        [78, 86, 94, 104, 155, 157, 158, 160, 208, 224, 286, 304],
        out_dir / "qc_solar_seam_and_grasps.jpg",
        seam_indices=(157, 158),
    )

    print(
        f"ALL_2CHUNK_DONE in {(time.time()-t0)/60:.1f} min | "
        f"full={full_mp4.stat().st_size/1e6:.2f}MB comp={comp_mp4.stat().st_size/1e6:.2f}MB seam_mae={seam_mae:.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
