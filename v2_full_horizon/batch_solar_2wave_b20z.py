"""Multi-GPU 2-wave seamless SolarRenderer 4-step batch orchestrator for B20Z.

Wave 1: Render ALL Chunk 1 clips (0..10s, empty hands -> walk -> left grasp bin -> lift & carry)
        in parallel across idle GPUs (each GPU loads encoders + 33B transformer ONCE!).
Chain:  Extract exact final rendered frame (frame 157) of every Chunk 1 clip -> chunk1_last_<case>.png.
Wave 2: Render ALL Chunk 2 clips (10..20s, --bind-first from chunk1_last_<case>.png -> right grasp bottle
        -> lift -> drop in dynamic bin -> retreat) in parallel across the same idle GPUs!
Stitch: Concatenate Chunk 1 [0..157] + Chunk 2 [1..157] = 315 seamless frames (20.0s) per episode,
        record exact seam MAE, and build dense multi-episode QC contact sheets.

Zero OpenCV dependency (pure stdlib + numpy + PIL + ffmpeg).
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def read_all_frames_rgb(mp4_path: Path, width: int = 1344, height: int = 768) -> np.ndarray:
    raw = subprocess.check_output(
        ["ffmpeg", "-loglevel", "error", "-i", str(mp4_path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    )
    fb = width * height * 3
    n = len(raw) // fb
    assert n > 0, f"Empty video {mp4_path}"
    return np.frombuffer(raw[: n * fb], dtype=np.uint8).reshape(n, height, width, 3).copy()


def write_mp4_rgb(frames: np.ndarray, out_mp4: Path, fps: float = 15.75):
    _, h, w, _ = frames.shape
    tmp = out_mp4.with_name(out_mp4.stem + ".tmp.mp4")
    proc = subprocess.Popen(
        [
            "ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{w}x{h}", "-r", f"{fps:.4f}", "-i", "-", "-an",
            "-c:v", "libx264", "-crf", "17", "-preset", "fast",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp),
        ],
        stdin=subprocess.PIPE,
    )
    for f in frames:
        proc.stdin.write(f.tobytes())
    proc.stdin.close()
    assert proc.wait() == 0, f"ffmpeg failed writing {out_mp4}"
    os.replace(tmp, out_mp4)


def run_wave(wave_name: str, gpus: list[str], jobs: list[dict], worker: Path, in_dir: Path, cache_dir: Path, out_dir: Path, work_dir: Path):
    print(f"\n=== [{wave_name}] Dispatching {len(jobs)} clips across GPUs {gpus} ===", flush=True)
    t0 = time.time()
    procs = []
    for gi, g in enumerate(gpus):
        shard = [job for i, job in enumerate(jobs) if i % len(gpus) == gi]
        if not shard:
            continue
        jpath = work_dir / f"{wave_name}_gpu{g}.json"
        jpath.write_text(json.dumps(shard, indent=2) + "\n")
        lpath = work_dir / f"{wave_name}_gpu{g}.log"
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(g)
        env["TMPDIR"] = str(work_dir / "tmp")
        lf = open(lpath, "wb")
        proc = subprocess.Popen(
            [
                sys.executable, str(worker),
                "--jobs-json", str(jpath),
                "--input-dir", str(in_dir),
                "--scenes-dir", str(in_dir),
                "--cache-dir", str(cache_dir),
                "--out-dir", str(out_dir),
                "--device", "cuda:0",
                "--skip-existing",
            ],
            env=env,
            stdout=lf,
            stderr=subprocess.STDOUT,
        )
        procs.append((g, proc, lf, lpath, len(shard)))
        print(f"  -> GPU {g}: {len(shard)} clips (log: {lpath})", flush=True)

    failed = []
    for g, proc, lf, lpath, n_sh in procs:
        rc = proc.wait()
        lf.close()
        tail = "\n".join(lpath.read_text(errors="replace").splitlines()[-5:])
        print(f"  <- GPU {g} exited rc={rc} ({n_sh} clips):\n{tail}", flush=True)
        if rc != 0:
            failed.append(g)
    assert not failed, f"{wave_name} failed on GPUs: {failed}"
    print(f"=== [{wave_name}] ALL {len(jobs)} clips finished in {(time.time()-t0)/60:.1f} min ===", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--worker", type=Path, required=True)
    p.add_argument("--work-dir", type=Path, default=Path("/dev/shm/v2_batch"))
    p.add_argument("--cache-dir", type=Path, default=Path("/mnt/data/omp_v2_batch_cache"))
    p.add_argument("--gpus", default="0,2,3")
    p.add_argument("--cases-json", type=Path, required=True, help="JSON list of case names e.g. ['v001', ...]")
    p.add_argument("--ref-png", default="real_ref_f0_single.png")
    args = p.parse_args()

    t_all = time.time()
    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    cases = json.loads(args.cases_json.read_text())
    in_dir = args.work_dir / "in"
    out_dir = args.work_dir / "out"
    chunks_dir = args.work_dir / "chunks_out"
    for d in (out_dir, chunks_dir, args.work_dir / "tmp", args.cache_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Wave 1: All Chunk 1 clips (empty hands -> bin pickup -> lift & carry)
    jobs_w1 = [
        {
            "out_name": f"{name}_chunk1",
            "structure": f"structure_{name}_chunk1.mp4",
            "first": args.ref_png,
            "prompt": "prompt_v2_chunk1.txt",
            "seed": 3100 + i,
            "bind_first": False,
        }
        for i, name in enumerate(cases)
    ]
    run_wave("wave1_chunk1", gpus, jobs_w1, args.worker, in_dir, args.cache_dir, chunks_dir, args.work_dir)

    # Chain: Extract exact last frame (frame 157) of every Chunk 1 rendered video
    print(f"\n=== [CHAIN] Extracting last frames for {len(cases)} episodes ===", flush=True)
    for name in cases:
        c1_mp4 = chunks_dir / f"solar_{name}_chunk1.mp4"
        c1_last = in_dir / f"chunk1_last_{name}.png"
        if not c1_last.exists():
            r1 = read_all_frames_rgb(c1_mp4)
            Image.fromarray(r1[-1]).save(c1_last)
    print(f"=== [CHAIN] Extracted {len(cases)} chunk1_last PNGs ===", flush=True)

    # Wave 2: All Chunk 2 clips (--bind-first locked to chunk1_last_<name>.png!)
    jobs_w2 = [
        {
            "out_name": f"{name}_chunk2",
            "structure": f"structure_{name}_chunk2.mp4",
            "first": f"chunk1_last_{name}.png",
            "prompt": "prompt_v2_chunk2.txt",
            "seed": 4100 + i,
            "bind_first": True,
        }
        for i, name in enumerate(cases)
    ]
    run_wave("wave2_chunk2", gpus, jobs_w2, args.worker, in_dir, args.cache_dir, chunks_dir, args.work_dir)

    # Stitch all 20.0s seamless videos + seam report + dense QC contact sheets!
    print(f"\n=== [STITCH] Stitching {len(cases)} seamless 20.0s (315f) videos ===", flush=True)
    seam_report = []
    qc_rows_p1, qc_rows_p2 = [], []
    half = (len(cases) + 1) // 2
    key_idxs = [0, 88, 157, 158, 224, 304]  # t=0s empty, 5.6s bin grasp, 10.0s seam1/seam2, 14.3s bottle grasp, 19.4s drop in bin

    for idx, name in enumerate(cases):
        c1_mp4 = chunks_dir / f"solar_{name}_chunk1.mp4"
        c2_mp4 = chunks_dir / f"solar_{name}_chunk2.mp4"
        r1 = read_all_frames_rgb(c1_mp4)
        r2 = read_all_frames_rgb(c2_mp4)
        seam_mae = float(np.abs(r1[-1].astype(np.float32) - r2[0].astype(np.float32)).mean())
        full = np.concatenate([r1, r2[1:]], axis=0)
        full_mp4 = out_dir / f"solar_v2_{name}.mp4"
        write_mp4_rgb(full, full_mp4, fps=15.75)
        seam_report.append({
            "case": name,
            "frames": int(len(full)),
            "seam_mae": round(seam_mae, 2),
            "size_mb": round(full_mp4.stat().st_size / 1e6, 2),
        })
        print(f"  [STITCH] {name}: frames={len(full)} seam_mae={seam_mae:.2f} size={full_mp4.stat().st_size/1e6:.2f}MB", flush=True)

        # Build compact 6-tile row for this episode
        row_tiles = []
        for k in key_idxs:
            k_c = min(k, len(full) - 1)
            im = Image.fromarray(full[k_c]).resize((336, 192), Image.BILINEAR)
            dr = ImageDraw.Draw(im)
            t_s = k_c * 20.0 / max(1, len(full) - 1)
            lbl = f"{name} f={k_c} ({t_s:.1f}s)"
            if k in (157, 158):
                lbl += "*"
            dr.rectangle([2, 2, 196, 18], fill=(16, 18, 22))
            dr.text((5, 4), lbl, fill=(0, 255, 160) if k not in (157, 158) else (0, 220, 255))
            row_tiles.append(np.array(im))
        row_img = np.hstack(row_tiles)
        if idx < half:
            qc_rows_p1.append(row_img)
        else:
            qc_rows_p2.append(row_img)

    if qc_rows_p1:
        Image.fromarray(np.vstack(qc_rows_p1)).save(out_dir / "qc_v2_batch_part1.jpg", quality=88)
    if qc_rows_p2:
        Image.fromarray(np.vstack(qc_rows_p2)).save(out_dir / "qc_v2_batch_part2.jpg", quality=88)
    (out_dir / "batch_seam_report.json").write_text(json.dumps(seam_report, indent=2) + "\n")
    maes = [x["seam_mae"] for x in seam_report]
    print(
        f"ALL_V2_BATCH_SOLAR_DONE ({len(cases)} episodes) in {(time.time()-t_all)/60:.1f} min | "
        f"seam_mae mean={np.mean(maes):.2f} max={np.max(maes):.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
