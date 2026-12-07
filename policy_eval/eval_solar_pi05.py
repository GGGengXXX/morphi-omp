"""Evaluate real-trained pi0.5 on SolarRenderer-rendered frames vs raw Isaac Sim frames (same state64)."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, "/tmp/omp-mq03-v12/policy_eval")
from policy_server import DEFAULT_CHECKPOINT, Pi05Engine

SIM_DS = Path("/mnt/workspace/zgx/omp/omp-pi05-4/dataset")
GT_NPZ = Path("/mnt/workspace/zgx/omp/omp-pi05-4/actions23/near.npz")
SOLAR_MP4 = Path("/tmp/omp-mq03-v12/solar_inputs/solar_near.mp4")
META_JSON = Path("/tmp/omp-mq03-v12/solar_inputs/meta.json")
OUT_JSON = Path("/tmp/omp-mq03-v12/solar_inputs/solar_pi05_eval.json")


def extract_views(frame_rgb: np.ndarray, boxes: dict) -> dict[str, np.ndarray]:
    out = {}
    for cam, (x, y, w, h) in boxes.items():
        crop = frame_rgb[y : y + h, x : x + w]
        interp = cv2.INTER_AREA if w >= 448 else cv2.INTER_CUBIC
        out[cam] = cv2.resize(crop, (448, 448), interpolation=interp)
    return out


def main():
    meta = json.loads(META_JSON.read_text())
    boxes = meta["boxes"]
    sim_indices = meta["sim_frame_indices"]

    table = pq.read_table(SIM_DS / "data/chunk-000/file-000.parquet")
    ep_idx = table["episode_index"].to_numpy()
    frame_idx = table["frame_index"].to_numpy()
    states = np.stack(table["observation.state"].to_pylist()).astype(np.float32)
    gt_local = np.load(GT_NPZ)["action"]  # [391, 50, 23]

    # Read all frames of solar_near.mp4 and structure_near.mp4
    cap_sol = cv2.VideoCapture(str(SOLAR_MP4))
    sol_frames = []
    while True:
        ok, bgr = cap_sol.read()
        if not ok:
            break
        sol_frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap_sol.release()
    print(f"Loaded {len(sol_frames)} SolarRenderer frames ({sol_frames[0].shape})", flush=True)

    caps_sim = {
        cam: cv2.VideoCapture(str(SIM_DS / f"videos/observation.images.{cam}/chunk-000/file-000.mp4"))
        for cam in ("head", "left", "right")
    }
    engine = Pi05Engine(DEFAULT_CHECKPOINT, device="cuda", disable_crop=True, seed=42)

    # Sample key indices spanning the entire trajectory (0..157 -> sim frames 0..390)
    test_sol_idx = [0, 12, 24, 36, 48, 60, 72, 96, 120, 144]
    results = []
    print("\n=== Pi0.5 Open-Loop Eval: Raw Isaac Sim vs SolarRenderer (same state64) ===", flush=True)
    for si in test_sol_idx:
        if si >= len(sol_frames):
            continue
        fi = int(sim_indices[si])
        row = int(np.where((ep_idx == 0) & (frame_idx == fi))[0][0])
        st = states[row]
        gt = gt_local[fi]

        # Raw Isaac Sim 448x448
        sim_imgs = {}
        for cam, cap in caps_sim.items():
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, bgr = cap.read()
            assert ok
            sim_imgs[cam] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        # SolarRenderer 448x448
        sol_imgs = extract_views(sol_frames[si], boxes)

        _, loc_sim, _ = engine.predict(sim_imgs, st, task="酒店捡垃圾")
        _, loc_sol, _ = engine.predict(sol_imgs, st, task="酒店捡垃圾")

        # Metrics at t+0 and t+1s (step 29)
        sim_r0 = float(np.linalg.norm(loc_sim[0, 11:14] - gt[0, 11:14]) * 100)
        sol_r0 = float(np.linalg.norm(loc_sol[0, 11:14] - gt[0, 11:14]) * 100)
        sim_r29 = float(np.linalg.norm(loc_sim[29, 11:14] - gt[29, 11:14]) * 100)
        sol_r29 = float(np.linalg.norm(loc_sol[29, 11:14] - gt[29, 11:14]) * 100)
        sim_bdx = float(loc_sim[29, 20])
        sol_bdx = float(loc_sol[29, 20])
        gt_bdx = float(gt[29, 20])
        sim_g29 = float(loc_sim[29, 10])
        sol_g29 = float(loc_sol[29, 10])
        gt_g29 = float(gt[29, 10])
        rec = dict(
            sol_idx=si, sim_frame=fi, t_s=round(fi / 30.0, 2),
            sim_r_err0_cm=round(sim_r0, 2), sol_r_err0_cm=round(sol_r0, 2),
            sim_r_err1s_cm=round(sim_r29, 2), sol_r_err1s_cm=round(sol_r29, 2),
            sim_base_dx=round(sim_bdx, 4), sol_base_dx=round(sol_bdx, 4), gt_base_dx=round(gt_bdx, 4),
            sim_rgrip1s=round(sim_g29, 3), sol_rgrip1s=round(sol_g29, 3), gt_rgrip1s=round(gt_g29, 3),
        )
        results.append(rec)
        print(
            f"f={fi:3d} ({fi/30:4.1f}s) | R_err(+1s): sim={sim_r29:5.1f}cm -> solar={sol_r29:5.1f}cm | "
            f"base_dx(+1s): sim={sim_bdx:+.3f} -> solar={sol_bdx:+.3f} (gt={gt_bdx:+.3f}) | "
            f"Rgrip(+1s): sim={sim_g29:.2f} -> solar={sol_g29:.2f} (gt={gt_g29:.2f})",
            flush=True,
        )

    for cap in caps_sim.values():
        cap.release()

    mean_sim_1s = float(np.mean([r["sim_r_err1s_cm"] for r in results]))
    mean_sol_1s = float(np.mean([r["sol_r_err1s_cm"] for r in results]))
    summary = {
        "mean_r_err1s_cm_sim": round(mean_sim_1s, 2),
        "mean_r_err1s_cm_solar": round(mean_sol_1s, 2),
        "frames": results,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nMean R_tcp(+1s) error across {len(results)} frames: Raw Sim = {mean_sim_1s:.2f} cm vs SolarRenderer = {mean_sol_1s:.2f} cm", flush=True)


if __name__ == "__main__":
    main()
