"""Extract both Phase 1 (empty hands -> left-hand bin pickup, f=0..320) and
Phase 2 (approach -> right-hand bottle pick & drop, f=1060..1380) from real ep28.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

DATA = Path("/mnt/data/cpfs/b5/post_train_data/lijixiang/ground_trash/raw/ground_trash_DC-20260924-004_gen1110_ep28")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path, default=DATA)
    p.add_argument("--out-dir", type=Path, default=Path("/tmp/omp-mq03-v12/v2_full_horizon/source"))
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    info = json.loads((args.dataset / "meta/info.json").read_text())
    ep = pq.read_table(
        next((args.dataset / "meta/episodes").glob("chunk-000/*.parquet")),
        filters=[("episode_index", "=", 0)],
    ).to_pylist()[0]
    data = pq.read_table(
        args.dataset / info["data_path"].format(chunk_index=ep["data/chunk_index"], file_index=ep["data/file_index"]),
        filters=[("episode_index", "=", 0)],
    ).sort_by("frame_index")

    # Phase 1: f=0..320 (stride 2 -> 161 samples); Phase 2: f=1060..1380 (stride 2 -> 161 samples)
    idx1 = np.arange(0, 321, 2)
    idx2 = np.arange(1060, 1381, 2)
    indices = np.concatenate([idx1, idx2])

    def col(key):
        return np.stack(data[key].to_pylist())[indices]

    t = col("timestamp")
    names = info["features"]["observation.state.position"]["names"]
    joints = col("observation.state.position")
    odom = col("observation.odom_vehicle_absolute")
    np.savez_compressed(
        args.out_dir / "measured_full.npz",
        frames=indices,
        n_phase1=len(idx1),
        n_phase2=len(idx2),
        timestamps=t,
        joints=joints,
        names=names,
        odometry=odom,
    )
    print(f"Saved measured_full.npz: total={len(indices)} (P1={len(idx1)}, P2={len(idx2)})", flush=True)
    # Print key landmarks for Phase 1 & Phase 2
    lg_i, rg_i = names.index("Lgripper_Joint"), names.index("Rgripper_Joint")
    print("P1 start odom:", np.round(odom[0], 3), "end odom:", np.round(odom[len(idx1)-1], 3))
    print("P2 start odom:", np.round(odom[len(idx1)], 3), "end odom:", np.round(odom[-1], 3))
    # Find exact frame where Lgrip starts closing and finishes closing
    p1_lg = joints[:len(idx1), lg_i]
    close_start = int(idx1[np.where(p1_lg < 0.95)[0][0]])
    close_end = int(idx1[np.where(p1_lg < 0.05)[0][0]])
    print(f"P1 Lgrip close: start f={close_start} ({close_start/30:.2f}s) -> closed f={close_end} ({close_end/30:.2f}s)")


if __name__ == "__main__":
    main()
