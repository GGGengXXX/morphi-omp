"""Full LeRobot v3 media, timestamp, action-chunk, and native pi0.5 dataset loader verification."""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import av
import draccus
import numpy as np
import pyarrow.parquet as pq
import torch

from lerobot.configs.train import TrainPipelineConfig
from lerobot.processor.chunk_reference_action_processor import (
    head_cam_world_to_camera,
    transform_chunk_reference_actions,
)
from lerobot.scripts.lerobot_train import make_dataset


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--package", type=Path, required=True)
    args = p.parse_args()

    root = args.package
    ds = root / "dataset"
    manifest = json.loads((root / "verification/episodes_manifest.json").read_text())
    names = [m["name"] for m in manifest]
    n_ep = len(names)

    # 1. Verify source hashes
    for file, h in json.loads((root / "source_hashes.json").read_text()).items():
        assert hashlib.sha256((root / file).read_bytes()).hexdigest() == h, f"Hash mismatch: {file}"

    # 2. Verify parquet & video streams (exact 391 frames, exact 30 Hz pts, 448x448, non-blank)
    rows = pq.read_table(ds / "data/chunk-000/file-000.parquet")
    assert len(rows) == n_ep * 391, f"Expected {n_ep*391} rows, got {len(rows)}"
    media_report = []
    expected_pts = np.arange(391) / 30

    for ep, name in enumerate(names):
        ep_entry = {"episode_index": ep, "case": name, "videos": {}}
        for view in ("left", "right", "head"):
            vpath = ds / f"videos/observation.images.{view}/chunk-000/file-{ep:03d}.mp4"
            assert vpath.exists(), f"Missing {vpath}"
            with av.open(str(vpath)) as c:
                s = c.streams.video[0]
                frames = list(c.decode(s))
                pts = np.array([float(f.pts * f.time_base) for f in frames])
                assert len(frames) == 391, f"{name}/{view}: {len(frames)} frames"
                assert np.allclose(pts, expected_pts, atol=1e-6), f"{name}/{view}: pts mismatch"
                arr0 = frames[0].to_ndarray(format="rgb24")
                arrM = frames[195].to_ndarray(format="rgb24")
                arrE = frames[390].to_ndarray(format="rgb24")
                assert arr0.shape == (448, 448, 3)
                std_min = min(float(arr0.std()), float(arrM.std()), float(arrE.std()))
                assert std_min > 10.0, f"{name}/{view}: low contrast std={std_min}"
                ep_entry["videos"][view] = {
                    "frames": len(frames),
                    "codec": s.codec_context.name,
                    "sample_min_std": round(std_min, 2),
                }
        media_report.append(ep_entry)

    # 3. Verify native Morphic LeRobot TrainPipelineConfig + make_dataset decoding & exact action parity
    cfg = draccus.parse(TrainPipelineConfig, config_path=str(root / "train_template.json"), args=[])
    cfg.dataset.root = str(ds)
    tmp = tempfile.TemporaryDirectory(prefix="omp-solar-loader-")
    stats_path = ds / "meta/chunk_reference.json"
    meta = json.loads(stats_path.with_suffix(".metadata.json").read_text())
    meta["dataset_root"] = cfg.dataset.root
    cache = Path(tmp.name) / stats_path.name
    cache.write_bytes(stats_path.read_bytes())
    cache.with_suffix(".metadata.json").write_text(json.dumps(meta))
    cfg.dataset.chunk_reference_stats_path = str(cache)

    dataset = make_dataset(cfg)
    assert len(dataset) == n_ep * 391, f"Loader len {len(dataset)} != {n_ep*391}"

    loader_log = []
    max_err_global = 0.0
    for ep, name in enumerate(names):
        stored = np.load(root / "actions23" / f"{name}.npz")
        for frame in (0, 120, 210, 305, 380):
            item = dataset[ep * 391 + frame]
            state = item["observation.state"].unsqueeze(0)
            assert item["task"] == "酒店捡垃圾"
            assert int(item["frame_index"]) == frame and int(item["episode_index"]) == ep
            out = transform_chunk_reference_actions(
                item["action"].unsqueeze(0),
                state,
                head_cam_world_to_camera(state),
                root_actions_chunk_reference=True,
                tcp_reference_frame="chunk_start_base_link",
            )[0, :, cfg.policy.action_feature_indices].numpy()
            valid = stored["valid"][frame]
            diff = float(np.abs(out[valid] - stored["action"][frame, valid]).max())
            assert diff < 3e-5, f"{name} f={frame} diff={diff}"
            assert all(tuple(item["observation.images." + v].shape) == (3, 448, 448) for v in ("left", "right", "head"))
            assert all(torch.isfinite(item["observation.images." + v]).all() for v in ("left", "right", "head"))
            max_err_global = max(max_err_global, diff)
            loader_log.append({"case": name, "frame": frame, "valid_steps": int(valid.sum()), "max_abs_action_error": diff})

    summary = {
        "status": "PASSED",
        "total_episodes": n_ep,
        "total_frames": n_ep * 391,
        "checked_loader_samples": len(loader_log),
        "max_abs_action_error": max_err_global,
        "episodes": names,
    }
    (root / "verification/media_check.json").write_text(json.dumps(media_report, indent=2) + "\n")
    (root / "verification/loader.json").write_text(json.dumps(loader_log, indent=2) + "\n")
    (root / "verification/verify_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
