"""Export verified 20.0s full-horizon v2 SolarRenderer episodes (both hands dynamic PhysX!)
to a Morphic π0.5 LeRobot v3 dataset (601 frames @ 30 Hz per episode, 448x448 H.264 3-view).

Key upgrade over v1 export:
  - 20.0s full-horizon timeline (T = np.arange(601) / 30): empty hands -> walk -> left bin pickup -> carry -> right bottle pick & drop!
  - BOTH Left (`l_poses`) AND Right (`r_poses`) gripper slider states come from true 480 Hz PhysX!
"""
import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from scipy.spatial.transform import Rotation, Slerp

from lerobot.processor.chunk_reference_action_processor import (
    head_cam_world_to_camera,
    transform_chunk_reference_actions,
    transform_chunk_reference_state,
)

CAMERAS = ("left", "right", "head")
PANEL_RECTS = {
    "head": (96, 0, 768, 768),
    "left": (864, 0, 384, 384),
    "right": (864, 384, 384, 384),
}
T = np.arange(601) / 30  # 20.0s @ 30 Hz = 601 frames
TASK = "酒店捡垃圾"


def poses(x):
    m = np.broadcast_to(np.eye(4), x.shape[:-1] + (4, 4)).copy()
    m[..., :3, 3] = x[..., :3]
    m[..., :3, :3] = Rotation.from_quat(x[..., 3:].reshape(-1, 4)).as_matrix().reshape(x.shape[:-1] + (3, 3))
    return m


def interpolate_pose(t, m):
    out = np.tile(np.eye(4), (len(T), 1, 1))
    out[:, :3, :3] = Slerp(t, Rotation.from_matrix(m[:, :3, :3]))(T).as_matrix()
    out[:, :3, 3] = np.stack([np.interp(T, t, col) for col in m[:, :3, 3].T], axis=-1)
    return out


def pose9(m):
    return np.concatenate((m[..., :3, 3], m[..., :3, 0], m[..., :3, 1]), axis=-1)


def stats(x):
    return {
        **{
            k: v.tolist()
            for k, v in zip(
                ("min", "max", "mean", "std", "q01", "q10", "q50", "q90", "q99"),
                (x.min(0), x.max(0), x.mean(0), x.std(0), *np.quantile(x, [0.01, 0.10, 0.50, 0.90, 0.99], axis=0)),
            )
        },
        "count": [len(x)],
    }


def write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def unpack_solar_mp4(solar_mp4: Path, out_video_dir: Path, ep: int):
    """Unpack 315-frame 1344x768 SolarRenderer mp4 into 3 synchronized 448x448 @ 30 Hz (601 frames) mp4s."""
    cap = cv2.VideoCapture(str(solar_mp4))
    frames = []
    while True:
        ok, img = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    cap.release()
    n_src = len(frames)
    assert n_src >= 300, f"Unexpected frame count {n_src} in {solar_mp4}"
    h, w, _ = frames[0].shape
    assert (w, h) == (1344, 768), f"Unexpected shape {(w, h)} in {solar_mp4}"

    idxs = np.round(np.linspace(0, n_src - 1, len(T))).astype(int)
    qc = {"src_frames": n_src, "views": {}}

    for view in CAMERAS:
        x0, y0, pw, ph = PANEL_RECTS[view]
        dst = out_video_dir / f"observation.images.{view}" / "chunk-000" / f"file-{ep:03d}.mp4"
        dst.parent.mkdir(parents=True, exist_ok=True)
        proc = subprocess.Popen(
            [
                "ffmpeg", "-loglevel", "error", "-y",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "448x448", "-r", "30", "-i", "-",
                "-an", "-c:v", "libx264", "-threads", "2", "-preset", "fast", "-crf", "16",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst),
            ],
            stdin=subprocess.PIPE,
        )
        means, stds, cache = [], [], {}
        for i in idxs:
            ii = int(i)
            if ii not in cache:
                crop = frames[ii][y0 : y0 + ph, x0 : x0 + pw]
                interp = cv2.INTER_AREA if pw > 448 else cv2.INTER_CUBIC
                cache[ii] = cv2.resize(crop, (448, 448), interpolation=interp)
            rgb = cache[ii]
            means.append(float(rgb.mean()))
            stds.append(float(rgb.std()))
            proc.stdin.write(rgb.tobytes())
        proc.stdin.close()
        assert proc.wait() == 0, f"ffmpeg failed unpacking {solar_mp4} {view}"
        qc["views"][view] = {
            "mean": round(float(np.mean(means)), 2),
            "min_std": round(float(np.min(stds)), 2),
            "size_mb": round(dst.stat().st_size / 1e6, 2),
        }
    return qc


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cases-dir", type=Path, required=True)
    p.add_argument("--solar-dir", type=Path, required=True)
    p.add_argument("--cases-json", type=Path, required=True)
    p.add_argument("--reference-pkg", type=Path, default=Path("/mnt/workspace/zgx/omp/omp-pi05-4"))
    p.add_argument("--package", type=Path, required=True)
    args = p.parse_args()

    cases = json.loads(args.cases_json.read_text())
    assert len(cases) > 0, "Empty cases list"
    ref_ds = args.reference_pkg / "dataset"
    ref = json.loads((ref_ds / "meta/info.json").read_text())
    layout = ref["mobile_manipulation_64_conversion"]
    tool = np.array(layout["T_flange_tcp"])

    root = args.package / "dataset"
    for sub in ["data/chunk-000", "meta/episodes/chunk-000", "videos"]:
        (root / sub).mkdir(parents=True, exist_ok=True)
    (args.package / "actions23").mkdir(parents=True, exist_ok=True)
    (args.package / "verification").mkdir(parents=True, exist_ok=True)

    features = {
        k: ref["features"][k]
        for k in ["observation.state", "action", "timestamp", "episode_index", "frame_index", "task_index", "index", "next.done"]
    }
    for v in CAMERAS:
        features["observation.images." + v] = {
            "dtype": "video",
            "shape": [448, 448, 3],
            "names": ["height", "width", "channels"],
            "info": {
                "video.height": 448,
                "video.width": 448,
                "video.codec": "h264",
                "video.pix_fmt": "yuv420p",
                "video.is_depth_map": False,
                "video.fps": 30,
                "video.channels": 3,
                "has_audio": False,
            },
        }

    episodes, rows, all_states, all_actions = [], [], [], []
    cr_states, cr_actions, unpack_qc, manifest_entries = [], [], [], []
    base = "/World/Robot/root_joint/"

    for ep, name in enumerate(cases):
        case = args.cases_dir / name
        solar_mp4 = args.solar_dir / f"solar_v2_{name}.mp4"
        outcome = json.loads((case / "dual_summary.json").read_text())
        assert outcome.get("passed"), f"{name} did not pass dual-hand physics verification"
        assert solar_mp4.exists(), f"Missing {solar_mp4}"

        plan = np.load(case / "plan_full.npz")
        run = np.load(case / "execution_full.npz")
        t = plan["times"]
        links = [str(x) for x in plan["links"]]
        matrices = plan["link_matrices"]
        joints = [str(x) for x in plan["joint_names"]]

        chassis = interpolate_pose(t, matrices[:, links.index(base + "base_link")])
        ref_from_world = np.linalg.inv(chassis[0])
        chassis = ref_from_world @ chassis
        head = ref_from_world @ interpolate_pose(t, plan["head_camera"] @ np.diag([1, -1, -1, 1]))

        states = np.zeros((len(T), 64), np.float32)
        states[:, 61:] = np.c_[chassis[:, :2, 3], np.arctan2(chassis[:, 1, 0], chassis[:, 0, 0])]
        left_phys = poses(run["l_poses"])
        right_phys = poses(run["r_poses"])
        l_phys_links = [str(x) for x in run["l_links"]]
        r_phys_links = [str(x) for x in run["r_links"]]

        commands = {}
        for offset, side, english, phys_arr, phys_links in [
            (0, "L", "left", left_phys, l_phys_links),
            (26, "R", "right", right_phys, r_phys_links),
        ]:
            flange = matrices[:, links.index(base + side + "gripper_Link")]
            states[:, offset + 1 : offset + 10] = pose9(head)
            tcp = ref_from_world @ interpolate_pose(t, flange) @ tool
            states[:, offset + 10 : offset + 19] = pose9(tcp)
            for j in range(7):
                states[:, offset + 19 + j] = np.interp(T, t, plan["joint_targets"][:, joints.index(f"{side}arm{j+1}_Joint")])
            link_root = f"/World/Robot/Native_{english}/Links/"
            basis = phys_arr[:, phys_links.index(link_root + "base")]
            slider = phys_arr[:, phys_links.index(link_root + "slider")]
            nut = (np.linalg.inv(basis) @ slider)[:, 1, 3]
            states[:, offset] = np.clip(np.interp(T, t, (0.008 - nut) / 0.020), 0, 1)
            commands[offset] = np.clip(np.interp(T, t, plan["joint_targets"][:, joints.index(side + "gripper_Joint")]), 0, 1)

        actions = states[np.minimum(np.arange(len(T)) + 1, len(T) - 1)].copy()
        for dim, cmd in commands.items():
            actions[:, dim] = cmd
        assert np.isfinite(states).all() and np.isfinite(actions).all()
        all_states.append(states)
        all_actions.append(actions)

        st_t = torch.tensor(states, dtype=torch.float32)
        cmd_t = torch.tensor(actions, dtype=torch.float32)
        cam_t = head_cam_world_to_camera(st_t)
        opts = {"tcp_reference_frame": "chunk_start_base_link"}
        cr_states.append(transform_chunk_reference_state(st_t, cam_t, root_state_chunk_reference=True, **opts).numpy())
        grid = torch.arange(len(st_t))[:, None] + torch.arange(50)
        targets = st_t[(grid + 1).clamp(max=len(st_t) - 1)].clone()
        targets[:, :, [0, 26]] = cmd_t[grid.clamp(max=len(st_t) - 1)][:, :, [0, 26]]
        cr_x = transform_chunk_reference_actions(targets, st_t, cam_t, root_actions_chunk_reference=True, **opts)
        cr_actions.append(cr_x[grid + 1 < len(st_t)].numpy())

        tc = np.arange(len(T))
        offsets = np.arange(50)
        idx = tc[:, None] + offsets
        valid = idx + 1 < len(T)
        future = np.minimum(idx + 1, len(T) - 1)
        command = np.minimum(idx, len(T) - 1)
        local = np.linalg.inv(chassis)[:, None]
        xyz = []
        for side in ("L", "R"):
            flange = matrices[:, links.index(base + side + "gripper_Link")]
            tcp = ref_from_world @ interpolate_pose(t, flange) @ tool
            dim = 0 if side == "L" else 26
            xyz.extend((commands[dim][command, None], pose9(local @ tcp[future])))
        rel = local @ chassis[future]
        chunk = np.concatenate((*xyz, rel[..., :2, 3], np.arctan2(rel[..., 1, 0], rel[..., 0, 0])[..., None]), axis=-1).astype(np.float32)
        np.savez_compressed(args.package / "actions23" / f"{name}.npz", action=chunk, valid=valid, time_s=T)

        qc = unpack_solar_mp4(solar_mp4, root / "videos", ep)
        qc["case"] = name
        qc["episode_index"] = ep
        unpack_qc.append(qc)

        table = pa.table(
            {
                "episode_index": np.full(len(T), ep, np.int64),
                "frame_index": tc,
                "timestamp": T.astype(np.float32),
                "task_index": np.zeros(len(T), np.int64),
                "index": ep * len(T) + tc,
                "observation.state": pa.array(states.tolist(), type=pa.list_(pa.float32(), 64)),
                "action": pa.array(actions.tolist(), type=pa.list_(pa.float32(), 64)),
                "next.done": tc == len(T) - 1,
            }
        )
        rows.append(table)
        e = {
            "episode_index": ep,
            "tasks": [TASK],
            "length": len(T),
            "data/chunk_index": 0,
            "data/file_index": 0,
            "dataset_from_index": ep * len(T),
            "dataset_to_index": (ep + 1) * len(T),
            "meta/episodes/chunk_index": 0,
            "meta/episodes/file_index": 0,
        }
        for v in CAMERAS:
            key = f"videos/observation.images.{v}/"
            e.update({key + "chunk_index": 0, key + "file_index": ep, key + "from_timestamp": 0.0, key + "to_timestamp": len(T) / 30})
        episodes.append(e)
        write_json(args.package / "verification" / f"{name}-physics.json", outcome)
        manifest_entries.append({
            "episode_index": ep,
            "name": name,
            "bin_offset": plan["bin_offset"].tolist() if "bin_offset" in plan.files else [0.0, 0.0],
            "bottle_xy": plan["bottle_xy"].tolist() if "bottle_xy" in plan.files else [0.62, -0.28],
            "bottle_yaw": float(plan["bottle_yaw"]) if "bottle_yaw" in plan.files else 0.0,
            "physics": outcome,
        })
        print(f"[EXPORT] ep={ep:02d} {name}: views={qc['views']}", flush=True)

    n_ep = len(cases)
    parquet_path = root / "data/chunk-000/file-000.parquet"
    pq.write_table(pa.concat_tables(rows), parquet_path)
    pq.write_table(pa.Table.from_pylist(episodes), root / "meta/episodes/chunk-000/file-000.parquet")
    pd.DataFrame({"task_index": [0]}, index=pd.Index([TASK], name="task")).to_parquet(root / "meta/tasks.parquet")

    info = {k: ref[k] for k in ["codebase_version", "data_path", "video_path"]}
    info.update(
        robot_type="MZ2501-V1.2",
        fps=30,
        total_tasks=1,
        total_episodes=n_ep,
        total_frames=n_ep * len(T),
        splits={"train": f"0:{n_ep}"},
        features=features,
        chunks_size=1000,
        data_files_size_in_mb=100,
        video_files_size_in_mb=200,
        mobile_manipulation_64_conversion={
            k: layout[k]
            for k in ["tcp_pose_reference_frame", "head_camera_pose_reference_frame", "T_flange_tcp", "head_cam_storage_semantics", "tcp_storage_semantics"]
        },
        omp_renderer="SolarRenderer-4step-H3-Ref2VA-2ChunkSeamless",
        omp_horizon_s=20.0,
    )
    write_json(root / "meta/info.json", info)
    write_json(
        root / "meta/stats.json",
        {"observation.state": stats(np.concatenate(all_states)), "action": stats(np.concatenate(all_actions))},
    )

    cr_results = {}
    for key, r in [("observation.state", cr_states), ("action", cr_actions)]:
        cr_results[key] = stats(np.concatenate(r).astype(np.float64))
    cr_path = root / "meta/chunk_reference.json"
    write_json(cr_path, cr_results)

    ref_cr_meta = ref_ds / "meta/chunk_reference.metadata.json"
    cr_meta = json.loads(ref_cr_meta.read_text()) if ref_cr_meta.exists() else {}
    cr_meta.update(
        dataset_root=str(root),
        quantile_algorithm="numpy exact linear quantile over every valid same-episode step",
        total_episodes=n_ep,
    )
    cr_meta_path = cr_path.with_suffix(".metadata.json")
    write_json(cr_meta_path, cr_meta)

    if (args.reference_pkg / "train_template.json").exists():
        shutil.copy2(args.reference_pkg / "train_template.json", args.package / "train_template.json")

    files = [parquet_path, cr_path, cr_meta_path]
    write_json(
        args.package / "source_hashes.json",
        {str(f.relative_to(args.package)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
    )
    write_json(args.package / "verification/unpack_qc.json", unpack_qc)
    write_json(args.package / "verification/episodes_manifest.json", manifest_entries)
    print(f"EXPORTED {n_ep} full-horizon episodes ({n_ep * len(T)} frames) -> {args.package}", flush=True)


if __name__ == "__main__":
    main()
