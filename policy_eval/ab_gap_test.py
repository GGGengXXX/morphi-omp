"""Experiment 1: Controlled Real-vs-Sim visual & prompt A/B test on ground_trash frame 1060..1300."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from scipy.spatial.transform import Rotation

sys.path.insert(0, "/tmp/omp-mq03-v12/policy_eval")
from policy_server import DEFAULT_CHECKPOINT, Pi05Engine


def transforms(x):
    x = np.asarray(x)
    m = np.broadcast_to(np.eye(4), x.shape[:-1] + (4, 4)).copy()
    m[..., :3, :3] = Rotation.from_quat(x[..., 3:7].reshape(-1, 4)).as_matrix().reshape(m[..., :3, :3].shape)
    m[..., :3, 3] = x[..., :3]
    return m


def load_ground_trash_compat(root: Path):
    data = np.load(root / "measured.npz")
    pose = np.load(root / "links.npz")
    body = transforms(pose["poses"])
    odom = transforms(data["odometry"][:, :7])
    delta = np.linalg.inv(odom[0]) @ odom
    yaw = np.arctan2(delta[:, 1, 0], delta[:, 0, 0])
    delta[:, :3, :3] = Rotation.from_euler("z", yaw[:, None]).as_matrix()
    delta[:, 2, 3] = 0
    body = delta[:, None] @ body
    by_path = dict(zip(pose["links"], body.swapaxes(0, 1)))
    return data, by_path

REAL_DS = Path("/mnt/data/cpfs/b5/post_train_data/lijixiang/ground_trash/raw/ground_trash_DC-20260924-004_gen1110_ep28")
SIM_DS = Path("/mnt/workspace/zgx/omp/omp-pi05-4/dataset")
SOURCE = Path("/tmp/omp-mq03-v12/ground_trash")
INFO_JSON = SIM_DS / "meta/info.json"
OUT_DIR = Path("/tmp/omp-mq03-v12/policy_eval/ab_gap")
OUT_DIR.mkdir(parents=True, exist_ok=True)

CROP_BOUNDS = {
    "head": (152, 1048, 512, 1408),
    "left": (230, 1030, 560, 1360),
    "right": (230, 1030, 560, 1360),
}


def pose9(m: np.ndarray) -> np.ndarray:
    return np.concatenate((m[..., :3, 3], m[..., :3, 0], m[..., :3, 1]), axis=-1)


def read_real_views(frame_idx: int) -> dict[str, np.ndarray]:
    out = {}
    for cam in ("head", "left", "right"):
        vp = REAL_DS / f"videos/observation.images.{cam}/chunk-000/file-000.mp4"
        cap = cv2.VideoCapture(str(vp))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, bgr = cap.read()
        cap.release()
        assert ok, f"Failed to read real {cam} frame {frame_idx}"
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        y0, y1, x0, x1 = CROP_BOUNDS[cam]
        crop = rgb[y0:y1, x0:x1]
        out[cam] = cv2.resize(crop, (448, 448), interpolation=cv2.INTER_AREA)
    return out


def read_sim_near_views(sim_frame_idx: int) -> dict[str, np.ndarray]:
    out = {}
    for cam in ("head", "left", "right"):
        vp = SIM_DS / f"videos/observation.images.{cam}/chunk-000/file-000.mp4"
        cap = cv2.VideoCapture(str(vp))
        cap.set(cv2.CAP_PROP_POS_FRAMES, sim_frame_idx)
        ok, bgr = cap.read()
        cap.release()
        assert ok, f"Failed to read sim {cam} frame {sim_frame_idx}"
        out[cam] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return out


def read_rollout_frame0_views(mp4_path: Path) -> dict[str, np.ndarray]:
    cap = cv2.VideoCapture(str(mp4_path))
    ok, bgr = cap.read()
    cap.release()
    assert ok, f"Failed to read {mp4_path}"
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    # 1088x448 layout: head=[:224, 640:864], right=[:224, 864:1088], left=[224:448, 640:864]
    return {
        "head": cv2.resize(rgb[:224, 640:864], (448, 448), interpolation=cv2.INTER_CUBIC),
        "right": cv2.resize(rgb[:224, 864:1088], (448, 448), interpolation=cv2.INTER_CUBIC),
        "left": cv2.resize(rgb[224:448, 640:864], (448, 448), interpolation=cv2.INTER_CUBIC),
    }


def build_real_state64(measured_data, tracks, idx: int, ref_idx: int, T_flange_tcp, T_head_cam_from_head01):
    arm_prefix = "/World/Robot/root_joint/"
    base_path = arm_prefix + "base_link"
    ref_from_world = np.linalg.inv(tracks[base_path][ref_idx])
    names = list(measured_data["names"])
    q_all = measured_data["joints"][idx]
    st = np.zeros(64, dtype=np.float32)
    ch = ref_from_world @ tracks[base_path][idx]
    st[61:64] = [ch[0, 3], ch[1, 3], np.arctan2(ch[1, 0], ch[0, 0])]
    head_cv = tracks[arm_prefix + "head01_link"][idx] @ T_head_cam_from_head01
    h9 = pose9(ref_from_world @ head_cv)
    st[1:10] = h9
    st[27:36] = h9
    l_tcp = ref_from_world @ tracks[arm_prefix + "Lgripper_Link"][idx] @ T_flange_tcp
    r_tcp = ref_from_world @ tracks[arm_prefix + "Rgripper_Link"][idx] @ T_flange_tcp
    st[10:19] = pose9(l_tcp)
    st[36:45] = pose9(r_tcp)
    for k in range(7):
        st[19 + k] = q_all[names.index(f"Larm{k+1}_Joint")]
        st[45 + k] = q_all[names.index(f"Rarm{k+1}_Joint")]
    st[0] = float(np.clip(q_all[names.index("Lgripper_Joint")], 0.0, 1.0)) if "Lgripper_Joint" in names else 0.0
    st[26] = float(np.clip(q_all[names.index("Rgripper_Joint")], 0.0, 1.0)) if "Rgripper_Joint" in names else 1.0
    return st


def main():
    info = json.loads(INFO_JSON.read_text())
    T_flange_tcp = np.asarray(info["mobile_manipulation_64_conversion"]["T_flange_tcp"], dtype=np.float64)
    source_meta = json.loads((SOURCE / "source.json").read_text())
    T_head_cam = np.linalg.inv(np.asarray(source_meta["cameras"]["head"]["T_camera_link"]["T_target_source"], dtype=np.float64))

    measured_data, tracks = load_ground_trash_compat(SOURCE)
    frames = measured_data["frames"]
    ref_idx = int(np.where(frames == 1060)[0][0])

    # Load b2022 reference to see exact training task prompt if stored
    import pyarrow.parquet as pq
    sim_table = pq.read_table(SIM_DS / "data/chunk-000/file-000.parquet")
    sim_states = np.stack(sim_table["observation.state"].to_pylist()).astype(np.float32)

    engine = Pi05Engine(DEFAULT_CHECKPOINT, device="cuda", disable_crop=True, seed=42)

    # ============================================================
    # PART A: Frame 1060 (t=0) camera-swap & prompt ablation
    # ============================================================
    st_1060 = build_real_state64(measured_data, tracks, ref_idx, ref_idx, T_flange_tcp, T_head_cam)
    # Real robot GT delta over +1.0s (frame 1060 -> 1090, idx ref_idx -> ref_idx + 15)
    gt_idx_1s = int(np.where(frames == 1090)[0][0])
    st_1090 = build_real_state64(measured_data, tracks, gt_idx_1s, ref_idx, T_flange_tcp, T_head_cam)
    gt_base_dx_1s = float(st_1090[61] - st_1060[61])
    gt_rtcp_dz_1s = float(st_1090[38] - st_1060[38])

    real_1060 = read_real_views(1060)
    sim_orig_1060 = read_rollout_frame0_views(Path("/tmp/omp-mq03-v12/policy_eval/rollout_original/policy-rollout.mp4"))
    sim_near_1060 = read_sim_near_views(0)

    # Save visual comparison grid: Row 0 = Real 1060, Row 1 = Sim Original 1060, Row 2 = Sim Near 1060
    rows = []
    for label, d in [("REAL f1060", real_1060), ("SIM orig f1060", sim_orig_1060), ("SIM near f1060", sim_near_1060)]:
        row = np.concatenate([d["head"], d["right"], d["left"]], axis=1)
        cv2.putText(row, label, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 230, 50), 2, cv2.LINE_AA)
        rows.append(row)
    grid = np.concatenate(rows, axis=0)
    cv2.imwrite(str(OUT_DIR / "real_vs_sim_f1060.jpg"), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    print(f"\n=== PART A: Frame 1060 (t=0) Camera-Swap & Prompt Ablation ===")
    print(f"Real GT (+1.0s, f1060->f1090): base_dx={gt_base_dx_1s:+.3f}m, R_tcp_dz={gt_rtcp_dz_1s:+.3f}m")
    cases = [
        ("Real H+L+R  | task='酒店捡垃圾'", real_1060, "酒店捡垃圾"),
        ("Real H+L+R  | task=source.json", real_1060, source_meta["task"]),
        ("SimOrig H + Real L+R", {"head": sim_orig_1060["head"], "left": real_1060["left"], "right": real_1060["right"]}, "酒店捡垃圾"),
        ("Real H + SimOrig L+R", {"head": real_1060["head"], "left": sim_orig_1060["left"], "right": sim_orig_1060["right"]}, "酒店捡垃圾"),
        ("Real H+L + SimOrig R", {"head": real_1060["head"], "left": real_1060["left"], "right": sim_orig_1060["right"]}, "酒店捡垃圾"),
        ("SimOrig H+L+R (all sim)", sim_orig_1060, "酒店捡垃圾"),
        ("SimNear H+L+R (all sim)", sim_near_1060, "酒店捡垃圾"),
        ("Real H + SimNear L+R", {"head": real_1060["head"], "left": sim_near_1060["left"], "right": sim_near_1060["right"]}, "酒店捡垃圾"),
    ]
    part_a = []
    for name, imgs, task in cases:
        w, loc, ms = engine.predict(imgs, st_1060, task=task)
        bdx_1s = float(loc[29, 20])
        bdx_end = float(loc[-1, 20])
        rtcp_dz_1s = float(w[29, 13] - st_1060[38])
        rtcp_dz_end = float(w[-1, 13] - st_1060[38])
        rgrip_end = float(w[-1, 10])
        rec = dict(name=name, base_dx_1s=round(bdx_1s, 4), base_dx_1p6s=round(bdx_end, 4),
                   r_dz_1s=round(rtcp_dz_1s, 4), r_dz_1p6s=round(rtcp_dz_end, 4), r_grip_end=round(rgrip_end, 3))
        part_a.append(rec)
        print(f"  {name:30s} | base_dx(+1s)={bdx_1s:+.3f}m (+1.6s)={bdx_end:+.3f}m | R_dz(+1s)={rtcp_dz_1s:+.3f}m (+1.6s)={rtcp_dz_end:+.3f}m | Rgrip_end={rgrip_end:.2f}")

    # ============================================================
    # PART B: Real-video multi-frame trajectory check (f1060..f1300)
    # ============================================================
    print(f"\n=== PART B: Real Images vs GT along the real episode (f1060..f1300) ===")
    part_b = []
    for f in (1060, 1090, 1120, 1150, 1180, 1210, 1240, 1270, 1300):
        idx = int(np.where(frames == f)[0][0])
        idx_1s = min(idx + 15, len(frames) - 1)
        st = build_real_state64(measured_data, tracks, idx, ref_idx, T_flange_tcp, T_head_cam)
        st_next = build_real_state64(measured_data, tracks, idx_1s, ref_idx, T_flange_tcp, T_head_cam)
        imgs = read_real_views(f)
        w, loc, _ = engine.predict(imgs, st, task="酒店捡垃圾")
        # GT base delta in chunk_start_base_link frame
        c0 = tracks["/World/Robot/root_joint/base_link"][idx]
        c1 = tracks["/World/Robot/root_joint/base_link"][idx_1s]
        gt_bdx = float((np.linalg.inv(c0) @ c1)[0, 3])
        gt_rdz = float(st_next[38] - st[38])
        pred_bdx = float(loc[29, 20])
        pred_rdz = float(w[29, 13] - st[38])
        pred_rg0, pred_rg29 = float(w[0, 10]), float(w[29, 10])
        part_b.append(dict(frame=f, gt_base_dx_1s=round(gt_bdx, 3), pred_base_dx_1s=round(pred_bdx, 3),
                           gt_r_dz_1s=round(gt_rdz, 3), pred_r_dz_1s=round(pred_rdz, 3),
                           r_z_cur=round(float(st[38]), 3), pred_rg0=round(pred_rg0, 2), pred_rg29=round(pred_rg29, 2)))
        print(f"  f={f:4d} (z={st[38]:+.3f}m) | base_dx(+1s): pred={pred_bdx:+.3f} vs gt={gt_bdx:+.3f} | "
              f"R_dz(+1s): pred={pred_rdz:+.3f} vs gt={gt_rdz:+.3f} | Rgrip: {pred_rg0:.2f}->{pred_rg29:.2f}")

    (OUT_DIR / "ab_results.json").write_text(json.dumps({"part_a": part_a, "part_b": part_b}, ensure_ascii=False, indent=2) + "\n")
    print("\nSaved", OUT_DIR / "ab_results.json", "and", OUT_DIR / "real_vs_sim_f1060.jpg")


if __name__ == "__main__":
    main()
