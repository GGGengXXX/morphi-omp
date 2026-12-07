"""Generate a 28-case full-horizon batch (v001..v028) generalizing JOINTLY over:
  - Trash bin floor location: (bin_dx, bin_dy) in [-0.14..+0.14] x [-0.10..+0.10] m
  - Water bottle floor location & yaw: x in [0.50..0.72], y in [-0.36..-0.14], yaw in [-35..+35] deg

In Phase 1 (0..8.5s), the robot starts from the hallway start line with BOTH hands empty and
smoothly steers to align with the episode's unique floor-resting bin location, pinches the 7mm
bin rim with its articulated left gripper, lifts the dynamic bin, carries it forward through
Bridge (8.5..10.5s), and in Phase 2 (10.5..20.0s) reaches the episode's unique water bottle
pose with 7-DOF right-arm IK and drops it straight into the dynamically held bin.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from pxr import Gf, Usd, UsdPhysics
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp


def ease(x):
    w = np.clip(x, 0.0, 1.0)
    return w * w * (3.0 - 2.0 * w)


def transforms(x):
    x = np.asarray(x)
    m = np.broadcast_to(np.eye(4), x.shape[:-1] + (4, 4)).copy()
    m[..., :3, :3] = Rotation.from_quat(x[..., 3:7].reshape(-1, 4)).as_matrix().reshape(m[..., :3, :3].shape)
    m[..., :3, 3] = x[..., :3]
    return m


def sample_array(src_f, vals, query_f):
    lo = np.clip(np.searchsorted(src_f, query_f, side="right") - 1, 0, len(src_f) - 2)
    w = ((query_f - src_f[lo]) / np.maximum(src_f[lo + 1] - src_f[lo], 1e-9)).reshape(
        (-1,) + (1,) * (vals.ndim - 1)
    )
    return (1.0 - w) * vals[lo] + w * vals[lo + 1]


def sample_pose_seq(src_f, mats, query_f):
    out = np.repeat(np.eye(4)[None], len(query_f), axis=0)
    out[:, :3, 3] = sample_array(src_f, mats[:, :3, 3], query_f)
    out[:, :3, :3] = Slerp(src_f, Rotation.from_matrix(mats[:, :3, :3]))(query_f).as_matrix()
    return out


# 28 stratified diverse cases: (name, bin_dx, bin_dy, bottle_x, bottle_y, bottle_yaw_deg)
CASES_28 = [
    ("v001",  0.00,  0.00, 0.62, -0.28,   0.0),
    ("v002", -0.08,  0.04, 0.56, -0.22, -18.0),
    ("v003",  0.08, -0.04, 0.68, -0.32,  16.0),
    ("v004", -0.10, -0.06, 0.54, -0.30,  22.0),
    ("v005",  0.10,  0.06, 0.66, -0.20, -24.0),
    ("v006", -0.04,  0.08, 0.60, -0.18,  10.0),
    ("v007",  0.04, -0.08, 0.64, -0.34, -12.0),
    ("v008", -0.12,  0.02, 0.52, -0.24,  28.0),
    ("v009",  0.12, -0.02, 0.70, -0.28, -28.0),
    ("v010",  0.00,  0.09, 0.58, -0.16, -15.0),
    ("v011",  0.00, -0.09, 0.62, -0.35,  18.0),
    ("v012", -0.06, -0.04, 0.68, -0.24, -20.0),
    ("v013",  0.06,  0.04, 0.55, -0.32,  25.0),
    ("v014", -0.14, -0.02, 0.64, -0.20,  -8.0),
    ("v015",  0.14,  0.02, 0.58, -0.30,  12.0),
    ("v016", -0.08,  0.08, 0.70, -0.22,  30.0),
    ("v017",  0.08, -0.08, 0.52, -0.28, -30.0),
    ("v018", -0.03, -0.07, 0.66, -0.18,  14.0),
    ("v019",  0.03,  0.07, 0.56, -0.34, -16.0),
    ("v020", -0.11,  0.06, 0.62, -0.22, -26.0),
    ("v021",  0.11, -0.06, 0.60, -0.32,  26.0),
    ("v022", -0.05,  0.02, 0.72, -0.26,  -6.0),
    ("v023",  0.05, -0.02, 0.50, -0.26,   8.0),
    ("v024",  0.00,  0.05, 0.65, -0.26,  34.0),
    ("v025",  0.00, -0.05, 0.57, -0.24, -34.0),
    ("v026", -0.09, -0.08, 0.63, -0.16,  20.0),
    ("v027",  0.09,  0.08, 0.59, -0.36, -22.0),
    ("v028",  0.13, -0.05, 0.67, -0.30,  -4.0),
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo-root", type=Path, default=Path("/tmp/omp-mq03-v12"))
    p.add_argument("--source-dir", type=Path, default=Path("/tmp/omp-mq03-v12/v2_full_horizon/source"))
    p.add_argument("--cases-dir", type=Path, default=Path("/tmp/omp-mq03-v12/v2_full_horizon/cases"))
    args = p.parse_args()
    args.cases_dir.mkdir(parents=True, exist_ok=True)

    d = np.load(args.source_dir / "measured_full.npz")
    lk = np.load(args.source_dir / "links_full.npz")
    meta = json.loads((args.repo_root / "ground_trash/source.json").read_text())
    stage = Usd.Stage.Open(str(args.repo_root / "ground_trash/replay.usda"))
    length = float(np.load(args.repo_root / "ground_trash/drop_inputs.npz")["length"])

    n1 = int(d["n_phase1"])
    frames_all = d["frames"]
    f1 = frames_all[:n1].astype(float)
    f2 = frames_all[n1:].astype(float)
    names = list(d["names"])
    links = list(lk["links"])
    joints_all = d["joints"]
    body_all = transforms(lk["poses"])
    odom_all = transforms(d["odometry"][:, :7])

    # Align Phase 1 end (f=300) cleanly to [-0.55, 0.0] in Phase-2 start frame
    delta_raw = np.linalg.inv(odom_all[n1]) @ odom_all
    yaw_raw = np.arctan2(delta_raw[:, 1, 0], delta_raw[:, 0, 0])
    delta = np.repeat(np.eye(4)[None], len(delta_raw), axis=0)
    delta[:, :3, :3] = Rotation.from_euler("z", yaw_raw[:, None]).as_matrix()
    delta[:, :2, 3] = delta_raw[:, :2, 3]

    p1_end_idx = int(np.where(f1 == 300)[0][0])
    p1_shift_xy = np.array([-0.55, 0.0]) - delta[p1_end_idx, :2, 3]
    delta[:n1, :2, 3] += p1_shift_xy
    p1_yaw_off = yaw_raw[p1_end_idx] - yaw_raw[n1]
    rz_fix = Rotation.from_euler("z", -p1_yaw_off).as_matrix()
    for i in range(n1):
        delta[i, :3, :3] = rz_fix @ delta[i, :3, :3]
        delta[i, :2, 3] = (rz_fix[:2, :2] @ (delta[i, :2, 3] - np.array([-0.55, 0.0]))) + np.array([-0.55, 0.0])

    world_all = delta[:, None] @ body_all
    w1, w2 = world_all[:n1], world_all[n1:]
    j1, j2 = joints_all[:n1], joints_all[n1:]

    fps = 20
    times = np.arange(401) / fps  # 0.0 .. 20.0s
    p1_keys = [
        (0.0, 0), (3.2, 140), (5.0, 214), (5.9, 224), (6.4, 228), (7.7, 276), (8.5, 300),
    ]
    p2_keys = [
        (10.5, 1060), (12.5, 1160), (13.4, 1196), (14.2, 1196), (15.3, 1224),
        (16.4, 1264), (17.4, 1306), (18.2, 1348), (19.0, 1348), (19.7, 1370), (20.0, 1370),
    ]
    t_p1 = times[times <= 8.5]
    t_br = times[(times > 8.5) & (times < 10.5)]
    t_p2 = times[times >= 10.5]
    q_f1 = np.interp(t_p1, *np.array(p1_keys).T)
    q_f2 = np.interp(t_p2, *np.array(p2_keys).T)

    n_links = len(links)
    mats_p1_base = np.stack([sample_pose_seq(f1, w1[:, j], q_f1) for j in range(n_links)], axis=1)
    mats_p2_base = np.stack([sample_pose_seq(f2, w2[:, j], q_f2) for j in range(n_links)], axis=1)
    jts_p1 = sample_array(f1, j1, q_f1)
    jts_p2 = sample_array(f2, j2, q_f2)
    alpha_br = ease((t_br - 8.5) / 2.0)

    # Pre-compute base bridge & right-arm IK model once (shared across all 28 cases!)
    arm_root = "/World/Robot/root_joint/"
    r_shoulder = arm_root + "Rarm_base_link"
    r_joint_idx = [names.index(f"Rarm{i}_Joint") for i in range(1, 8)]
    anchor_p2 = int(np.where(f2 == 1196)[0][0])
    anchor_full = n1 + anchor_p2
    seed_q = joints_all[anchor_full, r_joint_idx]
    ir_base = links.index("/World/Robot/Native_right/Links/base")
    il_base = links.index("/World/Robot/Native_left/Links/base")
    il_pos = links.index("/World/Robot/Native_left/Links/pos_pad")
    il_neg = links.index("/World/Robot/Native_left/Links/neg_pad")
    home_r = world_all[anchor_full, ir_base]
    sh_anchor_inv = np.linalg.inv(world_all[anchor_full, links.index(r_shoulder)])

    origins, axes, lower, upper = [], [], [], []
    for i in range(1, 8):
        jprim = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath(arm_root + f"joints/Rarm{i}_Joint"))
        parent_path = str(jprim.GetBody0Rel().GetTargets()[0])
        parent_m = world_all[anchor_full, links.index(parent_path)]
        v = Gf.Vec3f(*np.eye(3)["XYZ".index(jprim.GetAxisAttr().Get())])
        axes.append(parent_m[:3, :3] @ jprim.GetLocalRot0Attr().Get().Transform(v))
        origins.append((parent_m @ np.r_[jprim.GetLocalPos0Attr().Get(), 1])[:3])
        lower.append(np.deg2rad(jprim.GetLowerLimitAttr().Get()))
        upper.append(np.deg2rad(jprim.GetUpperLimitAttr().Get()))
    axes, origins = np.array(axes), np.array(origins)

    def fk_r(q):
        mats = np.zeros((8, 4, 4))
        mats[0] = np.eye(4)
        rots = Rotation.from_rotvec(axes * (q - seed_q)[:, None]).as_matrix()
        for i, (r, o) in enumerate(zip(rots, origins)):
            piv = np.eye(4)
            piv[:3, :3] = r
            piv[:3, 3] = o - r @ o
            mats[i + 1] = mats[i] @ piv
        return mats

    # Nominal bin grasp geometry (at bin_offset = [0, 0])
    floor_z = -0.577
    rim_z = floor_z + 0.220
    rim_radius = 0.1005
    tip_local = np.array([0.0, -0.099, 0.0])
    bin_grasp_idx = int(round(5.5 * fps))
    open_idx = int(round(5.0 * fps))
    pick_idx = int(round(13.4 * fps))
    drop_idx = int(round(18.2 * fps))

    l_base_g0 = mats_p1_base[bin_grasp_idx, il_base]
    l_tip_g0 = l_base_g0[:3, 3] + l_base_g0[:3, :3] @ tip_local
    pad_vec = mats_p1_base[open_idx, il_pos, :3, 3] - mats_p1_base[open_idx, il_neg, :3, 3]
    pad_xy = pad_vec[:2] / np.linalg.norm(pad_vec[:2])
    inward_xy = -pad_xy if pad_xy[1] > 0 else pad_xy
    dz_bin_grasp = (rim_z - 0.018) - l_tip_g0[2]

    l_open = 1.0 - ease((times - 5.1) / 0.75)
    r_open = np.clip(1.0 - ease((times - 13.4) / 0.55) + ease((times - 18.2) / 0.45), 0.0, 1.0)
    bite_w = ease((times - 3.2) / 1.8) * (1.0 - ease((times - 6.6) / 1.4))
    head_extr = meta["cameras"]["head"]["T_camera_link"]["T_target_source"]
    head_link_i = links.index("/World/Robot/root_joint/head01_link")
    head_inv_diag = np.linalg.inv(head_extr) @ np.diag([1, -1, -1, 1])

    manifest = []
    for name, bdx, bdy, bx, by, byaw in CASES_28:
        cdir = args.cases_dir / name
        cdir.mkdir(parents=True, exist_ok=True)

        # Phase-1 steering: robot starts at hallway start (0 shift at t=0), smoothly steers by
        # (bdx, bdy) before bin grasp (t=4.2s) so left gripper lands dead-center on THAT bin's 7mm rim!
        steer_p1 = ease(t_p1 / 4.2)  # 0 at t=0 -> 1.0 by t=4.2..8.5s
        mats_p1 = mats_p1_base.copy()
        mats_p1[:, :, 0, 3] += steer_p1[:, None] * bdx
        mats_p1[:, :, 1, 3] += steer_p1[:, None] * bdy

        # Smooth Bridge from steered Phase-1 end -> Phase-2 start
        mats_br = np.zeros((len(t_br), n_links, 4, 4))
        for j in range(n_links):
            m_a, m_b = mats_p1[-1, j], mats_p2_base[0, j]
            slerp_j = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([m_a[:3, :3], m_b[:3, :3]])))
            mats_br[:, j, :3, :3] = slerp_j(alpha_br).as_matrix()
            mats_br[:, j, :3, 3] = (1.0 - alpha_br[:, None]) * m_a[:3, 3] + alpha_br[:, None] * m_b[:3, 3]
            mats_br[:, j, 3, 3] = 1.0
        jts_br = (1.0 - alpha_br[:, None]) * jts_p1[-1] + alpha_br[:, None] * jts_p2[0]

        link_mats = np.concatenate([mats_p1, mats_br, mats_p2_base], axis=0)
        robot_joints = np.concatenate([jts_p1, jts_br, jts_p2], axis=0)
        robot_joints[:, names.index("Lgripper_Joint")] = l_open
        robot_joints[:, names.index("Rgripper_Joint")] = r_open

        # Bin resting flat on floor at shifted location (exact rim contact at t=5.5s!)
        bin_xy = l_tip_g0[:2] + inward_xy * rim_radius + np.array([bdx, bdy])
        bin_initial = np.eye(4)
        bin_initial[:3, 3] = [bin_xy[0], bin_xy[1], rim_z]

        l_wrists = link_mats[:, il_base].copy()
        l_wrists[:, 2, 3] += bite_w * dz_bin_grasp

        # Expected hanging bin center at drop (t=18.2s)
        l_tip_drop = l_wrists[drop_idx, :3, 3] + l_wrists[drop_idx, :3, :3] @ tip_local
        expected_bin_hang_drop = np.array([
            l_tip_drop[0] + inward_xy[0] * rim_radius,
            l_tip_drop[1] + inward_xy[1] * rim_radius,
            l_tip_drop[2] + 0.018,
        ])

        # Target bottle resting flat on floor at (bx, by, byaw)
        bottle_body = np.array([bx, by, floor_z + 0.0355])
        rz_b = Rotation.from_euler("z", byaw, degrees=True).as_matrix()
        bottle_initial = np.eye(4)
        bottle_initial[:3, :3] = rz_b @ np.eye(3)[:, [1, 2, 0]]
        bottle_initial[:3, 3] = bottle_body - bottle_initial[:3, :3] @ np.array([0.0, 0.0, -0.092])

        real_r_wrist = link_mats[:, ir_base].copy()
        real_r_tip = real_r_wrist[:, :3, 3] + real_r_wrist[:, :3, :3] @ tip_local
        real_r_arm = robot_joints[:, r_joint_idx].copy()
        pick_corr = bottle_body - real_r_tip[pick_idx]
        release_goal = expected_bin_hang_drop + np.array([0.0, 0.0, 0.115])
        drop_corr = release_goal - real_r_tip[drop_idx]

        r_wrists = real_r_wrist.copy()
        qs_r = real_r_arm.copy()
        for k, t in enumerate(times):
            if t < 10.5:
                continue
            pick_w = ease((t - 10.5) / 2.2) * (1.0 - ease((t - 14.2) / 2.0))
            drop_w = ease((t - 16.4) / 1.7) * (1.0 - ease((t - 19.0) / 0.9))
            goal = real_r_tip[k] + pick_w * pick_corr + drop_w * drop_corr
            goal[2] += 0.040 * ease((t - 16.2) / 0.9) * (1.0 - ease((t - 17.7) / 0.5))
            r_yaw = Rotation.from_euler("z", byaw * pick_w, degrees=True).as_matrix()
            ori = (r_yaw @ real_r_wrist[k, :3, :3]) @ Rotation.from_euler("x", -14.0 * drop_w, degrees=True).as_matrix()
            sh_mot = link_mats[k, links.index(r_shoulder)] @ sh_anchor_inv
            prior = real_r_arm[k]
            prev = qs_r[k - 1]

            def res(q):
                m = sh_mot @ fk_r(q)[-1] @ home_r
                pt = m[:3, 3] + m[:3, :3] @ tip_local
                return np.r_[
                    pt - goal,
                    0.12 * Rotation.from_matrix(m[:3, :3] @ ori.T).as_rotvec(),
                    0.018 * (q - prior) * [1, 1, 1, 2.6, 1, 1, 1],
                    0.007 * (q - prev),
                ]

            q = least_squares(res, np.clip(prev, lower, upper), bounds=(lower, upper), max_nfev=25).x
            chain = fk_r(q)
            qs_r[k] = q
            r_wrists[k] = sh_mot @ chain[-1] @ home_r
            for j, path in enumerate(links):
                nm = path.rsplit("/", 1)[-1]
                if nm.startswith("Rarm") and nm.endswith("_Link") and nm[4:-5].isdigit():
                    n_idx = int(nm[4:-5])
                elif nm == "Rgripper_Link" or "/Native_right/" in path:
                    n_idx = 7
                else:
                    continue
                link_mats[k, j] = sh_mot @ chain[n_idx] @ world_all[anchor_full, j]

        for j, path in enumerate(links):
            if "/Native_left/" in path or path.endswith("Lgripper_Link"):
                link_mats[:, j, 2, 3] += bite_w * dz_bin_grasp

        robot_joints[:, r_joint_idx] = qs_r
        head_cam = link_mats[:, head_link_i] @ head_inv_diag

        np.savez_compressed(
            cdir / "plan_full.npz",
            links=links,
            link_matrices=link_mats,
            times=times,
            l_wrists=l_wrists,
            r_wrists=r_wrists,
            l_open=l_open,
            r_open=r_open,
            bin_initial=bin_initial,
            bottle_initial=bottle_initial,
            length=length,
            floor_z=floor_z,
            joint_names=names,
            joint_targets=robot_joints,
            head_camera=head_cam,
            world_from_robot=np.eye(4),
            bin_offset=np.array([bdx, bdy]),
            bottle_xy=np.array([bx, by]),
            bottle_yaw=float(byaw),
        )
        pick_err = float(np.linalg.norm((r_wrists[pick_idx, :3, 3] + r_wrists[pick_idx, :3, :3] @ tip_local) - bottle_body) * 1000)
        drop_err = float(np.linalg.norm((r_wrists[drop_idx, :3, 3] + r_wrists[drop_idx, :3, :3] @ tip_local) - release_goal) * 1000)
        entry = {
            "name": name,
            "bin_offset": [bdx, bdy],
            "bin_xy": [round(float(bin_xy[0]), 4), round(float(bin_xy[1]), 4)],
            "bottle_xy": [bx, by],
            "bottle_yaw": byaw,
            "pick_err_mm": round(pick_err, 1),
            "drop_err_mm": round(drop_err, 1),
        }
        manifest.append(entry)
        print(f"[PLAN] {name}: bin_off=({bdx:+.2f},{bdy:+.2f}) bot=({bx:.2f},{by:.2f},{byaw:+.0f}d) err=({pick_err:.1f},{drop_err:.1f})mm", flush=True)

    (args.cases_dir / "plan_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"PLANNED {len(manifest)} full-horizon cases -> {args.cases_dir}", flush=True)


if __name__ == "__main__":
    main()
