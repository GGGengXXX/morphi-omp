"""Build a full-horizon 20.0s MQ03 plan:
  Phase 1 (0.0..8.5s):  Both hands empty -> walk to bin on floor -> left hand grasps rim & lifts bin
  Bridge  (8.5..10.5s): Carry bin forward smoothly to bottle approach posture
  Phase 2 (10.5..20.0s): Approach bottle -> right hand grasps bottle -> lift -> carry -> drop in bin -> retreat

Supports independent generalization of (bin_dx, bin_dy) and (bottle_dx, bottle_dy, bottle_yaw).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo-root", type=Path, default=Path("/tmp/omp-mq03-v12"))
    p.add_argument("--source-dir", type=Path, default=Path("/tmp/omp-mq03-v12/v2_full_horizon/source"))
    p.add_argument("--out-dir", type=Path, default=Path("/tmp/omp-mq03-v12/v2_full_horizon/proto01"))
    p.add_argument("--bottle-xy", type=float, nargs=2, default=[0.62, -0.28], help="Target bottle XY in Phase-2 world frame")
    p.add_argument("--bottle-yaw", type=float, default=0.0, help="Target bottle yaw degrees")
    p.add_argument("--bin-offset", type=float, nargs=2, default=[0.0, 0.0], help="Optional XY offset of bin on floor")
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    d = np.load(args.source_dir / "measured_full.npz")
    lk = np.load(args.source_dir / "links_full.npz")
    meta = json.loads((args.repo_root / "ground_trash/source.json").read_text())
    stage = Usd.Stage.Open(str(args.repo_root / "ground_trash/replay.usda"))

    n1 = int(d["n_phase1"])
    frames_all = d["frames"]
    f1 = frames_all[:n1].astype(float)
    f2 = frames_all[n1:].astype(float)
    names = list(d["names"])
    links = list(lk["links"])
    joints_all = d["joints"]
    body_all = transforms(lk["poses"])
    odom_all = transforms(d["odometry"][:, :7])

    # Express ALL poses in Phase-2 start frame (f=1060 = index n1), matching replay.usda room coordinates!
    # Shift Phase-1 XY slightly so end of Phase 1 (f=300) sits cleanly 0.55m behind Phase-2 start (f=1060),
    # giving a crisp natural corridor walk without skipping across the whole room.
    delta_raw = np.linalg.inv(odom_all[n1]) @ odom_all
    yaw_raw = np.arctan2(delta_raw[:, 1, 0], delta_raw[:, 0, 0])
    delta = np.repeat(np.eye(4)[None], len(delta_raw), axis=0)
    delta[:, :3, :3] = Rotation.from_euler("z", yaw_raw[:, None]).as_matrix()
    delta[:, :2, 3] = delta_raw[:, :2, 3]

    # Align Phase 1 end (f=300, index 150) cleanly to [-0.55, 0.0] in Phase-2 start frame (zero Y jump!)
    p1_end_idx = int(np.where(f1 == 300)[0][0])
    p1_shift_xy = np.array([-0.55, 0.0]) - delta[p1_end_idx, :2, 3]
    delta[:n1, :2, 3] += p1_shift_xy
    # Also remove any small yaw jump between Phase 1 and Phase 2 by zeroing Phase 1 yaw offset relative to Phase 2
    p1_yaw_off = yaw_raw[p1_end_idx] - yaw_raw[n1]
    rz_fix = Rotation.from_euler("z", -p1_yaw_off).as_matrix()
    for i in range(n1):
        delta[i, :3, :3] = rz_fix @ delta[i, :3, :3]
        delta[i, :2, 3] = (rz_fix[:2, :2] @ (delta[i, :2, 3] - np.array([-0.55, 0.0]))) + np.array([-0.55, 0.0])

    world_all = delta[:, None] @ body_all
    w1, w2 = world_all[:n1], world_all[n1:]
    j1, j2 = joints_all[:n1], joints_all[n1:]

    # Build 20.0s timeline @ 20 Hz (401 frames):
    #   Phase 1: t in [0.0, 8.5]   (empty hands -> walk to bin -> left grasp rim -> lift bin)
    #   Bridge:  t in (8.5, 10.5)  (smooth carry forward into Phase 2 start)
    #   Phase 2: t in [10.5, 20.0] (approach bottle -> right grasp -> lift -> carry -> drop -> retreat)
    fps = 20
    times = np.arange(401) / fps  # 0.0 .. 20.0s

    p1_keys = [
        (0.0, 0),
        (3.2, 140),
        (5.0, 214),    # Open left gripper straddling bin rim!
        (5.9, 224),    # Close left gripper slowly on rim
        (6.4, 228),    # Firmly clamped
        (7.7, 276),    # Lift bin smoothly off floor
        (8.5, 300),    # Carry posture
    ]
    p2_keys = [
        (10.5, 1060),
        (12.5, 1160),
        (13.4, 1196),  # Open right gripper around lying bottle
        (14.2, 1196),  # Close right gripper slowly on bottle
        (15.3, 1224),  # Lift bottle
        (16.4, 1264),  # High lift
        (17.4, 1306),  # Carry toward bin
        (18.2, 1348),  # Hover over dynamic bin
        (19.0, 1348),  # Open right gripper & drop bottle into bin
        (19.7, 1370),  # Retreat right arm
        (20.0, 1370),  # Hold steady for settle
    ]

    t_p1 = times[times <= 8.5]
    t_br = times[(times > 8.5) & (times < 10.5)]
    t_p2 = times[times >= 10.5]

    q_f1 = np.interp(t_p1, *np.array(p1_keys).T)
    q_f2 = np.interp(t_p2, *np.array(p2_keys).T)

    # Sample links & joints for Phase 1 and Phase 2
    n_links = len(links)
    mats_p1 = np.stack([sample_pose_seq(f1, w1[:, j], q_f1) for j in range(n_links)], axis=1)
    mats_p2 = np.stack([sample_pose_seq(f2, w2[:, j], q_f2) for j in range(n_links)], axis=1)
    jts_p1 = sample_array(f1, j1, q_f1)
    jts_p2 = sample_array(f2, j2, q_f2)

    # Smooth Bridge between last frame of P1 and first frame of P2
    alpha_br = ease((t_br - 8.5) / 2.0)
    mats_br = np.zeros((len(t_br), n_links, 4, 4))
    for j in range(n_links):
        m_a, m_b = mats_p1[-1, j], mats_p2[0, j]
        slerp_j = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([m_a[:3, :3], m_b[:3, :3]])))
        mats_br[:, j, :3, :3] = slerp_j(alpha_br).as_matrix()
        mats_br[:, j, :3, 3] = (1.0 - alpha_br[:, None]) * m_a[:3, 3] + alpha_br[:, None] * m_b[:3, 3]
        mats_br[:, j, 3, 3] = 1.0
    jts_br = (1.0 - alpha_br[:, None]) * jts_p1[-1] + alpha_br[:, None] * jts_p2[0]

    link_mats = np.concatenate([mats_p1, mats_br, mats_p2], axis=0)
    robot_joints = np.concatenate([jts_p1, jts_br, jts_p2], axis=0)

    # Smooth explicit gripper opening schedules (1=open, 0=closed):
    #   Left gripper:  open [0..5.1s], closes [5.1..5.9s], stays firmly closed [5.9..20.0s]
    #   Right gripper: open [0..13.4s], closes [13.4..14.0s], stays closed [14.0..18.2s], opens [18.2..18.7s]
    l_open = 1.0 - ease((times - 5.1) / 0.75)
    r_open = 1.0 - ease((times - 13.4) / 0.55) + ease((times - 18.2) / 0.45)
    r_open = np.clip(r_open, 0.0, 1.0)
    robot_joints[:, names.index("Lgripper_Joint")] = l_open
    robot_joints[:, names.index("Rgripper_Joint")] = r_open

    # Compute EXACT floor-resting initial Bin pose from Left Gripper fingertip at grasp moment (t=5.5s, idx=110)
    floor_z = -0.577
    il_base = links.index("/World/Robot/Native_left/Links/base")
    il_pos = links.index("/World/Robot/Native_left/Links/pos_pad")
    il_neg = links.index("/World/Robot/Native_left/Links/neg_pad")
    ir_base = links.index("/World/Robot/Native_right/Links/base")

    # Fingertip contact point in gripper base frame is [0, -0.099, 0] (verified against R_mid & bottle in make_plans.py!)
    tip_local = np.array([0.0, -0.099, 0.0])
    bin_grasp_idx = int(round(5.5 * fps))
    l_base_g = link_mats[bin_grasp_idx, il_base]
    l_tip_g = l_base_g[:3, 3] + l_base_g[:3, :3] @ tip_local

    # Pad closing vector (pos_pad - neg_pad) at grasp -> bin center lies inward along -Y (towards robot centerline)
    # Check pad direction right before closing (t=5.0s, idx=100) so pads are wide open
    open_idx = int(round(5.0 * fps))
    pad_vec = link_mats[open_idx, il_pos, :3, 3] - link_mats[open_idx, il_neg, :3, 3]
    pad_xy = pad_vec[:2] / np.linalg.norm(pad_vec[:2])
    # Choose direction pointing toward robot center (-Y in world frame since left hand is at +Y side of bin or vice versa!)
    # Check real_ep28_bin_grasp.jpg: left arm approaches the LEFT (+Y) side of the bin, so bin center is in the -Y direction!
    inward_xy = -pad_xy if pad_xy[1] > 0 else pad_xy

    # Place dynamic bin resting flat on floor (bottom=-0.22 -> origin_z = floor_z + 0.22 = -0.357),
    # with its rim (radius 0.1005m) passing RIGHT THROUGH l_tip_g[:2] along the radial inward normal!
    rim_radius = 0.1005
    bin_xy = l_tip_g[:2] + inward_xy * rim_radius + np.array(args.bin_offset)
    bin_initial = np.eye(4)
    bin_initial[:3, 3] = [bin_xy[0], bin_xy[1], floor_z + 0.220]

    # Check how high l_tip_g is relative to bin rim (z = floor_z + 0.220 = -0.357):
    rim_z = floor_z + 0.220
    # Lower the left wrist gently during bin grasp if l_tip_g[2] is above rim_z - 0.015 so pads bite 18mm down onto the rim!
    target_bite_z = rim_z - 0.018
    dz_bin_grasp = target_bite_z - l_tip_g[2]
    print(f"Bin grasp diagnostics: l_tip_g={np.round(l_tip_g,3)}, rim_z={rim_z:.3f}, dz_correction={dz_bin_grasp*1000:+.1f}mm, inward_xy={np.round(inward_xy,3)}", flush=True)

    # Apply smooth vertical grasp alignment to left wrist during [3.5s..7.5s] so pads engage 18mm deep on the bin wall
    l_wrists = link_mats[:, il_base].copy()
    bite_w = ease((times - 3.2) / 1.8) * (1.0 - ease((times - 6.6) / 1.4))
    l_wrists[:, 2, 3] += bite_w * dz_bin_grasp

    # Now compute right-arm retargeting in Phase 2 to grasp target bottle at `args.bottle_xy` and release cleanly over the
    # expected lifted bin center (which moves with `l_wrists` + offset from grasp!)
    # Offset from left wrist at grasp to bin origin:
    l_grasp_pose = l_wrists[bin_grasp_idx]
    bin_in_lwrist = np.linalg.inv(l_grasp_pose) @ bin_initial
    # Expected bin center during Phase 2 drop (t=18.2s, idx=364):
    drop_idx = int(round(18.2 * fps))
    expected_bin_at_drop = (l_wrists[drop_idx] @ bin_in_lwrist)[:3, 3]
    # Because dynamic bin hangs vertically under gravity (pitch=0, roll=0) from the rim contact point l_tip(t):
    l_tip_drop = l_wrists[drop_idx, :3, 3] + l_wrists[drop_idx, :3, :3] @ tip_local
    # Hanging bin origin is horizontally inward from l_tip_drop by rim_radius and vertically aligned at l_tip_drop[2] + 0.018
    expected_bin_hang_drop = np.array([
        l_tip_drop[0] + inward_xy[0] * rim_radius,
        l_tip_drop[1] + inward_xy[1] * rim_radius,
        l_tip_drop[2] + 0.018,
    ])
    print(f"Expected hanging bin center at drop (t=18.2s): {np.round(expected_bin_hang_drop,3)}", flush=True)

    # Right-arm IK for Phase 2 (so right arm cleanly picks bottle at bottle_xy and drops right into expected_bin_hang_drop!)
    arm_root = "/World/Robot/root_joint/"
    r_shoulder = arm_root + "Rarm_base_link"
    r_joint_idx = [names.index(f"Rarm{i}_Joint") for i in range(1, 8)]
    anchor_p2 = int(np.where(f2 == 1196)[0][0])
    # Reference transforms in Phase-2 frame at anchor f=1196 (matching replay.usda joint axes!)
    anchor_full = n1 + anchor_p2
    seed_q = joints_all[anchor_full, r_joint_idx]
    home_r = world_all[anchor_full, ir_base]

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

    # Target bottle lying flat on floor
    bottle_body = np.array([args.bottle_xy[0], args.bottle_xy[1], floor_z + 0.0355])
    rz_b = Rotation.from_euler("z", args.bottle_yaw, degrees=True).as_matrix()
    bottle_initial = np.eye(4)
    bottle_initial[:3, :3] = rz_b @ np.eye(3)[:, [1, 2, 0]]
    bottle_initial[:3, 3] = bottle_body - bottle_initial[:3, :3] @ np.array([0.0, 0.0, -0.092])

    pick_idx = int(round(13.4 * fps))
    real_r_wrist = link_mats[:, ir_base].copy()
    real_r_tip = real_r_wrist[:, :3, 3] + real_r_wrist[:, :3, :3] @ tip_local
    real_r_arm = robot_joints[:, r_joint_idx].copy()

    pick_corr = bottle_body - real_r_tip[pick_idx]
    release_goal = expected_bin_hang_drop + np.array([0.0, 0.0, 0.115])
    drop_corr = release_goal - real_r_tip[drop_idx]

    sh_anchor_inv = np.linalg.inv(world_all[anchor_full, links.index(r_shoulder)])
    r_wrists = real_r_wrist.copy()
    qs_r = real_r_arm.copy()
    for k, t in enumerate(times):
        if t < 10.5:
            continue
        pick_w = ease((t - 10.5) / 2.2) * (1.0 - ease((t - 14.2) / 2.0))
        drop_w = ease((t - 16.4) / 1.7) * (1.0 - ease((t - 19.0) / 0.9))
        goal = real_r_tip[k] + pick_w * pick_corr + drop_w * drop_corr
        goal[2] += 0.040 * ease((t - 16.2) / 0.9) * (1.0 - ease((t - 17.7) / 0.5))
        r_yaw = Rotation.from_euler("z", args.bottle_yaw * pick_w, degrees=True).as_matrix()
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

    # Also shift left-arm visual links smoothly by bite_w * dz_bin_grasp during bin grasp so visuals match l_wrists
    for j, path in enumerate(links):
        if "/Native_left/" in path or path.endswith("Lgripper_Link"):
            link_mats[:, j, 2, 3] += bite_w * dz_bin_grasp

    robot_joints[:, r_joint_idx] = qs_r

    # Head camera trajectory (USD convention)
    head_extr = meta["cameras"]["head"]["T_camera_link"]["T_target_source"]
    head_link_i = links.index("/World/Robot/root_joint/head01_link")
    head_cam = link_mats[:, head_link_i] @ np.linalg.inv(head_extr) @ np.diag([1, -1, -1, 1])

    length = float(np.load(args.repo_root / "ground_trash/drop_inputs.npz")["length"])
    np.savez_compressed(
        args.out_dir / "plan_full.npz",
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
    )
    pick_err = np.linalg.norm((r_wrists[pick_idx, :3, 3] + r_wrists[pick_idx, :3, :3] @ tip_local) - bottle_body) * 1000
    drop_err = np.linalg.norm((r_wrists[drop_idx, :3, 3] + r_wrists[drop_idx, :3, :3] @ tip_local) - release_goal) * 1000
    print(f"SAVED plan_full.npz (401f = 20.0s): bin_init={np.round(bin_initial[:3,3],3)} bottle_init={np.round(bottle_body,3)} pick_err={pick_err:.1f}mm drop_err={drop_err:.1f}mm", flush=True)


if __name__ == "__main__":
    main()
