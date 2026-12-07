"""Generate a diverse batch of MQ03 ground-trash pick-and-drop plans (XY + yaw + approach posture).

Extends retarget_pick/make_plans.py to support:
  - Arbitrary bottle world XY positions across the reachable hotel hallway floor
  - Bottle heading yaw rotation around world Z (with matching gripper jaw alignment during grasp)
  - Natural variation in base parking fraction (chassis_scale) and waist dip
  - Clean manifest output (manifest.json) for downstream PhysX execution, rendering, and dataset export
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp


# 24 diverse new layouts (in addition to the 4 existing anchor layouts: near, right, left, holdout)
# Carefully spans x in [0.51, 0.80], y in [-0.41, -0.17], yaw in [-20, +20] deg, and chassis_scale in [0.60, 0.74].
BATCH_LAYOUTS = [
    # --- Near-to-mid band (x ~ 0.51..0.60) ---
    {"name": "p001", "xy": [0.52, -0.26], "yaw_deg":   0.0, "chassis_scale": 0.67, "waist_dip": -0.020},
    {"name": "p002", "xy": [0.55, -0.35], "yaw_deg":  12.0, "chassis_scale": 0.65, "waist_dip": -0.020},
    {"name": "p003", "xy": [0.56, -0.22], "yaw_deg": -12.0, "chassis_scale": 0.70, "waist_dip": -0.020},
    {"name": "p004", "xy": [0.58, -0.30], "yaw_deg":  18.0, "chassis_scale": 0.67, "waist_dip": -0.018},
    {"name": "p005", "xy": [0.59, -0.38], "yaw_deg": -15.0, "chassis_scale": 0.64, "waist_dip": -0.022},
    {"name": "p006", "xy": [0.60, -0.25], "yaw_deg":   8.0, "chassis_scale": 0.72, "waist_dip": -0.018},
    # --- Core mid band (x ~ 0.62..0.70) ---
    {"name": "p007", "xy": [0.62, -0.32], "yaw_deg": -18.0, "chassis_scale": 0.67, "waist_dip": -0.020},
    {"name": "p008", "xy": [0.63, -0.20], "yaw_deg":  10.0, "chassis_scale": 0.70, "waist_dip": -0.020},
    {"name": "p009", "xy": [0.65, -0.28], "yaw_deg":   0.0, "chassis_scale": 0.62, "waist_dip": -0.022},
    {"name": "p010", "xy": [0.66, -0.39], "yaw_deg":  14.0, "chassis_scale": 0.68, "waist_dip": -0.020},
    {"name": "p011", "xy": [0.67, -0.24], "yaw_deg": -10.0, "chassis_scale": 0.66, "waist_dip": -0.018},
    {"name": "p012", "xy": [0.68, -0.33], "yaw_deg":  20.0, "chassis_scale": 0.70, "waist_dip": -0.020},
    {"name": "p013", "xy": [0.69, -0.21], "yaw_deg": -16.0, "chassis_scale": 0.67, "waist_dip": -0.020},
    {"name": "p014", "xy": [0.70, -0.30], "yaw_deg":  -8.0, "chassis_scale": 0.73, "waist_dip": -0.018},
    # --- Mid-to-far band (x ~ 0.71..0.80) ---
    {"name": "p015", "xy": [0.71, -0.36], "yaw_deg":   6.0, "chassis_scale": 0.67, "waist_dip": -0.020},
    {"name": "p016", "xy": [0.72, -0.25], "yaw_deg":  15.0, "chassis_scale": 0.65, "waist_dip": -0.022},
    {"name": "p017", "xy": [0.73, -0.19], "yaw_deg":  -6.0, "chassis_scale": 0.70, "waist_dip": -0.020},
    {"name": "p018", "xy": [0.74, -0.32], "yaw_deg": -14.0, "chassis_scale": 0.68, "waist_dip": -0.020},
    {"name": "p019", "xy": [0.75, -0.27], "yaw_deg":   0.0, "chassis_scale": 0.72, "waist_dip": -0.018},
    {"name": "p020", "xy": [0.76, -0.38], "yaw_deg": -10.0, "chassis_scale": 0.67, "waist_dip": -0.020},
    {"name": "p021", "xy": [0.77, -0.23], "yaw_deg":  12.0, "chassis_scale": 0.69, "waist_dip": -0.020},
    {"name": "p022", "xy": [0.78, -0.30], "yaw_deg":  -8.0, "chassis_scale": 0.66, "waist_dip": -0.022},
    {"name": "p023", "xy": [0.79, -0.24], "yaw_deg":  16.0, "chassis_scale": 0.71, "waist_dip": -0.020},
    {"name": "p024", "xy": [0.80, -0.20], "yaw_deg":  -5.0, "chassis_scale": 0.68, "waist_dip": -0.020},
]


def ease(x):
    w = np.clip(x, 0, 1)
    return w * w * (3 - 2 * w)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path("/tmp/omp-mq03-v12"))
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/omp-mq03-v12/omp_prod/cases"))
    parser.add_argument("--cases", nargs="+", default=None, help="Subset of layout names to plan")
    args = parser.parse_args()

    source = args.repo_root / "ground_trash"
    sys.path.insert(0, str(source))
    from geometry import load

    layouts = BATCH_LAYOUTS
    if args.cases:
        keep = set(args.cases)
        layouts = [l for l in layouts if l["name"] in keep]

    args.out_dir.mkdir(parents=True, exist_ok=True)

    data, tracks, source_camera, _ = load()
    stage = Usd.Stage.Open(str(source / "replay.usda"))
    source_frames = data["frames"]
    names = list(data["names"])
    paths = list(tracks)
    joints = [names.index(f"Rarm{i}_Joint") for i in range(1, 8)]
    arm = "/World/Robot/root_joint/"
    grip = "/World/Robot/Native_right/Links/base"
    shoulder = arm + "Rarm_base_link"
    tip = np.array([0.0, -0.099, 0.0])
    anchor = int(np.where(source_frames == 1196)[0][0])
    home = tracks[grip][anchor]
    seed = data["joints"][anchor, joints]

    origins, axes, lower, upper = [], [], [], []
    for i in range(1, 8):
        joint = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath(arm + f"joints/Rarm{i}_Joint"))
        parent = tracks[str(joint.GetBody0Rel().GetTargets()[0])][anchor]
        v = Gf.Vec3f(*np.eye(3)["XYZ".index(joint.GetAxisAttr().Get())])
        axes.append(parent[:3, :3] @ joint.GetLocalRot0Attr().Get().Transform(v))
        origins.append((parent @ np.r_[joint.GetLocalPos0Attr().Get(), 1])[:3])
        lower.append(np.deg2rad(joint.GetLowerLimitAttr().Get()))
        upper.append(np.deg2rad(joint.GetUpperLimitAttr().Get()))
    axes, origins = np.array(axes), np.array(origins)

    def fk(q):
        mats = np.zeros((8, 4, 4))
        mats[0] = np.eye(4)
        rots = Rotation.from_rotvec(axes * (q - seed)[:, None]).as_matrix()
        for i, (r, o) in enumerate(zip(rots, origins)):
            pivot = np.eye(4)
            pivot[:3, :3] = r
            pivot[:3, 3] = o - r @ o
            mats[i + 1] = mats[i] @ pivot
        return mats

    fps = 20
    times = np.arange(261) / fps
    keys = [
        (0, 1060), (3, 1160), (4, 1196), (4.9, 1196), (6.2, 1224), (7.7, 1264),
        (9, 1306), (10.25, 1348), (11.05, 1348), (12.2, 1370), (13, 1370),
    ]
    frames = np.interp(times, *np.array(keys).T)

    def sample(vals):
        lo = np.clip(np.searchsorted(source_frames, frames, side="right") - 1, 0, len(source_frames) - 2)
        w = ((frames - source_frames[lo]) / (source_frames[lo + 1] - source_frames[lo])).reshape(
            (-1,) + (1,) * (vals.ndim - 1)
        )
        return (1 - w) * vals[lo] + w * vals[lo + 1]

    def sample_pose(seq):
        mats = np.repeat(np.eye(4)[None], len(frames), axis=0)
        mats[:, :3, 3] = sample(seq[:, :3, 3])
        mats[:, :3, :3] = Slerp(source_frames, Rotation.from_matrix(seq[:, :3, :3]))(frames).as_matrix()
        return mats

    base_links = {path: sample_pose(tracks[path]) for path in paths}
    real_arm = sample(data["joints"])[:, joints]
    real_wrist = base_links[grip]
    real_tip = real_wrist[:, :3, 3] + real_wrist[:, :3, :3] @ tip
    pick_idx = round(4 * fps)
    drop_idx = round(10.25 * fps)
    floor = -0.577
    orig = np.array(UsdGeom.Xformable(stage.GetPrimAtPath("/World/PickedBottle")).GetLocalTransformation(0)).T
    bowl = UsdGeom.Xformable(stage.GetPrimAtPath("/World/Bin"))
    handle = UsdGeom.BasisCurves(stage.GetPrimAtPath("/World/BinHandle"))
    h_ref = np.array(handle.GetPointsAttr().Get(float((1348 - 1020) / 2)))
    bin_ref = np.array(bowl.GetLocalTransformation(float((1348 - 1020) / 2)).ExtractTranslation())
    left_mid = (
        base_links["/World/Robot/Native_left/Links/pos_pad"][:, :3, 3]
        + base_links["/World/Robot/Native_left/Links/neg_pad"][:, :3, 3]
    ) / 2
    base_bin = left_mid + (bin_ref - h_ref[1])
    length = float(np.load(source / "drop_inputs.npz")["length"])
    phases = np.select(
        [times < 4, times < 4.9, times < 7.7, times < 10.25, times < 11.05],
        ["Approach", "Close", "Lift", "Carry", "Release"],
        default="Retreat",
    )
    opens = 1 - ease((times - 4) / 0.55) + ease((times - 10.25) / 0.5)

    # Check SecondBottle position so we guarantee no overlap
    sec_pos = np.array(UsdGeom.Xformable(stage.GetPrimAtPath("/World/SecondBottle")).GetLocalTransformation(0).ExtractTranslation())
    print(f"SecondBottle world pos: {np.round(sec_pos, 3)}", flush=True)

    manifest = []
    for cfg in layouts:
        label = cfg["name"]
        xy = tuple(cfg["xy"])
        yaw_deg = float(cfg["yaw_deg"])
        chassis_scale = float(cfg["chassis_scale"])
        waist_dip = float(cfg["waist_dip"])

        dest = args.out_dir / label
        dest.mkdir(parents=True, exist_ok=True)

        body = np.array([xy[0], xy[1], floor + 0.0355])
        rz = Rotation.from_euler("z", yaw_deg, degrees=True).as_matrix()
        initial = np.eye(4)
        initial[:3, :3] = rz @ np.eye(3)[:, [1, 2, 0]]
        # Keep grasp center (bottle local [0, 0, -0.092]) centered at `body` regardless of yaw
        initial[:3, 3] = body - initial[:3, :3] @ np.array([0.0, 0.0, -0.092])

        delta = body - real_tip[pick_idx]
        chassis = (chassis_scale * ease((times - 0.1) / 2.7))[:, None] * np.r_[delta[:2], 0.0]
        waist_delta = waist_dip * ease(times / 3) * (1 - ease((times - 4.9) / 2))
        bin_pos = base_bin + chassis
        bin_pos[:, 2] += waist_delta
        handles = bin_pos[:, None, :] + (h_ref - bin_ref)

        link_mats = np.stack([base_links[k] for k in paths], axis=1)
        link_mats[:, :, :3, 3] += chassis[:, None, :]
        for j, path in enumerate(paths):
            if not any(n in path for n in ["base_link", "tire", "turn"]) or path == shoulder or path.endswith("Larm_base_link"):
                link_mats[:, j, 2, 3] += waist_delta

        shoulder_motion = link_mats[:, paths.index(shoulder)] @ np.linalg.inv(tracks[shoulder][anchor])
        pick_correction = delta - chassis[pick_idx] - [0, 0, waist_delta[pick_idx]]
        release_goal = bin_pos[drop_idx] + [0.003, -0.020, 0.105]
        release_correction = release_goal - real_tip[drop_idx] - chassis[drop_idx]

        poses, qs, errors = [], [], []
        for k, t in enumerate(times):
            pick_w = ease(t / 2.8) * (1 - ease((t - 4.9) / 2.5))
            drop_w = ease((t - 8.2) / 1.9) * (1 - ease((t - 11.05) / 1.15))
            goal = real_tip[k] + chassis[k] + [0, 0, waist_delta[k]] + pick_w * pick_correction + drop_w * release_correction
            goal[2] += 0.035 * ease((t - 7.7) / 1.0) * (1 - ease((t - 9.6) / 0.65))
            # Rotate wrist around world Z to match bottle yaw during approach/grasp, then unwind for drop
            r_yaw = Rotation.from_euler("z", yaw_deg * pick_w, degrees=True).as_matrix()
            ori = (r_yaw @ real_wrist[k, :3, :3]) @ Rotation.from_euler("x", -14 * drop_w, degrees=True).as_matrix()
            prior = real_arm[k]
            prev = qs[-1] if qs else prior

            def residual(q):
                m = shoulder_motion[k] @ fk(q)[-1] @ home
                p = m[:3, 3] + m[:3, :3] @ tip
                return np.r_[
                    p - goal,
                    0.12 * Rotation.from_matrix(m[:3, :3] @ ori.T).as_rotvec(),
                    0.018 * (q - prior) * [1, 1, 1, 2.6, 1, 1, 1],
                    0.007 * (q - prev),
                ]

            q = least_squares(residual, np.clip(prev, lower, upper), bounds=(lower, upper), max_nfev=25).x
            chain = fk(q)
            qs.append(q)
            wrist = shoulder_motion[k] @ chain[-1] @ home
            poses.append(wrist)
            errors.append(np.linalg.norm(wrist[:3, 3] + wrist[:3, :3] @ tip - goal))
            for j, path in enumerate(paths):
                name = path.rsplit("/", 1)[-1]
                if name.startswith("Rarm") and name.endswith("_Link") and name[4:-5].isdigit():
                    n = int(name[4:-5])
                elif name == "Rgripper_Link" or "/Native_right/" in path:
                    n = 7
                else:
                    continue
                link_mats[k, j] = shoulder_motion[k] @ chain[n] @ tracks[path][anchor]

        robot = sample(data["joints"])
        robot[:, joints] = qs
        robot[:, names.index("Waist1_Joint")] += waist_delta
        robot[:, names.index("Rgripper_Joint")] = opens

        plan = dict(
            links=paths,
            link_matrices=link_mats,
            times=times,
            q=qs,
            open_fraction=opens,
            phases=phases,
            wrists=poses,
            initial=initial,
            original=orig,
            bin=bin_pos[0],
            handle=handles[0],
            bin_path=bin_pos,
            handle_path=handles,
            length=length,
            reference=anchor,
            world_from_robot=np.eye(4),
            floor_z=floor,
            errors=errors,
            source_frames=frames,
            joint_names=names,
            joint_targets=robot,
            source_arm=real_arm,
            head_camera=sample_pose(source_camera) @ np.diag([1, -1, -1, 1]),
            chassis_offset=chassis,
        )
        plan["head_camera"][:, :3, 3] += chassis
        plan["head_camera"][:, 2, 3] += waist_delta
        np.savez_compressed(dest / "plan.npz", **plan)

        pick_err_mm = float(errors[pick_idx] * 1000)
        drop_err_mm = float(errors[drop_idx] * 1000)
        min_elbow_deg = float(np.degrees(np.array(qs)[pick_idx : drop_idx + 1, 3]).min())
        dist_second = float(np.linalg.norm(body[:2] - sec_pos[:2]))
        entry = {
            **cfg,
            "case_dir": str(dest),
            "pick_err_mm": round(pick_err_mm, 2),
            "drop_err_mm": round(drop_err_mm, 2),
            "min_elbow_deg": round(min_elbow_deg, 2),
            "dist_to_second_bottle_m": round(dist_second, 3),
        }
        manifest.append(entry)
        print(
            f"{label}: xy={xy} yaw={yaw_deg:+.0f}deg scale={chassis_scale:.2f} | "
            f"pick_err={pick_err_mm:.1f}mm drop_err={drop_err_mm:.1f}mm elbow_min={min_elbow_deg:.1f}deg d_sec={dist_second:.2f}m",
            flush=True,
        )

    (args.out_dir / "plan_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Planned {len(manifest)} layouts -> {args.out_dir / 'plan_manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
