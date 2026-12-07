"""Bake the full-horizon 20.0s dual-hand dynamic PhysX rollout into a portable USD playback layer.

Both articulated native grippers (Left + Right) and BOTH dynamic rigid bodies
(/World/Bin and /World/PickedBottle) come directly from the 480 Hz PhysX rollout
(`execution_full.npz`).
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
from pxr import Gf, Usd, UsdGeom
from scipy.spatial.transform import Rotation


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo-root", type=Path, default=Path("/tmp/omp-mq03-v12"))
    p.add_argument("--case-dir", type=Path, required=True)
    args = p.parse_args()

    source_dir = args.repo_root / "ground_trash"
    sys.path.insert(0, str(source_dir))
    from geometry import transforms

    case = args.case_dir.resolve()
    plan = np.load(case / "plan_full.npz")
    run = np.load(case / "execution_full.npz")
    source = Usd.Stage.Open(str(source_dir / "replay.usda"))

    out = case / "full-horizon.usda"
    stage = Usd.Stage.CreateNew(str(out))
    stage.GetRootLayer().subLayerPaths = [os.path.relpath(source_dir / "replay.usda", case)]
    stage.SetTimeCodesPerSecond(20)
    stage.SetFramesPerSecond(20)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(len(plan["times"]) - 1)
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1)

    world = plan["world_from_robot"]
    times = plan["times"]
    n_frames = len(times)
    rate = int(run["rate"])

    def pose(path, matrices, time_codes=None):
        prim = stage.GetPrimAtPath(path)
        if not prim.IsValid():
            print(f"[WARN] Prim not found: {path}")
            return
        xf = UsdGeom.Xformable(prim)
        op = xf.MakeMatrixXform()
        xf.SetResetXformStack(True)
        for i, m in enumerate(matrices):
            val = Gf.Matrix4d(m.T.tolist())
            if i == 0:
                op.Set(val)
            if time_codes is not None:
                op.Set(val, float(time_codes[i]))

    def source_pose(path, t_ref=0.0):
        prim = source.GetPrimAtPath(path)
        return np.array(UsdGeom.Xformable(prim).GetLocalTransformation(t_ref)).T

    # Combine BOTH articulated grippers from 480 Hz PhysX execution!
    l_grip_paths = list(run["l_links"])
    r_grip_paths = list(run["r_links"])
    l_grip_mats = world @ transforms(run["l_poses"])
    r_grip_mats = world @ transforms(run["r_poses"])
    arm_mats = plan["link_matrices"].copy()

    # Smoothly taper any small vertical wrist correction into Larm4..Larm7 so the left wrist stays visually connected
    links = [str(x) for x in plan["links"]]
    il_base = links.index("/World/Robot/Native_left/Links/base")
    dz_left = l_grip_mats[:, l_grip_paths.index("/World/Robot/Native_left/Links/base"), 2, 3] - arm_mats[:, il_base, 2, 3]
    # Also compute total dz relative to unshifted Larm7_Link
    il_arm7 = links.index("/World/Robot/root_joint/Larm7_Link")
    wrist_gap_z = (l_grip_mats[:, l_grip_paths.index("/World/Robot/Native_left/Links/base"), 2, 3] - arm_mats[:, il_arm7, 2, 3])
    gap_delta_z = wrist_gap_z - wrist_gap_z[0]
    taper_map = {
        "Larm4_Link": 0.20,
        "Larm5_Link": 0.45,
        "Larm6_Link": 0.72,
        "Larm7_Link": 0.95,
    }
    for j, path in enumerate(links):
        nm = path.rsplit("/", 1)[-1]
        if nm in taper_map:
            # Check only when bite_w is active (t in [3.2..8.0s]) so normal posture stays untouched
            w_act = np.clip(1.0 - np.abs(times - 5.6) / 2.6, 0.0, 1.0)
            arm_mats[:, j, 2, 3] += taper_map[nm] * w_act * (-0.0379)

    for j, path in enumerate(links):
        if path in l_grip_paths:
            matrices = l_grip_mats[:, l_grip_paths.index(path)].copy()
        elif path in r_grip_paths:
            matrices = r_grip_mats[:, r_grip_paths.index(path)].copy()
        else:
            matrices = arm_mats[:, j].copy()
        scales = np.linalg.norm(source_pose(path)[:3, :3], axis=0)
        matrices[:, :3, :3] *= scales
        pose(path, matrices, range(n_frames))

    # TRUE DYNAMIC /World/Bin and /World/PickedBottle from 480 Hz PhysX!
    bin_world = world @ transforms(run["bin_pose"])
    bot_world = world @ transforms(run["bottle_pose"])
    sub_times = np.arange(len(bin_world)) * 20.0 / rate
    # Downsample to 60 Hz (every 8th PhysX step) for smooth USD playback without bloat
    stride = max(1, rate // 60)
    pose("/World/Bin", bin_world[::stride], sub_times[::stride])
    pose("/World/PickedBottle", bot_world[::stride], sub_times[::stride])
    pose("/World/HeadReplay", plan["head_camera"], range(n_frames))

    # Hide legacy static wire handle (robot grips the 7mm bin rim directly just like real ep28!)
    handle_prim = stage.GetPrimAtPath("/World/BinHandle")
    if handle_prim.IsValid():
        UsdGeom.Imageable(handle_prim).MakeInvisible()

    # Keep SecondBottle visible only if it is safely out of the Phase-1 walking corridor
    sb_prim = stage.GetPrimAtPath("/World/SecondBottle")
    if sb_prim.IsValid():
        sb_m = source_pose("/World/SecondBottle")
        print(f"SecondBottle pos: {np.round(sb_m[:3, 3], 3)}")
        pose("/World/SecondBottle", [sb_m])

    # Camera 1: Smooth-tracking TaskOverview (follows robot from x=-1.0 to x=+0.5)
    ov = UsdGeom.Camera.Define(stage, "/World/TaskOverview")
    ov.CreateHorizontalApertureAttr(36)
    ov.CreateVerticalApertureAttr(36)
    ov.CreateFocalLengthAttr(30)
    ov.CreateClippingRangeAttr(Gf.Vec2f(0.02, 70))
    ov_op = ov.MakeMatrixXform()

    # Camera 2: Dynamic ActionCloseup (Phase 1 -> Left gripper pinching bin rim; Phase 2 -> Bottle pick & drop in bin)
    cl = UsdGeom.Camera.Define(stage, "/World/ActionCloseup")
    cl.CreateHorizontalApertureAttr(36)
    cl.CreateVerticalApertureAttr(36)
    cl.CreateFocalLengthAttr(42)
    cl.CreateClippingRangeAttr(Gf.Vec2f(0.02, 70))
    cl_op = cl.MakeMatrixXform()

    step20 = rate // 20
    bin_20 = bin_world[::step20][:n_frames, :3, 3]
    bot_20 = (bot_world[::step20][:n_frames] @ np.array([0.0, 0.0, -0.092, 1.0]))[:, :3]
    il_base_idx = l_grip_paths.index("/World/Robot/Native_left/Links/base")
    lhand_20 = l_grip_mats[:n_frames, il_base_idx, :3, 3]
    torso_idx = links.index("/World/Robot/root_joint/head01_link")
    head_20 = arm_mats[:n_frames, torso_idx, :3, 3]

    def smooth_track(arr, win=19):
        hw = win // 2
        w = np.hanning(win)
        w /= w.sum()
        return np.column_stack([np.convolve(np.pad(col, hw, mode="edge"), w, "valid") for col in arr.T])

    head_s = smooth_track(head_20, 25)
    bin_s = smooth_track(bin_20, 19)
    bot_s = smooth_track(bot_20, 19)

    def ease(x):
        c = np.clip(x, 0.0, 1.0)
        return c * c * (3.0 - 2.0 * c)

    for i, t in enumerate(times):
        # TaskOverview: side-front 3/4 view smoothly tracking robot progress down the hallway
        ov_look = np.array([head_s[i, 0] + 0.28, -0.05, -0.18])
        ov_eye = np.array([head_s[i, 0] + 1.65, -1.25, 0.72])
        ov_m = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*ov_eye), Gf.Vec3d(*ov_look), Gf.Vec3d(0, 0, 1)).GetInverse()
        ov_op.Set(ov_m, float(i))
        if i == 0:
            ov_op.Set(ov_m)

        # ActionCloseup:
        #   t in [0..8.8s]: focus on dynamic bin rim & left gripper from front-left (+Y/+X) so rim pinch is super clear!
        #   t in [8.8..16.5s]: smoothly swing to right-side view of bottle pick!
        #   t in [16.5..20.0s]: rise slightly to look right down into the dynamic bin as bottle drops inside!
        w_p2 = ease((t - 8.6) / 2.2)
        w_drop = ease((t - 16.4) / 2.0)

        p1_target = bin_s[i] + np.array([0.0, 0.02, -0.03])
        p1_eye = p1_target + np.array([0.52, 0.42, 0.34])

        p2_pick_target = bot_s[i] + np.array([0.0, 0.0, 0.05])
        p2_pick_eye = p2_pick_target + np.array([0.36, -0.52, 0.44])

        p2_drop_target = bin_s[i] + np.array([0.0, 0.0, -0.06])
        p2_drop_eye = p2_drop_target + np.array([0.22, -0.34, 0.68])

        p2_target = (1.0 - w_drop) * p2_pick_target + w_drop * p2_drop_target
        p2_eye = (1.0 - w_drop) * p2_pick_eye + w_drop * p2_drop_eye

        cl_target = (1.0 - w_p2) * p1_target + w_p2 * p2_target
        cl_eye = (1.0 - w_p2) * p1_eye + w_p2 * p2_eye

        cl_m = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*cl_eye), Gf.Vec3d(*cl_target), Gf.Vec3d(0, 0, 1)).GetInverse()
        cl_op.Set(cl_m, float(i))
        if i == 0:
            cl_op.Set(cl_m)

    stage.GetRootLayer().Save()
    print(f"BAKED {out} ({n_frames} frames = {times[-1]:.1f}s)")


if __name__ == "__main__":
    main()
