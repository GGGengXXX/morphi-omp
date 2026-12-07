"""Run 480 Hz DUAL-HAND DYNAMIC PhysX execution across all planned v2_full_horizon cases
in a SINGLE Isaac Sim 5.1 session.
"""
import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation, Slerp
from isaacsim import SimulationApp


def run_one_case(app, repo_root: Path, case_dir: Path, drop_mod, geom_mod):
    from isaacsim.core.api import SimulationContext
    from isaacsim.core.prims import Articulation
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdShade
    import omni.usd

    SIDES = drop_mod.SIDES
    RATE = drop_mod.RATE
    bottle_profiles = drop_mod.bottle_profiles
    ring_points = drop_mod.ring_points
    transforms = geom_mod.transforms

    t0 = time.time()
    SimulationContext.clear_instance()
    ctx = omni.usd.get_context()
    assert ctx.open_stage(str(repo_root / "assets/morphic-v1.2-native-gripper/preview.usda"))
    app.update()
    stage = ctx.get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())

    physics = PhysxSchema.PhysxSceneAPI(stage.GetPrimAtPath("/World/PhysicsScene"))
    physics.CreateEnableCCDAttr(True)
    physics.CreateTimeStepsPerSecondAttr(RATE)

    plan = np.load(case_dir / "plan_full.npz")
    times = plan["times"]
    l_wrists = plan["l_wrists"]
    r_wrists = plan["r_wrists"]
    l_open = plan["l_open"]
    r_open = plan["r_open"]
    bin_initial = plan["bin_initial"]
    bottle_initial = plan["bottle_initial"]
    length = float(plan["length"])

    bin_mat = UsdShade.Material.Define(stage, "/World/BinMaterial")
    bc = UsdPhysics.MaterialAPI.Apply(bin_mat.GetPrim())
    bc.CreateStaticFrictionAttr(1.45)
    bc.CreateDynamicFrictionAttr(1.15)
    bc.CreateRestitutionAttr(0.02)

    bot_mat = UsdShade.Material.Define(stage, "/World/BottleMaterial")
    mc = UsdPhysics.MaterialAPI.Apply(bot_mat.GetPrim())
    mc.CreateStaticFrictionAttr(0.75)
    mc.CreateDynamicFrictionAttr(0.58)
    mc.CreateRestitutionAttr(0.03)

    def convex(path, points, mat):
        points = np.unique(points, axis=0)
        hull = ConvexHull(points)
        mesh = UsdGeom.Mesh.Define(stage, path)
        faces = hull.simplices.copy()
        for i, tri in enumerate(faces):
            a, b, c = points[tri]
            if np.dot(np.cross(b - a, c - a), hull.equations[i, :3]) < 0:
                faces[i] = tri[::-1]
        mesh.CreatePointsAttr(points.astype(np.float32))
        mesh.CreateFaceVertexCountsAttr([3] * len(faces))
        mesh.CreateFaceVertexIndicesAttr(faces.flatten().astype(np.int32))
        mesh.CreateSubdivisionSchemeAttr("none")
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
        PhysxSchema.PhysxConvexHullCollisionAPI.Apply(mesh.GetPrim()).CreateHullVertexLimitAttr(255)
        col = PhysxSchema.PhysxCollisionAPI.Apply(mesh.GetPrim())
        col.CreateContactOffsetAttr(0.0015)
        col.CreateRestOffsetAttr(0.0003)
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat, materialPurpose="physics")

    def xform(path, pose):
        xf = UsdGeom.Xform.Define(stage, path)
        xf.AddTransformOp().Set(Gf.Matrix4d(pose.T.tolist()))
        return xf.GetPrim()

    # Dynamic /World/Bin
    bin_prim = xform("/World/Bin", bin_initial)
    UsdPhysics.RigidBodyAPI.Apply(bin_prim)
    bpx = PhysxSchema.PhysxRigidBodyAPI.Apply(bin_prim)
    bpx.CreateEnableCCDAttr(True)
    bpx.CreateSolverPositionIterationCountAttr(64)
    bpx.CreateSolverVelocityIterationCountAttr(16)
    bpx.CreateLinearDampingAttr(1.0)
    bpx.CreateAngularDampingAttr(2.5)
    PhysxSchema.PhysxContactReportAPI.Apply(bin_prim).CreateThresholdAttr(0)

    ring = np.arange(SIDES) * 2 * np.pi / SIDES
    wall_prof = [
        (0.084, -0.220),
        (0.105, -0.009),
        (0.108, -0.006),
        (0.108,  0.000),
        (0.097,  0.000),
        (0.077, -0.205),
    ]
    for i in range(SIDES):
        convex(f"/World/Bin/Wall{i}", ring_points(wall_prof, ring[[i, (i + 1) % SIDES]]), bin_mat)
    convex("/World/Bin/Floor", ring_points([(0.084, -0.220), (0.080, -0.205)], ring), bin_mat)

    bmass = UsdPhysics.MassAPI.Apply(bin_prim)
    bmass.CreateMassAttr(0.16)
    bmass.CreateCenterOfMassAttr(Gf.Vec3f(0.0, 0.0, -0.155))
    bmass.CreateDiagonalInertiaAttr(Gf.Vec3f(0.0018, 0.0018, 0.0014))

    # Dynamic /World/Bottle
    bot_prim = xform("/World/Bottle", bottle_initial)
    UsdPhysics.RigidBodyAPI.Apply(bot_prim)
    px = PhysxSchema.PhysxRigidBodyAPI.Apply(bot_prim)
    px.CreateEnableCCDAttr(True)
    px.CreateSolverPositionIterationCountAttr(64)
    px.CreateSolverVelocityIterationCountAttr(12)
    PhysxSchema.PhysxContactReportAPI.Apply(bot_prim).CreateThresholdAttr(0)
    profile = [(r / np.cos(np.pi / 32), z) for part in bottle_profiles(length).values() for r, z in part]
    convex("/World/Bottle/Hull", ring_points(profile, np.arange(32) * 2 * np.pi / 32), bot_mat)
    mass = UsdPhysics.MassAPI.Apply(bot_prim)
    mass.CreateMassAttr(0.03)
    mass.CreateCenterOfMassAttr(Gf.Vec3f(0, 0, -length * 0.53))
    ixy = 0.03 * (3 * 0.034**2 + length**2) / 12
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(ixy, ixy, 0.015 * 0.034**2))

    # Both Articulated Native Grippers
    stage.GetPrimAtPath("/World/Robot").SetActive(False)
    grip_dir = repo_root / "assets/morphic-v1.2-native-gripper/inputs/gripper"

    def spawn_gripper(side_tag: str, usd_name: str, pose0: np.ndarray):
        mount = xform(f"/World/{side_tag}Mount", pose0)
        UsdPhysics.RigidBodyAPI.Apply(mount).CreateKinematicEnabledAttr(True)
        grip = xform(f"/World/{side_tag}Gripper", pose0)
        grip.GetReferences().AddReference(str(grip_dir / usd_name))
        j = UsdPhysics.FixedJoint.Define(stage, f"/World/{side_tag}WristMount")
        j.CreateBody0Rel().SetTargets([f"/World/{side_tag}Mount"])
        j.CreateBody1Rel().SetTargets([f"/World/{side_tag}Gripper/Links/base"])
        j.CreateExcludeFromArticulationAttr(True)

    spawn_gripper("Left", "NativeGripper0916.usda", l_wrists[0])
    spawn_gripper("Right", "NativeGripper0916Right.usda", r_wrists[0])

    floor = PhysxSchema.PhysxCollisionAPI.Apply(stage.GetPrimAtPath("/World/Floor"))
    floor.CreateContactOffsetAttr(0.0015)
    floor.CreateRestOffsetAttr(0.0001)

    sim = SimulationContext(
        physics_dt=1 / RATE, rendering_dt=1 / 20, stage_units_in_meters=1,
        physics_prim_path="/World/PhysicsScene", backend="numpy",
    )
    sim.initialize_physics()
    sim.play()

    l_rig = Articulation("/World/LeftGripper/Links/base")
    r_rig = Articulation("/World/RightGripper/Links/base")
    l_rig.initialize()
    r_rig.initialize()
    l_view, r_view = l_rig._physics_view, r_rig._physics_view

    l_screw_idx = np.array([next(i for i, p in enumerate(l_view.dof_paths[0]) if p.endswith("/screw"))])
    r_screw_idx = np.array([next(i for i, p in enumerate(r_view.dof_paths[0]) if p.endswith("/screw"))])
    l_links = [p.replace("/World/LeftGripper", "/World/Robot/Native_left") for p in l_view.link_paths[0]]
    r_links = [p.replace("/World/RightGripper", "/World/Robot/Native_right") for p in r_view.link_paths[0]]

    bin_view = sim.physics_sim_view.create_rigid_body_view("/World/Bin")
    bot_view = sim.physics_sim_view.create_rigid_body_view("/World/Bottle")
    lm_view = sim.physics_sim_view.create_rigid_body_view("/World/LeftMount")
    rm_view = sim.physics_sim_view.create_rigid_body_view("/World/RightMount")
    one = np.array([0], dtype=np.int32)

    l_pairs = [sim.physics_sim_view.create_rigid_contact_view(f"/World/LeftGripper/Links/{s}_pad", ["/World/Bin"]) for s in ("pos", "neg")]
    r_pairs = [sim.physics_sim_view.create_rigid_contact_view(f"/World/RightGripper/Links/{s}_pad", ["/World/Bottle"]) for s in ("pos", "neg")]

    final = int(round(times[-1] * RATE))
    l_quats = Slerp(times, Rotation.from_matrix(l_wrists[:, :3, :3]))(np.arange(final + 1) / RATE).as_quat()
    r_quats = Slerp(times, Rotation.from_matrix(r_wrists[:, :3, :3]))(np.arange(final + 1) / RATE).as_quat()

    l_traj, r_traj = [], []
    bin_trace, bin_vels, l_forces = [], [], []
    bot_trace, bot_vels, r_forces = [], [], []

    for step in range(-2 * RATE, final + 1):
        if step == -RATE // 4:
            sb = bot_view.get_transforms().copy()
            grasp = (transforms(sb[0]) @ np.array([0, 0, -0.092, 1]))[:3]
            des = (bottle_initial @ np.array([0, 0, -0.092, 1]))[:3]
            sb[0, :2] += des[:2] - grasp[:2]
            bot_view.set_transforms(sb, one)
            bot_view.set_velocities(np.zeros((1, 6), np.float32), one)
            sbin = bin_view.get_transforms().copy()
            sbin[0, :2] = bin_initial[:2, 3]
            bin_view.set_transforms(sbin, one)
            bin_view.set_velocities(np.zeros((1, 6), np.float32), one)

        s_clamped = max(step, 0)
        u = s_clamped * 20 / RATE
        i = min(int(u), len(times) - 2)
        w = u - i

        lp = (1 - w) * l_wrists[i, :3, 3] + w * l_wrists[i + 1, :3, 3]
        rp = (1 - w) * r_wrists[i, :3, 3] + w * r_wrists[i + 1, :3, 3]
        lm_view.set_kinematic_targets(np.array([[*lp, *l_quats[s_clamped]]], dtype=np.float32), one)
        rm_view.set_kinematic_targets(np.array([[*rp, *r_quats[s_clamped]]], dtype=np.float32), one)

        lo = (1 - w) * l_open[i] + w * l_open[i + 1]
        ro = (1 - w) * r_open[i] + w * r_open[i + 1]
        l_rig.set_joint_position_targets(np.array([[-2 * np.pi / 3 + lo * 5 * np.pi / 3]], np.float32), joint_indices=l_screw_idx)
        r_rig.set_joint_position_targets(np.array([[-2 * np.pi / 3 + ro * 5 * np.pi / 3]], np.float32), joint_indices=r_screw_idx)

        sim.step(render=False)
        if step < 0:
            continue

        bin_trace.append(bin_view.get_transforms()[0].copy())
        bin_vels.append(bin_view.get_velocities()[0].copy())
        bot_trace.append(bot_view.get_transforms()[0].copy())
        bot_vels.append(bot_view.get_velocities()[0].copy())
        l_forces.append([float(np.linalg.norm(pr.get_contact_force_matrix(dt=1 / RATE))) for pr in l_pairs])
        r_forces.append([float(np.linalg.norm(pr.get_contact_force_matrix(dt=1 / RATE))) for pr in r_pairs])

        if step % (RATE // 20) == 0:
            l_traj.append(l_view.get_link_transforms()[0].copy())
            r_traj.append(r_view.get_link_transforms()[0].copy())

    sim.stop()

    bin_arr = np.asarray(bin_trace)
    bot_arr = np.asarray(bot_trace)
    lf_arr = np.asarray(l_forces)
    rf_arr = np.asarray(r_forces)

    bin_lift_cm = float((bin_arr[-1, 2] - bin_arr[0, 2]) * 100)
    bin_max_lift_cm = float((bin_arr[:, 2].max() - bin_arr[0, 2]) * 100)
    bot_max_lift_cm = float((bot_arr[:, 2].max() - bot_arr[0, 2]) * 100)

    m_bin_end = transforms(bin_arr[-1])
    m_bot_end = transforms(bot_arr[-1])
    bot_com_world = (m_bot_end @ np.array([0.0, 0.0, -length * 0.5, 1.0]))[:3]
    bot_in_bin = (np.linalg.inv(m_bin_end) @ np.r_[bot_com_world, 1.0])[:3]
    bot_rad_in_bin = float(np.linalg.norm(bot_in_bin[:2]))
    in_bin = bool(bot_rad_in_bin < 0.088 and -0.22 <= bot_in_bin[2] <= 0.02)

    l_hold = (np.arange(len(lf_arr)) / RATE) >= 6.5
    r_hold = ((np.arange(len(rf_arr)) / RATE) >= 14.5) & ((np.arange(len(rf_arr)) / RATE) <= 18.0)
    l_bilat = float(np.all(lf_arr[l_hold] > 0.05, axis=1).mean())
    r_bilat = float(np.all(rf_arr[r_hold] > 0.03, axis=1).mean())

    passed = bool(bin_lift_cm > 15.0 and l_bilat > 0.90 and bot_max_lift_cm > 35.0 and r_bilat > 0.90 and in_bin)
    summary = {
        "case": case_dir.name,
        "elapsed_s": round(time.time() - t0, 1),
        "bin_final_lift_cm": round(bin_lift_cm, 2),
        "bin_max_lift_cm": round(bin_max_lift_cm, 2),
        "left_bin_bilateral_contact_frac": round(l_bilat, 4),
        "bottle_max_lift_cm": round(bot_max_lift_cm, 2),
        "right_bottle_bilateral_contact_frac": round(r_bilat, 4),
        "final_bottle_in_bin_local_m": [round(float(v), 4) for v in bot_in_bin],
        "final_bottle_radial_cm": round(bot_rad_in_bin * 100, 2),
        "bottle_inside_dynamic_bin": in_bin,
        "passed": passed,
    }
    np.savez_compressed(
        case_dir / "execution_full.npz",
        l_links=l_links, l_poses=l_traj,
        r_links=r_links, r_poses=r_traj,
        bin_pose=bin_arr, bin_velocity=np.asarray(bin_vels), left_pad_forces=lf_arr,
        bottle_pose=bot_arr, bottle_velocity=np.asarray(bot_vels), right_pad_forces=rf_arr,
        rate=RATE,
    )
    (case_dir / "dual_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--experience", required=True)
    p.add_argument("--repo-root", type=Path, default=Path("/tmp/omp-mq03-v12"))
    p.add_argument("--cases-dir", type=Path, required=True)
    p.add_argument("--skip-existing", action="store_true")
    args = p.parse_args()

    sys.path.insert(0, str(args.repo_root / "ground_trash"))
    import drop_geometry as drop_mod
    import geometry as geom_mod

    app = SimulationApp({"headless": True, "multi_gpu": False}, experience=args.experience)
    try:
        manifest = json.loads((args.cases_dir / "plan_manifest.json").read_text())
        results = []
        n_pass = 0
        t_all = time.time()
        for item in manifest:
            name = item["name"]
            cdir = args.cases_dir / name
            sfile = cdir / "dual_summary.json"
            if args.skip_existing and sfile.exists() and (cdir / "execution_full.npz").exists():
                s = json.loads(sfile.read_text())
                results.append(s)
                if s.get("passed"):
                    n_pass += 1
                print(f"[SKIP] {name} passed={s.get('passed')}", flush=True)
                continue
            s = run_one_case(app, args.repo_root, cdir, drop_mod, geom_mod)
            results.append(s)
            if s["passed"]:
                n_pass += 1
            tag = "OK" if s["passed"] else "FAIL"
            print(
                f"[{tag}] {name} ({s['elapsed_s']}s): bin_lift={s['bin_final_lift_cm']}cm "
                f"L={s['left_bin_bilateral_contact_frac']:.3f} R={s['right_bottle_bilateral_contact_frac']:.3f} "
                f"rad={s['final_bottle_radial_cm']}cm in_bin={s['bottle_inside_dynamic_bin']}",
                flush=True,
            )

        (args.cases_dir / "batch_physics_summary.json").write_text(json.dumps(results, indent=2) + "\n")
        print(f"BATCH_PHYSICS_DONE: {n_pass}/{len(results)} passed in {(time.time()-t_all)/60:.1f} min", flush=True)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
