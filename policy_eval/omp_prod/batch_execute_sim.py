"""Execute multiple planned MQ03 cases in a single Isaac Sim 5.1 session (480 Hz PhysX)."""
import argparse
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

    BIN_PROFILE = drop_mod.BIN_PROFILE
    HANDLE_RADIUS = drop_mod.HANDLE_RADIUS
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

    plan = np.load(case_dir / "plan.npz")
    native = np.linalg.inv(plan["world_from_robot"])
    initial = native @ plan["initial"]

    material = UsdShade.Material.Define(stage, "/World/BottleMaterial")
    contact = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    contact.CreateStaticFrictionAttr(0.65)
    contact.CreateDynamicFrictionAttr(0.50)
    contact.CreateRestitutionAttr(0.03)

    def convex(path, points):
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
        col.CreateRestOffsetAttr(0.00035)
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material, materialPurpose="physics")

    def xform(path, pose):
        xf = UsdGeom.Xform.Define(stage, path)
        xf.AddTransformOp().Set(Gf.Matrix4d(pose.T.tolist()))
        return xf.GetPrim()

    bucket = np.eye(4)
    bucket[:3, 3] = plan["bin"]
    bucket_prim = xform("/World/Bin", native @ bucket)
    moving = "bin_path" in plan.files
    if moving:
        UsdPhysics.RigidBodyAPI.Apply(bucket_prim).CreateKinematicEnabledAttr(True)
    shell_margin = 0.003 if moving else 0.0008
    ring = np.arange(SIDES) * 2 * np.pi / SIDES
    for i in range(SIDES):
        profile = BIN_PROFILE[1:6].copy()
        for j in [-1, -2]:
            r, z = profile[j]
            profile[j] = (r - shell_margin, z + shell_margin)
        convex(f"/World/Bin/Wall{i}", ring_points(profile, ring[[i, (i + 1) % SIDES]]))
    convex("/World/Bin/Floor", ring_points([(0.084, -0.22), (0.080, -0.205 + shell_margin)], ring))
    handle = plan["handle"] - plan["bin"]
    for i, (a, b) in enumerate(zip(handle, handle[1:])):
        axis = b - a
        u = np.cross(axis, [0.0, 0.0, 1.0])
        u /= np.linalg.norm(u)
        v = np.cross(axis, u)
        v /= np.linalg.norm(v)
        circle = (u * np.cos(ring[:, None]) + v * np.sin(ring[:, None])) * (HANDLE_RADIUS + 0.0008)
        convex(f"/World/Bin/Handle{i}", np.vstack([a + circle, b + circle]))

    prim = xform("/World/Bottle", initial)
    UsdPhysics.RigidBodyAPI.Apply(prim)
    px = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
    px.CreateEnableCCDAttr(True)
    px.CreateSolverPositionIterationCountAttr(64)
    px.CreateSolverVelocityIterationCountAttr(12)
    PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0)
    length = float(plan["length"])
    profile = [(r / np.cos(np.pi / 32), z) for part in bottle_profiles(length).values() for r, z in part]
    convex("/World/Bottle/Hull", ring_points(profile, np.arange(32) * 2 * np.pi / 32))
    mass = UsdPhysics.MassAPI.Apply(prim)
    mass.CreateMassAttr(0.03)
    mass.CreateCenterOfMassAttr(Gf.Vec3f(0, 0, -length * 0.53))
    ixy = 0.03 * (3 * 0.034**2 + length**2) / 12
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(ixy, ixy, 0.015 * 0.034**2))

    stage.GetPrimAtPath("/World/Robot").SetActive(False)
    wrist0 = native @ plan["wrists"][0]
    mount = xform("/World/Mount", wrist0)
    UsdPhysics.RigidBodyAPI.Apply(mount).CreateKinematicEnabledAttr(True)
    grip = xform("/World/Gripper", wrist0)
    grip.GetReferences().AddReference(str(repo_root / "assets/morphic-v1.2-native-gripper/inputs/gripper/NativeGripper0916Right.usda"))
    joint = UsdPhysics.FixedJoint.Define(stage, "/World/WristMount")
    joint.CreateBody0Rel().SetTargets(["/World/Mount"])
    joint.CreateBody1Rel().SetTargets(["/World/Gripper/Links/base"])
    joint.CreateExcludeFromArticulationAttr(True)

    floor = PhysxSchema.PhysxCollisionAPI.Apply(stage.GetPrimAtPath("/World/Floor"))
    floor.CreateContactOffsetAttr(0.0015)
    floor.CreateRestOffsetAttr(0.0001)

    sim = SimulationContext(
        physics_dt=1 / RATE,
        rendering_dt=1 / 20,
        stage_units_in_meters=1,
        physics_prim_path="/World/PhysicsScene",
        backend="numpy",
    )
    sim.initialize_physics()
    sim.play()

    rig = Articulation("/World/Gripper/Links/base")
    rig.initialize()
    view = rig._physics_view
    bottle = sim.physics_sim_view.create_rigid_body_view("/World/Bottle")
    if moving:
        bin_view = sim.physics_sim_view.create_rigid_body_view("/World/Bin")
        bin_path = (plan["bin_path"] - plan["world_from_robot"][:3, 3]) @ plan["world_from_robot"][:3, :3]
        bin_quat = Rotation.from_matrix(native[:3, :3]).as_quat()
    mount_view = sim.physics_sim_view.create_rigid_body_view("/World/Mount")
    one = np.array([0], dtype=np.int32)
    pairs = [
        sim.physics_sim_view.create_rigid_contact_view(f"/World/Gripper/Links/{side}_pad", ["/World/Bottle"])
        for side in ["pos", "neg"]
    ]
    links = [p.replace("/World/Gripper", "/World/Robot/Native_right") for p in view.link_paths[0]]
    screw_index = np.array([next(i for i, p in enumerate(view.dof_paths[0]) if p.endswith("/screw"))])

    final = int(round(plan["times"][-1] * RATE))
    trajectories, trace, forces, velocities = [], [], [], []
    opens = plan["open_fraction"]
    wrists = native @ plan["wrists"]
    orient = Slerp(plan["times"], Rotation.from_matrix(wrists[:, :3, :3]))
    quats = orient(np.arange(final + 1) / RATE).as_quat()

    for step in range(-3 * RATE, final + 1):
        if step == -RATE // 4:
            settled = bottle.get_transforms().copy()
            grasp = (transforms(settled[0]) @ np.array([0, 0, -0.092, 1]))[:3]
            desired = (initial @ np.array([0, 0, -0.092, 1]))[:3]
            settled[0, :2] += desired[:2] - grasp[:2]
            bottle.set_transforms(settled, one)
            bottle.set_velocities(np.zeros((1, 6), np.float32), one)
        u = max(step, 0) * 20 / RATE
        i = min(int(u), len(wrists) - 2)
        w = u - i
        pos = (1 - w) * wrists[i, :3, 3] + w * wrists[i + 1, :3, 3]
        target = np.array([[*pos, *quats[max(step, 0)]]], dtype=np.float32)
        if moving:
            bp = (1 - w) * bin_path[i] + w * bin_path[i + 1]
            bin_view.set_kinematic_targets(np.array([[*bp, *bin_quat]], dtype=np.float32), one)
        mount_view.set_kinematic_targets(target, one)
        opening = (1 - w) * opens[i] + w * opens[i + 1]
        screw = np.array([[-2 * np.pi / 3 + opening * 5 * np.pi / 3]], np.float32)
        rig.set_joint_position_targets(screw, joint_indices=screw_index)
        sim.step(render=False)
        if step < 0:
            continue
        q = bottle.get_transforms()[0].copy()
        trace.append(q)
        velocities.append(bottle.get_velocities()[0].copy())
        forces.append([np.linalg.norm(p.get_contact_force_matrix(dt=1 / RATE)) for p in pairs])
        if step % (RATE // 20) == 0:
            trajectories.append(view.get_link_transforms()[0].copy())

    sim.stop()
    for series in (trajectories, trace, forces, velocities):
        if not np.isfinite(series).all():
            raise RuntimeError(f"Invalid PhysX state in {case_dir.name}")
    np.savez_compressed(
        case_dir / "execution.npz",
        links=links,
        poses=trajectories,
        bottle=trace,
        pad_forces=forces,
        bottle_velocity=velocities,
        rate=RATE,
    )
    end_w = plan["world_from_robot"] @ transforms(trace[-1])
    z_max = max((plan["world_from_robot"] @ transforms(q))[2, 3] for q in trace[::24])
    print(
        f"[OK] {case_dir.name}: {time.time()-t0:.1f}s | end_xyz={np.round(end_w[:3,3],3)} z_max={z_max:.3f}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experience", required=True)
    parser.add_argument("--repo-root", type=Path, default=Path("/tmp/omp-mq03-v12"))
    parser.add_argument("--cases-dir", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", default=None)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    sys.path.insert(0, str(args.repo_root / "ground_trash"))
    import drop_geometry as drop_mod
    import geometry as geom_mod

    if args.cases:
        case_dirs = [args.cases_dir / c for c in args.cases]
    else:
        case_dirs = sorted(p for p in args.cases_dir.iterdir() if p.is_dir() and (p / "plan.npz").exists())

    app = SimulationApp({"headless": True, "multi_gpu": False}, experience=args.experience)
    try:
        for cd in case_dirs:
            if args.skip_existing and (cd / "execution.npz").exists():
                print(f"[SKIP] {cd.name}: execution.npz exists", flush=True)
                continue
            try:
                run_one_case(app, args.repo_root, cd, drop_mod, geom_mod)
            except Exception as e:
                print(f"[ERR] {cd.name}: {e}", flush=True)
                traceback.print_exc()
    finally:
        app.close()


if __name__ == "__main__":
    main()
