"""Execute articulated MQ03 jaw and arm commands and record freely simulated bottle motion."""
import argparse
from pathlib import Path
import sys
import traceback

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from isaacsim import SimulationApp

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/"ground_trash"
sys.path.insert(0,str(SOURCE))
from drop_geometry import BIN_PROFILE, HANDLE_RADIUS, SIDES, RATE, bottle_profiles, ring_points
from geometry import transforms

parser=argparse.ArgumentParser()
parser.add_argument("--experience",required=True)
parser.add_argument("--open-only",action="store_true")
parser.add_argument("--case-dir",type=Path,default=ROOT)
args=parser.parse_args()
app=SimulationApp({"headless":True,"multi_gpu":False},experience=args.experience)

def execute():
    from isaacsim.core.api import SimulationContext
    from isaacsim.core.prims import Articulation
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdShade
    import omni.usd
    ctx=omni.usd.get_context()
    assert ctx.open_stage(str(ROOT.parent/"assets/morphic-v1.2-native-gripper/preview.usda"))
    app.update()
    stage=ctx.get_stage()
    # All edits stay in the in-memory session layer.
    stage.SetEditTarget(stage.GetSessionLayer())
    physics=PhysxSchema.PhysxSceneAPI(stage.GetPrimAtPath("/World/PhysicsScene"))
    physics.CreateEnableCCDAttr(True)
    physics.CreateTimeStepsPerSecondAttr(RATE)
    plan=np.load(args.case_dir/"plan.npz")
    native=np.linalg.inv(plan["world_from_robot"])
    initial=native@plan["initial"]
    material=UsdShade.Material.Define(stage,"/World/BottleMaterial")
    contact=UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    contact.CreateStaticFrictionAttr(.65)
    contact.CreateDynamicFrictionAttr(.50)
    contact.CreateRestitutionAttr(.03)

    def convex(path,points):
        points=np.unique(points,axis=0)
        hull=ConvexHull(points)
        mesh=UsdGeom.Mesh.Define(stage,path)
        faces=hull.simplices.copy()
        for i,tri in enumerate(faces):
            a,b,c=points[tri]
            if np.dot(np.cross(b-a,c-a),hull.equations[i,:3])<0: faces[i]=tri[::-1]
        mesh.CreatePointsAttr(points.astype(np.float32))
        mesh.CreateFaceVertexCountsAttr([3]*len(faces))
        mesh.CreateFaceVertexIndicesAttr(faces.flatten().astype(np.int32))
        mesh.CreateSubdivisionSchemeAttr("none")
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
        PhysxSchema.PhysxConvexHullCollisionAPI.Apply(mesh.GetPrim()).CreateHullVertexLimitAttr(255)
        col=PhysxSchema.PhysxCollisionAPI.Apply(mesh.GetPrim())
        col.CreateContactOffsetAttr(.0015)
        col.CreateRestOffsetAttr(.00035)
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material,materialPurpose="physics")

    def xform(path,pose):
        xf=UsdGeom.Xform.Define(stage,path)
        xf.AddTransformOp().Set(Gf.Matrix4d(pose.T.tolist()))
        return xf.GetPrim()

    bucket=np.eye(4)
    bucket[:3,3]=plan["bin"]
    bucket_prim=xform("/World/Bin",native@bucket)
    moving="bin_path" in plan.files
    if moving:
        UsdPhysics.RigidBodyAPI.Apply(bucket_prim).CreateKinematicEnabledAttr(True)
    shell_margin=.003 if moving else .0008
    ring=np.arange(SIDES)*2*np.pi/SIDES
    for i in range(SIDES):
        profile=BIN_PROFILE[1:6].copy()
        for j in [-1,-2]:
            r,z=profile[j]; profile[j]=(r-shell_margin,z+shell_margin)
        convex(f"/World/Bin/Wall{i}",ring_points(profile,ring[[i,(i+1)%SIDES]]))
    convex("/World/Bin/Floor",ring_points([(.084,-.22),(.080,-.205+shell_margin)],ring))
    handle=plan["handle"]-plan["bin"]
    for i,(a,b) in enumerate(zip(handle,handle[1:])):
        axis=b-a
        u=np.cross(axis,[0.,0.,1.]); u/=np.linalg.norm(u)
        v=np.cross(axis,u); v/=np.linalg.norm(v)
        circle=(u*np.cos(ring[:,None])+v*np.sin(ring[:,None]))*(HANDLE_RADIUS+.0008)
        convex(f"/World/Bin/Handle{i}",np.vstack([a+circle,b+circle]))
    prim=xform("/World/Bottle",initial)
    UsdPhysics.RigidBodyAPI.Apply(prim)
    px=PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
    px.CreateEnableCCDAttr(True); px.CreateSolverPositionIterationCountAttr(64); px.CreateSolverVelocityIterationCountAttr(12)
    PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0)
    length=float(plan["length"])
    profile=[(r/np.cos(np.pi/32),z) for part in bottle_profiles(length).values() for r,z in part]
    convex("/World/Bottle/Hull",ring_points(profile,np.arange(32)*2*np.pi/32))
    mass=UsdPhysics.MassAPI.Apply(prim)
    mass.CreateMassAttr(.03); mass.CreateCenterOfMassAttr(Gf.Vec3f(0,0,-length*.53))
    ixy=.03*(3*.034**2+length**2)/12
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(ixy,ixy,.015*.034**2))
    # The native gripper is articulated. Its mount follows the FK of the planned arm.
    stage.GetPrimAtPath("/World/Robot").SetActive(False)
    wrist0=native@plan["wrists"][0]
    mount=xform("/World/Mount",wrist0)
    UsdPhysics.RigidBodyAPI.Apply(mount).CreateKinematicEnabledAttr(True)
    grip=xform("/World/Gripper",wrist0)
    grip.GetReferences().AddReference(str(ROOT.parent/"assets/morphic-v1.2-native-gripper/inputs/gripper/NativeGripper0916Right.usda"))
    joint=UsdPhysics.FixedJoint.Define(stage,"/World/WristMount")
    joint.CreateBody0Rel().SetTargets(["/World/Mount"])
    joint.CreateBody1Rel().SetTargets(["/World/Gripper/Links/base"])
    joint.CreateExcludeFromArticulationAttr(True)
    floor=PhysxSchema.PhysxCollisionAPI.Apply(stage.GetPrimAtPath("/World/Floor"))
    floor.CreateContactOffsetAttr(.0015)
    floor.CreateRestOffsetAttr(.0001)
    sim=SimulationContext(physics_dt=1/RATE,rendering_dt=1/20,stage_units_in_meters=1,physics_prim_path="/World/PhysicsScene",backend="numpy")
    sim.initialize_physics(); sim.play()
    rig=Articulation("/World/Gripper/Links/base")
    rig.initialize()
    view=rig._physics_view
    bottle=sim.physics_sim_view.create_rigid_body_view("/World/Bottle")
    if moving:
        bin_view=sim.physics_sim_view.create_rigid_body_view("/World/Bin")
        bin_path=(plan["bin_path"]-plan["world_from_robot"][:3,3])@plan["world_from_robot"][:3,:3]
        bin_quat=Rotation.from_matrix(native[:3,:3]).as_quat()
    mount_view=sim.physics_sim_view.create_rigid_body_view("/World/Mount")
    one=np.array([0],dtype=np.int32)
    pairs=[sim.physics_sim_view.create_rigid_contact_view(f"/World/Gripper/Links/{side}_pad",["/World/Bottle"]) for side in ["pos","neg"]]
    links=[p.replace("/World/Gripper","/World/Robot/Native_right") for p in view.link_paths[0]]
    screw_index=np.array([next(i for i,p in enumerate(view.dof_paths[0]) if p.endswith("/screw"))])
    final=int(round(plan["times"][-1]*RATE))
    trajectories=[]; trace=[]; forces=[]; velocities=[]
    opens=plan["open_fraction"]
    wrists=native@plan["wrists"]
    rotations=Rotation.from_matrix(wrists[:,:3,:3])
    from scipy.spatial.transform import Slerp
    orient=Slerp(plan["times"],rotations)
    quats=orient(np.arange(final+1)/RATE).as_quat()
    for step in range(-3*RATE,final+1):
        if step == -RATE//4:
            # Place the already settled bottle at the requested planar location before the trial.
            # Preserve its resting orientation and height, then release it to physics.
            settled=bottle.get_transforms().copy()
            grasp=(transforms(settled[0])@np.array([0,0,-.092,1]))[:3]
            desired=(initial@np.array([0,0,-.092,1]))[:3]
            settled[0,:2]+=desired[:2]-grasp[:2]
            bottle.set_transforms(settled,one)
            bottle.set_velocities(np.zeros((1,6),np.float32),one)
        u=max(step,0)*20/RATE; i=min(int(u),len(wrists)-2); w=u-i
        pos=(1-w)*wrists[i,:3,3]+w*wrists[i+1,:3,3]
        target=np.array([[*pos,*quats[max(step,0)]]],dtype=np.float32)
        if moving:
            bp=(1-w)*bin_path[i]+w*bin_path[i+1]
            bin_view.set_kinematic_targets(np.array([[*bp,*bin_quat]],np.float32),one)
        mount_view.set_kinematic_targets(target,one)
        opening=1. if args.open_only else (1-w)*opens[i]+w*opens[i+1]
        screw=np.array([[-2*np.pi/3 + opening*5*np.pi/3]],np.float32)
        rig.set_joint_position_targets(screw,joint_indices=screw_index)
        sim.step(render=False)
        if step<0: continue
        q=bottle.get_transforms()[0].copy()
        trace.append(q); velocities.append(bottle.get_velocities()[0].copy())
        forces.append([np.linalg.norm(p.get_contact_force_matrix(dt=1/RATE)) for p in pairs])
        if step%(RATE//20)==0:
            trajectories.append(view.get_link_transforms()[0].copy())
        if step%RATE==0:
            world=plan["world_from_robot"]@transforms(q)
            print("STATE",step/RATE,np.round(world[:3,3],3),np.round(forces[-1],2),flush=True)
    for series in (trajectories, trace, forces, velocities):
        if not np.isfinite(series).all():
            raise RuntimeError("Invalid PhysX state in recorded rollout")
    name="open_control.npz" if args.open_only else "execution.npz"
    np.savez_compressed(args.case_dir/name,links=links,poses=trajectories,bottle=trace,pad_forces=forces,
                        bottle_velocity=velocities,rate=RATE)
    print("EXECUTED",name,flush=True)
try:
    execute()
except Exception:
    traceback.print_exc()
    raise
finally:
    app.close()
