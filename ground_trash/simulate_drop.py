"""Simulate only the released bottle, with the observed bin and handle as moving colliders."""
import argparse
from pathlib import Path
import traceback

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from isaacsim import SimulationApp
from drop_geometry import BIN_PROFILE, HANDLE_RADIUS, RATE, SIDES, bottle_profiles, ring_points

p=argparse.ArgumentParser()
p.add_argument("--experience",required=True)
args=p.parse_args()
root=Path(__file__).resolve().parent
app=SimulationApp({"headless":True,"multi_gpu":False},experience=args.experience)
try:
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdShade
    from isaacsim.core.api import SimulationContext
    import omni.usd
    ctx=omni.usd.get_context()
    ctx.new_stage()
    stage=ctx.get_stage()
    UsdGeom.SetStageMetersPerUnit(stage,1.)
    UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z)
    physics=UsdPhysics.Scene.Define(stage,"/World/Physics")
    physics.CreateGravityDirectionAttr(Gf.Vec3f(0,0,-1))
    physics.CreateGravityMagnitudeAttr(9.81)
    solver=PhysxSchema.PhysxSceneAPI.Apply(physics.GetPrim())
    solver.CreateEnableCCDAttr(True)
    solver.CreateEnableGPUDynamicsAttr(False)
    solver.CreateSolverTypeAttr("TGS")
    solver.CreateTimeStepsPerSecondAttr(RATE)
    solver.CreateBroadphaseTypeAttr("MBP")
    material=UsdShade.Material.Define(stage,"/World/PlasticContact")
    contact=UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    contact.CreateStaticFrictionAttr(.55)
    contact.CreateDynamicFrictionAttr(.40)
    contact.CreateRestitutionAttr(.08)

    def collision(prim):
        UsdPhysics.CollisionAPI.Apply(prim)
        api=PhysxSchema.PhysxCollisionAPI.Apply(prim)
        api.CreateContactOffsetAttr(.0018)
        api.CreateRestOffsetAttr(.00035)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material,materialPurpose="physics")

    def convex(path, points):
        points=np.unique(points,axis=0)
        hull=ConvexHull(points)
        mesh=UsdGeom.Mesh.Define(stage,path)
        faces=hull.simplices.copy()
        for i,tri in enumerate(faces):
            a,b,c=points[tri]
            if np.dot(np.cross(b-a,c-a),hull.equations[i,:3])<0:
                faces[i]=tri[::-1]
        mesh.CreatePointsAttr(points.astype(np.float32))
        mesh.CreateFaceVertexCountsAttr([3]*len(faces))
        mesh.CreateFaceVertexIndicesAttr(faces.flatten().astype(np.int32))
        mesh.CreateSubdivisionSchemeAttr("none")
        collision(mesh.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
        PhysxSchema.PhysxConvexHullCollisionAPI.Apply(mesh.GetPrim()).CreateHullVertexLimitAttr(255)

    def rigid(path, matrix, kinematic):
        xf=UsdGeom.Xform.Define(stage,path)
        xf.AddTransformOp().Set(Gf.Matrix4d(matrix.T.tolist()))
        rb=UsdPhysics.RigidBodyAPI.Apply(xf.GetPrim())
        rb.CreateKinematicEnabledAttr(kinematic)
        px=PhysxSchema.PhysxRigidBodyAPI.Apply(xf.GetPrim())
        px.CreateEnableCCDAttr(not kinematic)
        px.CreateSolverPositionIterationCountAttr(48)
        px.CreateSolverVelocityIterationCountAttr(12)
        return xf

    src=np.load(root/"drop_inputs.npz")
    initial,previous,length=src["initial"],src["previous"],float(src["length"])
    ring=np.arange(SIDES)*2*np.pi/SIDES
    # Slightly conservative interior proxies reserve 0.8 mm against mesh cooking and solver tolerances.
    safety=.0008
    bin_origin=np.eye(4)
    bin_origin[:3,3]=src["centres"][0]
    rigid("/World/Bin",bin_origin,True)
    for i in range(SIDES):
        profile=list(BIN_PROFILE[1:6])
        profile[-1]=(profile[-1][0]-safety,profile[-1][1]+safety)
        profile[-2]=(profile[-2][0]-safety,profile[-2][1]+safety)
        convex(f"/World/Bin/Wall_{i:02}",ring_points(profile,[ring[i],ring[(i+1)%SIDES]]))
    convex("/World/Bin/Floor",ring_points([(.084,-.22),(.080,-.205+safety)],ring))
    bottle=rigid("/World/Bottle",initial,False)
    # Enclose each rendered ring, including cap and label; the neck runs inside this convex hull.
    angles=np.arange(24)*2*np.pi/24
    profiles=[(r/np.cos(np.pi/24),z) for part in bottle_profiles(length).values() for r,z in part]
    convex("/World/Bottle/Hull",ring_points(profiles,angles))
    mass=.03
    centre=np.array([0,0,-length*.53])
    mi=UsdPhysics.MassAPI.Apply(bottle.GetPrim())
    mi.CreateMassAttr(mass)
    mi.CreateCenterOfMassAttr(Gf.Vec3f(*centre))
    ixy=mass*(3*.034**2+length**2)/12
    mi.CreateDiagonalInertiaAttr(Gf.Vec3f(ixy,ixy,.5*mass*.034**2))

    # Keep the changing handle length: one kinematic convex pair per segment,
    # using a chain of overlapping spheres with centres on the displayed curve.
    handle_refs=[]
    times=src["times"]
    for sign in [-1,1]:
        start=src["centres"]+np.array([sign*.097,0,-.008])
        span=np.max(np.linalg.norm(src["hand"]-start,axis=1))
        samples=np.linspace(0,1,int(np.ceil(span/.004))+1)
        for t in samples:
            trajectory=start*(1-t)+src["hand"]*t
            pose=np.eye(4);pose[:3,3]=trajectory[0]
            path=f"/World/Handles/H{len(handle_refs):03}"
            rigid(path,pose,True)
            sphere=UsdGeom.Sphere.Define(stage,path+"/Proxy")
            sphere.CreateRadiusAttr(np.hypot(HANDLE_RADIUS,.002)+safety)
            collision(sphere.GetPrim())
            handle_refs.append(trajectory)

    sim=SimulationContext(physics_dt=1/RATE,rendering_dt=1/30,stage_units_in_meters=1,
                          physics_prim_path="/World/Physics",backend="numpy")
    sim.initialize_physics()
    sim.play()
    tensors=sim.physics_sim_view
    bottle_view=tensors.create_rigid_body_view("/World/Bottle")
    bin_view=tensors.create_rigid_body_view("/World/Bin")
    handle_view=tensors.create_rigid_body_view("/World/Handles/H*")
    handles=np.array([handle_refs[int(path.rsplit("/H",1)[1])] for path in handle_view.prim_paths])
    ids=np.arange(len(handles),dtype=np.int32)
    one=np.array([0],dtype=np.int32)
    omega=Rotation.from_matrix(initial[:3,:3] @ previous[:3,:3].T).as_rotvec()*15
    velocity=((initial@np.r_[centre,1])[:3]-(previous@np.r_[centre,1])[:3])*15
    bottle_view.set_velocities(np.array([[*velocity,*omega]],dtype=np.float32),one)
    result=[initial]
    samples=(len(times)-1)*(RATE//15)
    for step in range(1,samples+1):
        t=step*15/RATE
        a=min(int(t),len(times)-2); w=t-a
        pos=(1-w)*src["centres"][a]+w*src["centres"][a+1]
        bin_view.set_kinematic_targets(np.array([[*pos,0,0,0,1]],np.float32),one)
        target=np.zeros((len(handles),7),dtype=np.float32)
        target[:,:3]=(1-w)*handles[:,a]+w*handles[:,a+1]
        target[:,6]=1
        handle_view.set_kinematic_targets(target,ids)
        sim.step(render=False)
        q=bottle_view.get_transforms()[0]
        m=np.eye(4);m[:3,3]=q[:3];m[:3,:3]=Rotation.from_quat(q[3:]).as_matrix()
        result.append(m)
    poses=np.asarray(result)
    if not np.isfinite(poses).all(): raise RuntimeError("Nonfinite bottle motion")
    np.savez_compressed(root/"physx_drop.npz",poses=poses,rate=RATE,fingerprint=src["fingerprint"],
                        initial_velocity=velocity,initial_angular_velocity=omega)
    print("DROP SAVED",len(poses),"final cap wrt bin",poses[-1,:3,3]-src["centres"][-1],flush=True)
except Exception:
    traceback.print_exc()
    raise
finally:
    app.close()
