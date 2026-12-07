"""Reconstruct MQ03 link poses from measured state using Isaac Sim's articulation."""
import argparse
from pathlib import Path
import numpy as np
from isaacsim import SimulationApp

p = argparse.ArgumentParser()
p.add_argument("--experience", required=True)
args = p.parse_args()
root = Path(__file__).resolve().parent
app = SimulationApp({"headless": True, "multi_gpu": False}, experience=args.experience)
try:
    import omni.usd
    from isaacsim.core.api import SimulationContext
    from isaacsim.core.prims import Articulation
    from pxr import UsdPhysics

    ctx = omni.usd.get_context()
    asset = root.parent / "assets/morphic-v1.2-native-gripper/preview.usda"
    assert ctx.open_stage(str(asset))
    app.update()
    stage = ctx.get_stage()
    UsdPhysics.CollisionAPI(stage.GetPrimAtPath("/World/Floor")).GetCollisionEnabledAttr().Set(False)
    sim = SimulationContext(physics_dt=1/240, rendering_dt=1/30, stage_units_in_meters=1,
                            physics_prim_path="/World/PhysicsScene", backend="numpy")
    sim.initialize_physics()
    sim.play()
    rig = Articulation("/World/Robot/root_joint/root_joint")
    rig.initialize()
    view = rig._physics_view
    paths, links = list(view.dof_paths[0]), list(view.link_paths[0])
    print("DOFS", paths, "LINKS", links, flush=True)
    data = np.load(root / "measured.npz")
    cols = list(data["names"])
    aliases = {"Head01_Joint":"Head1_Joint", "Head02_Joint":"Head2_Joint"}
    for i, corner in enumerate(("LF","RF","LR","RR")):
        aliases[f"turn{2*i+1:02}_joint"] = corner+"Steer_Joint"
        aliases[f"tire{2*i+2:02}_joint"] = corner+"Hub_Joint"
    core, source, screws, grips = [], [], [], []
    for i, path in enumerate(paths):
        name = path.rsplit("/",1)[-1]
        if name == "screw":
            screws.append(i)
            grips.append(cols.index("Lgripper_Joint" if "/Native_left/" in path else "Rgripper_Joint"))
        elif aliases.get(name,name) in cols:
            core.append(i)
            source.append(cols.index(aliases.get(name,name)))
    assert len(core) == 27 and len(screws) == 2
    core, screws = np.array(core), np.array(screws)
    out = []
    for frame, row in enumerate(data["joints"]):
        q = row[source][None,:].astype(np.float32)
        screw = (-2*np.pi/3 + np.clip(row[grips],0,1)*5*np.pi/3)[None,:].astype(np.float32)
        rig.set_joint_positions(q,joint_indices=core)
        rig.set_joint_position_targets(q,joint_indices=core)
        rig.set_joint_position_targets(screw,joint_indices=screws)
        for _ in range(80 if frame==0 else 16):
            sim.step(render=False)
        rig.set_joint_positions(q,joint_indices=core)
        rig.set_joint_velocities(np.zeros_like(q),joint_indices=core)
        sim.physics_sim_view.update_articulations_kinematic()
        out.append(view.get_link_transforms()[0].copy())
    poses = np.asarray(out)
    assert np.isfinite(poses).all() and np.max(np.abs(poses[:,:,:3])) < 5
    np.savez_compressed(root/"links.npz", links=links, poses=poses)
    print("SAMPLED",poses.shape,flush=True)
except Exception:
    import traceback
    traceback.print_exc()
    raise
finally:
    app.close()
