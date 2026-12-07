"""Render the original Morphic v1.2 preview scene with Isaac Sim 5.1."""
import argparse
from pathlib import Path

import isaacsim
from isaacsim import SimulationApp

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--scene", type=Path, default=ROOT / "assets/morphic-v1.2-native-gripper/preview.usda")
parser.add_argument("--output", type=Path, default=ROOT / "renders")
parser.add_argument("--experience", default=str(Path(isaacsim.__file__).resolve().parent / "apps/isaacsim.exp.base.python.kit"))
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
app = SimulationApp({"headless": True, "renderer": "RayTracedLighting", "active_gpu": 0,
                     "multi_gpu": False, "sync_loads": True, "width": 1200, "height": 1200},
                    experience=args.experience)
try:
    import numpy as np
    import omni.replicator.core as rep
    import omni.timeline
    import omni.usd
    from PIL import Image
    from pxr import Gf, Usd, UsdGeom

    context = omni.usd.get_context()
    if not context.open_stage(str(args.scene.resolve())):
        raise RuntimeError(f"Could not open {args.scene}")
    for _ in range(20):
        app.update()
    stage = context.get_stage()
    robot = stage.GetPrimAtPath("/World/Robot")
    meshes = [p for p in Usd.PrimRange(robot) if p.IsA(UsdGeom.Mesh)]
    if not meshes or not all(stage.GetPrimAtPath(f"/World/Robot/Native_{side}/Joints/screw") for side in ("left", "right")):
        raise RuntimeError("Robot mesh or gripper references are missing")
    print(f"MODEL {len(meshes)} meshes; both native grippers resolved", flush=True)
    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    for _ in range(90):
        app.update()
    timeline.pause()
    app.update()

    review = "/World/ReviewCamera"
    cam = UsdGeom.Camera.Get(stage, review)
    if not cam:
        raise RuntimeError("Missing original review camera")
    # Square framing keeps the original review camera's horizontal field of view.
    cam.GetVerticalApertureAttr().Set(cam.GetHorizontalApertureAttr().Get())
    front = UsdGeom.Camera.Define(stage, "/World/OMPFrontCamera")
    front.GetFocalLengthAttr().Set(50)
    front.GetHorizontalApertureAttr().Set(36)
    front.GetVerticalApertureAttr().Set(36)
    front.GetClippingRangeAttr().Set(Gf.Vec2f(0.01, 100))
    transform = Gf.Matrix4d().SetLookAt(Gf.Vec3d(3.2, 0.0, 0.75), Gf.Vec3d(0, 0, 0.25), Gf.Vec3d(0, 0, 1))
    front.AddTransformOp().Set(transform.GetInverse())

    for name, camera in [("mq03-three-quarter", review), ("mq03-front", str(front.GetPath()))]:
        product = rep.create.render_product(camera, (1200, 1200))
        rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        rgb.attach(product)
        for _ in range(4):
            rep.orchestrator.step(rt_subframes=8, delta_time=0.0, pause_timeline=True)
        frame = np.asarray(rgb.get_data())[:, :, :3].copy()
        if frame.shape != (1200, 1200, 3) or frame.std() < 3:
            raise RuntimeError(f"Invalid render from {camera}: {frame.shape}")
        Image.fromarray(frame).save(args.output / f"{name}.png")
        print(f"SAVED {name} {frame.shape}", flush=True)
        rgb.detach(product)
        product.destroy()
finally:
    app.close()
