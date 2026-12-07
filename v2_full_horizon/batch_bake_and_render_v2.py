"""Bake full-horizon USDs (single-bottle, hiding SecondBottle & BinHandle) and render
2-chunk 3-view fisheye structure videos (Chunk 1: 0..10s, Chunk 2: 10..20s, 158 frames each)
for all selected passing v2_full_horizon cases in a SINGLE Isaac Sim 5.1 session.

Uses 768x768 for Head camera and 512x512 for Left/Right wrist cameras (remapped cleanly to
768x768 / 384x384 panels on 1344x768 canvas) for ~35% faster raytraced rendering with zero
loss in panel sharpness.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from isaacsim import SimulationApp

W, H = 1344, 768
HEAD_RECT = (96, 0, 768, 768)
LEFT_RECT = (864, 0, 384, 384)
RIGHT_RECT = (864, 384, 384, 384)
N_FRAMES = 158
OUT_FPS = 24


def bake_one_usd(repo_root: Path, case_dir: Path, geom_mod):
    from pxr import Gf, Usd, UsdGeom

    transforms = geom_mod.transforms
    source_dir = repo_root / "ground_trash"
    case = case_dir.resolve()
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

    def source_pose(path):
        return np.array(UsdGeom.Xformable(source.GetPrimAtPath(path)).GetLocalTransformation(0.0)).T

    l_grip_paths = list(run["l_links"])
    r_grip_paths = list(run["r_links"])
    l_grip_mats = world @ transforms(run["l_poses"])
    r_grip_mats = world @ transforms(run["r_poses"])
    arm_mats = plan["link_matrices"].copy()
    links = [str(x) for x in plan["links"]]

    taper_map = {"Larm4_Link": 0.20, "Larm5_Link": 0.45, "Larm6_Link": 0.72, "Larm7_Link": 0.95}
    w_act = np.clip(1.0 - np.abs(times - 5.6) / 2.6, 0.0, 1.0)
    for j, path in enumerate(links):
        nm = path.rsplit("/", 1)[-1]
        if nm in taper_map:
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

    bin_world = world @ transforms(run["bin_pose"])
    bot_world = world @ transforms(run["bottle_pose"])
    sub_times = np.arange(len(bin_world)) * 20.0 / rate
    stride = max(1, rate // 60)
    pose("/World/Bin", bin_world[::stride], sub_times[::stride])
    pose("/World/PickedBottle", bot_world[::stride], sub_times[::stride])
    pose("/World/HeadReplay", plan["head_camera"], range(n_frames))

    # Hide legacy wire handle AND SecondBottle -> strictly 1 bin + 1 bottle (eliminates ground ghosting!)
    for hide_path in ("/World/BinHandle", "/World/SecondBottle"):
        prim = stage.GetPrimAtPath(hide_path)
        if prim.IsValid():
            UsdGeom.Imageable(prim).MakeInvisible()

    stage.GetRootLayer().Save()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--experience", required=True)
    p.add_argument("--repo-root", type=Path, default=Path("/tmp/omp-mq03-v12"))
    p.add_argument("--cases-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--max-cases", type=int, default=24)
    p.add_argument("--skip-existing", action="store_true")
    args = p.parse_args()

    sys.path.insert(0, str(args.repo_root / "ground_trash"))
    import geometry as geom_mod

    app = SimulationApp(
        {"headless": True, "multi_gpu": False, "renderer": "RayTracedLighting", "sync_loads": True},
        experience=args.experience,
    )
    try:
        import cv2
        import omni.replicator.core as rep
        import omni.timeline
        import omni.usd
        from pxr import Gf, UsdGeom

        cv2.setNumThreads(1)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        t_all = time.time()

        # Pick up to max_cases passing episodes in manifest order
        summary = json.loads((args.cases_dir / "batch_physics_summary.json").read_text())
        selected = [s["case"] for s in summary if s.get("passed")][: args.max_cases]
        assert len(selected) > 0, "No physics-passed cases found!"
        (args.out_dir / "selected_cases.json").write_text(json.dumps(selected, indent=2) + "\n")
        print(f"Selected {len(selected)} passing cases: {selected}", flush=True)

        # Precompute fisheye remap tables (768x768 for head, 512x512 for left/right wrists!)
        calibration = json.loads((args.repo_root / "pi05_omp/cal.json").read_text())
        panel_sizes = {"head": 768, "left": 384, "right": 384}
        render_sizes = {"head": 768, "left": 512, "right": 512}
        remap_tables = {}
        focals = {}
        for view in ("head", "left", "right"):
            cal = calibration[view]["intr"]["calibration"]
            bounds = (152, 1048, 512, 1408) if view == "head" else (230, 1030, 560, 1360)
            ps = panel_sizes[view]
            rs = render_sizes[view]
            y, x = np.indices((ps, ps), dtype=float)
            y = bounds[0] + (y + 0.5) * (bounds[1] - bounds[0]) / ps - 0.5
            x = bounds[2] + (x + 0.5) * (bounds[3] - bounds[2]) / ps - 0.5
            K = np.asarray(cal["k"])
            xd, yd = (x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1]
            a, b, c, d, p1, p2 = cal["d"]
            u, v = xd.copy(), yd.copy()
            for _ in range(24):
                r = u * u + v * v
                s = 1 + r * (a + r * (b + r * (c + r * d)))
                u, v = (xd - 2 * p1 * u * v - p2 * (r + 2 * u * u)) / s, (yd - p1 * (r + 2 * v * v) - 2 * p2 * u * v) / s
            xi = cal["omni_xi"]
            q = (xi + np.sqrt(1 + (1 - xi * xi) * (u * u + v * v))) / (1 + u * u + v * v)
            rays = np.stack((u * q / (q - xi), v * q / (q - xi)))
            focal = (rs / 2 - 2) / np.abs(rays).max()
            focals[view] = focal
            remap_tables[view] = (rays * focal + (rs - 1) / 2).astype(np.float32)

        t_c1 = np.linspace(0.0, 10.0, N_FRAMES)
        t_c2 = np.linspace(10.0, 20.0, N_FRAMES)

        for idx, name in enumerate(selected):
            out1 = args.out_dir / f"structure_{name}_chunk1.mp4"
            out2 = args.out_dir / f"structure_{name}_chunk2.mp4"
            cdir = args.cases_dir / name
            if not (cdir / "full-horizon.usda").exists():
                bake_one_usd(args.repo_root, cdir, geom_mod)
            if args.skip_existing and out1.exists() and out2.exists() and out1.stat().st_size > 200_000 and out2.stat().st_size > 200_000:
                print(f"[SKIP] ({idx+1}/{len(selected)}) {name}", flush=True)
                continue

            t0 = time.time()
            # Always re-bake to guarantee latest single-bottle visibility
            bake_one_usd(args.repo_root, cdir, geom_mod)
            assert omni.usd.get_context().open_stage(str(cdir / "full-horizon.usda"))
            for _ in range(6):
                app.update()
            stage = omni.usd.get_context().get_stage()
            stage.SetEditTarget(stage.GetSessionLayer())
            timeline = omni.timeline.get_timeline_interface()
            timeline.pause()
            timeline.set_auto_update(False)

            streams = {}
            for view in ("head", "left", "right"):
                rs = render_sizes[view]
                link = ("L" if view == "left" else "R") + "gripper_Link"
                parent = "/World/HeadReplay" if view == "head" else "/World/Robot/root_joint/" + link
                cam = UsdGeom.Camera.Define(stage, parent + "/TrainingOptical")
                cam.CreateHorizontalApertureAttr(36)
                cam.CreateVerticalApertureAttr(36)
                cam.CreateFocalLengthAttr(float(focals[view] * 36 / rs))
                cam.CreateClippingRangeAttr(Gf.Vec2f(0.008, 70))
                local = np.eye(4)
                if view != "head":
                    ext = next(t["T_target_source"] for t in calibration[view]["extr"] if t["target_frame"] == "camera4")
                    local = np.linalg.inv(ext) @ np.diag([1, -1, -1, 1])
                parent_matrix = np.array(UsdGeom.XformCache(0).GetLocalToWorldTransform(stage.GetPrimAtPath(parent))).T
                local = np.diag([*np.reciprocal(np.linalg.norm(parent_matrix[:3, :3], axis=0)), 1]) @ local
                cam.MakeMatrixXform().Set(Gf.Matrix4d(local.T.tolist()))
                prod = rep.create.render_product(str(cam.GetPath()), (rs, rs))
                rd = rep.AnnotatorRegistry.get_annotator("rgb")
                rd.attach(prod)
                streams[view] = (prod, rd, remap_tables[view])

            canvas = np.zeros((H, W, 3), dtype=np.uint8)
            for out_mp4, ctimes in ((out1, t_c1), (out2, t_c2)):
                tmp_mp4 = out_mp4.with_name(out_mp4.stem + ".tmp.mp4")
                wr = subprocess.Popen(
                    [
                        "ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                        "-s", f"{W}x{H}", "-r", str(OUT_FPS), "-i", "-", "-an",
                        "-c:v", "libx264", "-threads", "2", "-preset", "fast", "-crf", "16",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp_mp4),
                    ],
                    stdin=subprocess.PIPE,
                )
                for i, t_s in enumerate(ctimes):
                    timeline.set_current_time(float(t_s))
                    timeline.commit()
                    app.update()
                    rep.orchestrator.step(rt_subframes=6 if i == 0 else 1, delta_time=0.0, pause_timeline=True)
                    for view, (x0, y0, pw, ph) in (("head", HEAD_RECT), ("left", LEFT_RECT), ("right", RIGHT_RECT)):
                        _, rd, maps = streams[view]
                        rgb = cv2.remap(rd.get_data()[:, :, :3], maps[0], maps[1], cv2.INTER_LINEAR)
                        canvas[y0 : y0 + ph, x0 : x0 + pw] = rgb
                    wr.stdin.write(canvas.tobytes())
                wr.stdin.close()
                assert wr.wait() == 0, f"ffmpeg failed for {out_mp4}"
                os.replace(tmp_mp4, out_mp4)

            print(
                f"[RENDERED] ({idx+1}/{len(selected)}) {name} in {time.time()-t0:.1f}s "
                f"({out1.stat().st_size/1e6:.2f}+{out2.stat().st_size/1e6:.2f} MB)",
                flush=True,
            )

        print(f"BATCH_RENDER_DONE ({len(selected)} cases) in {(time.time()-t_all)/60:.1f} min", flush=True)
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
