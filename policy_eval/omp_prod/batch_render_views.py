"""Render synchronized 3-view fisheye geometry directly into 1344x768x158 SolarRenderer structure videos."""
import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
from isaacsim import SimulationApp

W, H = 1344, 768
HEAD_RECT = (96, 0, 768, 768)
LEFT_RECT = (864, 0, 384, 384)
RIGHT_RECT = (864, 384, 384, 384)
N_FRAMES = 158
OUT_FPS = 24


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experience", required=True)
    parser.add_argument("--repo-root", type=Path, default=Path("/tmp/omp-mq03-v12"))
    parser.add_argument("--cases-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", required=True)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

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
        calibration = json.loads((args.repo_root / "pi05_omp/cal.json").read_text())
        args.out_dir.mkdir(parents=True, exist_ok=True)

        # Precompute fisheye remap tables directly at each panel's native canvas resolution
        panel_sizes = {"head": 768, "left": 384, "right": 384}
        remap_tables = {}
        focals = {}
        size = 768
        for view in ("head", "left", "right"):
            cal = calibration[view]["intr"]["calibration"]
            bounds = (152, 1048, 512, 1408) if view == "head" else (230, 1030, 560, 1360)
            ps = panel_sizes[view]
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
            assert (q - xi).min() > 0
            rays = np.stack((u * q / (q - xi), v * q / (q - xi)))
            focal = (size / 2 - 2) / np.abs(rays).max()
            focals[view] = focal
            remap_tables[view] = (rays * focal + (size - 1) / 2).astype(np.float32)

        times = np.linspace(0.0, 13.0, N_FRAMES)
        hx, hy, hw, hh = HEAD_RECT
        lx, ly, lw, lh = LEFT_RECT
        rx, ry, rw, rh = RIGHT_RECT

        for name in args.cases:
            out_mp4 = args.out_dir / f"structure_{name}.mp4"
            if args.skip_existing and out_mp4.exists() and out_mp4.stat().st_size > 200_000:
                print(f"[SKIP] {name}: {out_mp4} exists", flush=True)
                continue

            src = args.cases_dir / name
            t0 = time.time()
            assert json.loads((src / "result.json").read_text())["passed"], f"{name} did not pass physics gates"
            assert omni.usd.get_context().open_stage(str(src / "planned-pick.usda"))
            for _ in range(8):
                app.update()
            stage = omni.usd.get_context().get_stage()
            stage.SetEditTarget(stage.GetSessionLayer())
            timeline = omni.timeline.get_timeline_interface()
            timeline.pause()
            timeline.set_auto_update(False)

            streams = {}
            for view in ("head", "left", "right"):
                link = ("L" if view == "left" else "R") + "gripper_Link"
                parent = "/World/HeadReplay" if view == "head" else "/World/Robot/root_joint/" + link
                cam = UsdGeom.Camera.Define(stage, parent + "/TrainingOptical")
                cam.CreateHorizontalApertureAttr(36)
                cam.CreateVerticalApertureAttr(36)
                cam.CreateFocalLengthAttr(float(focals[view] * 36 / size))
                cam.CreateClippingRangeAttr(Gf.Vec2f(0.008, 70))
                local = np.eye(4)
                if view != "head":
                    ext = next(t["T_target_source"] for t in calibration[view]["extr"] if t["target_frame"] == "camera4")
                    local = np.linalg.inv(ext) @ np.diag([1, -1, -1, 1])
                parent_matrix = np.array(UsdGeom.XformCache(0).GetLocalToWorldTransform(stage.GetPrimAtPath(parent))).T
                local = np.diag([*np.reciprocal(np.linalg.norm(parent_matrix[:3, :3], axis=0)), 1]) @ local
                cam.MakeMatrixXform().Set(Gf.Matrix4d(local.T.tolist()))
                prod = rep.create.render_product(str(cam.GetPath()), (size, size))
                rd = rep.AnnotatorRegistry.get_annotator("rgb")
                rd.attach(prod)
                streams[view] = (prod, rd, remap_tables[view])

            wr = subprocess.Popen(
                [
                    "ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                    "-s", f"{W}x{H}", "-r", str(OUT_FPS), "-i", "-", "-an",
                    "-c:v", "libx264", "-threads", "2", "-preset", "fast", "-crf", "16",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_mp4),
                ],
                stdin=subprocess.PIPE,
            )

            canvas = np.zeros((H, W, 3), dtype=np.uint8)
            for i, t_s in enumerate(times):
                timeline.set_current_time(float(t_s))
                timeline.commit()
                app.update()
                rep.orchestrator.step(rt_subframes=8 if i == 0 else 1, delta_time=0.0, pause_timeline=True)
                for view, (x0, y0, pw, ph) in (("head", HEAD_RECT), ("left", LEFT_RECT), ("right", RIGHT_RECT)):
                    _, rd, maps = streams[view]
                    rgb = cv2.remap(rd.get_data()[:, :, :3], maps[0], maps[1], cv2.INTER_LINEAR)
                    canvas[y0 : y0 + ph, x0 : x0 + pw] = rgb
                wr.stdin.write(canvas.tobytes())

            wr.stdin.close()
            assert wr.wait() == 0, f"ffmpeg failed for {name}"
            print(f"[RENDERED] {name} in {time.time()-t0:.1f}s ({out_mp4.stat().st_size/1e6:.2f} MB)", flush=True)
    except BaseException:
        import traceback
        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
