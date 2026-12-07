"""Render BOTH the 20s dual-camera physics overview video AND the two seamless 158-frame
1344x768 3-view fisheye SolarRenderer structure chunks (Chunk 1: 0..10s, Chunk 2: 10..20s)
in a single Isaac Sim 5.1 session.
"""
import argparse
import json
import subprocess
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


def phase_label(t: float) -> str:
    if t < 3.2:
        return "Phase 1: Empty hands -> Walk to bin"
    if t < 5.1:
        return "Phase 1: Approach & straddle bin rim"
    if t < 6.4:
        return "Phase 1: Left gripper CLAMPS 7mm rim"
    if t < 8.5:
        return "Phase 1: Lift dynamic bin off floor"
    if t < 10.5:
        return "Bridge: Carry dynamic bin forward"
    if t < 13.4:
        return "Phase 2: Approach floor bottle"
    if t < 14.3:
        return "Phase 2: Right gripper GRASPS bottle"
    if t < 18.2:
        return "Phase 2: Lift & carry bottle over bin"
    if t < 19.1:
        return "Phase 2: Release -> Drop INTO dynamic bin"
    return "Phase 2: Retreat & verify bottle in bin"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--experience", required=True)
    p.add_argument("--repo-root", type=Path, default=Path("/tmp/omp-mq03-v12"))
    p.add_argument("--case-dir", type=Path, required=True)
    args = p.parse_args()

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
        t_start = time.time()
        case = args.case_dir.resolve()
        assert omni.usd.get_context().open_stage(str(case / "full-horizon.usda"))
        for _ in range(10):
            app.update()
        stage = omni.usd.get_context().get_stage()
        stage.SetEditTarget(stage.GetSessionLayer())
        timeline = omni.timeline.get_timeline_interface()
        timeline.pause()
        timeline.set_auto_update(False)

        # 1. Render side-by-side 20s physics overview video (TaskOverview + ActionCloseup)
        ov_readers = []
        for cam_name in ("TaskOverview", "ActionCloseup"):
            prod = rep.create.render_product("/World/" + cam_name, (640, 640))
            rd = rep.AnnotatorRegistry.get_annotator("rgb")
            rd.attach(prod)
            ov_readers.append(rd)

        plan = np.load(case / "plan_full.npz")
        ov_times = plan["times"]
        ov_mp4 = case / "overview_full.mp4"
        wr_ov = subprocess.Popen(
            [
                "ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", "1280x688", "-r", "20", "-i", "-", "-an",
                "-c:v", "libx264", "-crf", "18", "-threads", "2", "-preset", "fast",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(ov_mp4),
            ],
            stdin=subprocess.PIPE,
        )
        qc_indices = [0, 40, 80, 102, 118, 134, 160, 200, 268, 300, 366, 398]
        qc_tiles = []
        for i, t_s in enumerate(ov_times):
            timeline.set_current_time(float(t_s))
            timeline.commit()
            app.update()
            rep.orchestrator.step(rt_subframes=8 if i == 0 else 2, delta_time=0.0, pause_timeline=True)
            panel = np.full((688, 1280, 3), (26, 29, 34), np.uint8)
            for j, rd in enumerate(ov_readers):
                img = rd.get_data()[:, :, :3]
                panel[:640, 640 * j : 640 * (j + 1)] = img
            cv2.putText(
                panel,
                "MQ03 v2 Dual-Hand Dynamic PhysX (Bin + Bottle)",
                (16, 671),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (238, 242, 246),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                panel,
                f"{phase_label(float(t_s))}  |  t={t_s:05.2f}s",
                (652, 671),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (140, 235, 180),
                1,
                cv2.LINE_AA,
            )
            wr_ov.stdin.write(panel.tobytes())
            if i in qc_indices:
                small = cv2.resize(panel, (640, 344), interpolation=cv2.INTER_AREA)
                qc_tiles.append(small)

        wr_ov.stdin.close()
        assert wr_ov.wait() == 0, "ffmpeg failed for overview_full.mp4"
        # Save 4x3 contact sheet for fast visual inspection
        rows = [np.hstack(qc_tiles[r * 3 : (r + 1) * 3]) for r in range(4)]
        cv2.imwrite(str(case / "sim_full_qc.jpg"), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(f"[OVERVIEW] {ov_mp4} rendered in {time.time()-t_start:.1f}s ({ov_mp4.stat().st_size/1e6:.2f} MB)", flush=True)

        # 2. Setup exact 3-view fisheye cameras for SolarRenderer structure chunks
        calibration = json.loads((args.repo_root / "pi05_omp/cal.json").read_text())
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
            rays = np.stack((u * q / (q - xi), v * q / (q - xi)))
            focal = (size / 2 - 2) / np.abs(rays).max()
            focals[view] = focal
            remap_tables[view] = (rays * focal + (size - 1) / 2).astype(np.float32)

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

        # Render Chunk 1 (t=0.0..10.0s, 158 frames) and Chunk 2 (t=10.0..20.0s, 158 frames)
        # Note: Chunk 2 frame 0 is EXACTLY t=10.0s == Chunk 1 frame 157 for pixel-exact --bind-first chaining!
        chunks = [
            ("structure_chunk1.mp4", np.linspace(0.0, 10.0, N_FRAMES)),
            ("structure_chunk2.mp4", np.linspace(10.0, 20.0, N_FRAMES)),
        ]
        sv_tiles = []
        for cname, ctimes in chunks:
            t_c = time.time()
            out_mp4 = case / cname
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
            sample_idx = {0, 52, 95, 130, 157}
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
                if i in sample_idx:
                    tile = cv2.resize(canvas, (448, 256), interpolation=cv2.INTER_AREA)
                    cv2.putText(tile, f"{cname[10:16]} f={i:03d} t={t_s:.2f}s", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 160), 2)
                    sv_tiles.append(tile)
            wr.stdin.close()
            assert wr.wait() == 0, f"ffmpeg failed for {cname}"
            print(f"[CHUNK] {cname} rendered in {time.time()-t_c:.1f}s ({out_mp4.stat().st_size/1e6:.2f} MB)", flush=True)

        rows_sv = [np.hstack(sv_tiles[r * 5 : (r + 1) * 5]) for r in range(2)]
        cv2.imwrite(str(case / "sim_3view_qc.jpg"), cv2.cvtColor(np.vstack(rows_sv), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(f"ALL_RENDERED in {time.time()-t_start:.1f}s", flush=True)
        import os, sys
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
