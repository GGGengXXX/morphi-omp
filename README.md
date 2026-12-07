# morphi-omp — MQ03 Real-to-Sim + SolarRenderer OMP Data Factory

End-to-end **Offline Manipulation Production (OMP)** data generation, physics verification, photorealistic **SolarRenderer 4-step** video synthesis, and **LeRobot v3 / π0.5** dataset packaging & closed-loop evaluation pipeline for the **Morphic MZ-2501 V1.2 (MQ03)** dual-arm mobile manipulator (`酒店捡垃圾` / ground-trash pick-and-drop).

---

## Architecture Overview

```mermaid
flowchart LR
    A["Real Demo (MQ03 ep28)"] --> B["Retarget Planner<br/>XY + Yaw + Base Scale<br/>(make_batch*_plans.py)"]
    B --> C["Isaac Sim 5.1 (ali / L20)<br/>480 Hz PhysX<br/>(batch_execute_sim.py)"]
    C --> D["6-Gate Physics & Mesh QC<br/>(batch_verify_sim.py)"]
    D --> E["3-View Fisheye Structure Render<br/>1344x768 x 158f<br/>(batch_render_views.py)"]
    E --> F["SolarRenderer 4-step (B20Z)<br/>Multi-GPU Photoreal Synthesis<br/>(batch_solar*_b20z.py)"]
    F --> G["Visual QC + LeRobot v3 Export<br/>448x448 @ 30 Hz + Mobile64/23D<br/>(export_solar_lerobot.py)"]
    G --> H["Native pi0.5 Loader Verification<br/>(verify_solar_lerobot.py)"]
```

### Two-Host Division of Labor
| Host Role | Hardware | Responsibilities |
|---|---|---|
| **`ali` (Sim + Export Host)** | 1× NVIDIA L20 (46 GB) | Isaac Sim 5.1 (480 Hz PhysX simulation, 6-gate mesh/clearance verification, 3-view fisheye structure rendering), π0.5 policy closed-loop evaluation, LeRobot v3 dataset export & loader verification |
| **`b20z` (Render Host)** | Multi-GPU NVIDIA B20Z (183 GB/GPU) | SolarRenderer 4-step (33B H3 Ref2VA + control/4-step LoRA, `_native_cudnn`) photorealistic 3-view rendering across idle GPUs in parallel |

---

## Repository Layout

| Path | Description |
|---|---|
| `config.env.example` | Environment template for `ali` & `b20z` SSH aliases and remote paths (copy to `config.env`) |
| `scripts/check_env.sh` | Preflight check for SSH connectivity, GPU availability, Isaac Sim, SolarRenderer, and LeRobot |
| `scripts/sync_assets.sh` | Syncs repo scripts to `ali` & `b20z` and symlinks persisted MQ03 USD assets from NAS |
| `scripts/run_omp.sh` | Single-entry orchestrator for `check`, `sync`, `sim`, `render-struct`, `solar-render`, `export` |
| `ground_trash/` | Real-demo reconstruction, bottle/bin contact geometry, and 480 Hz FCL mesh contact checker |
| `planned_pick/` | Articulated MQ03 native-gripper PhysX execution (`execute.py`), USD baking (`bake.py`), and `run_remote.sh` |
| `retarget_pick/` | Retargeting planner (`make_plans.py`), arm/body clearance checker (`check_clearance.py`), and 6-gate verifier (`check_trial.py`) |
| `pi05_omp/` | Camera fisheye calibration (`cal.json`), LeRobot v3 reference exporter, exact Mobile64/23D stats, and loader check |
| `policy_eval/` | Real π0.5 policy server (`policy_server.py`), calibrated closed-loop Isaac Sim rollout (`run_closed_loop.py`), and Real-vs-Sim gap test (`ab_gap_test.py`) |
| `policy_eval/omp_prod/` | Production batch pipeline: planners (`make_batch*_plans.py`), single-session PhysX (`batch_execute_sim.py`), 3-view direct packer (`batch_render_views.py`), pixel-locked `--bind-first` Frame-0 compositor (`make_exact_f0.py`), B20Z multi-GPU SolarRenderer workers (`batch_solar_b20z.py`, `batch_solar_multiscene_b20z.py`), LeRobot v3 exporter & verifier (`export_solar_lerobot.py`, `verify_solar_lerobot.py`), and QC tools |

> **Note on large binary assets**: The 145 MB `MQ03_base.usd` robot model and `replay.usda` are intentionally excluded from Git and persisted on the `ali` NAS (`ALI_ASSET_DIR=/mnt/workspace/zgx/omp/morphi-omp-assets`). Upstream `SolarRenderer` (`commit 8acf405`) and its 33B H3 weights live on `b20z` and are referenced via `config.env`.

---

## Quick Start (Anyone with Repo + `ali` + `b20z`)

### 1. Configure SSH Aliases & Local `config.env`
Add your `ali` and `b20z` entries to `~/.ssh/config`, then create your local config:

```bash
git clone https://github.com/GGGengXXX/morphi-omp.git
cd morphi-omp
cp config.env.example config.env
# Edit config.env with your ALI_SSH_HOST, B20Z_SSH_HOST, and idle B20Z_GPUS
```

### 2. Preflight Check & Bootstrap Sync
```bash
./scripts/run_omp.sh check   # Verify GPUs, Isaac Sim, LeRobot, SolarRenderer & disk space
./scripts/run_omp.sh sync    # Upload scripts to ali & b20z + symlink persisted USD assets
```

### 3. Run End-to-End OMP Data Production
```bash
# Step A: Plan diverse XY + yaw layouts, run 480 Hz PhysX, and screen with 6 strict physics gates
./scripts/run_omp.sh sim batch1

# Step B: Render 1344x768 x 158-frame synchronized 3-view fisheye structure videos on ali
./scripts/run_omp.sh render-struct p004 p006 p008 p015 p017 p018

# Step C: Multi-GPU SolarRenderer 4-step photoreal synthesis on B20Z (uses idle B20Z_GPUS)
./scripts/run_omp.sh solar-render /path/to/real_ref_f1060_clean.png p004 p006 p008 p015 p017 p018

# Step D: Export LeRobot v3 dataset (448x448 @ 30 Hz, Mobile64 + 23D chunks) & verify with native pi0.5 loader
./scripts/run_omp.sh export /tmp/omp-mq03-v12/omp_prod/export_manifest_54.json omp-pi05-solar-54
```

---

## Multi-Scene Generalization (`--bind-first` Mode)

When synthesizing brand-new out-of-distribution environments (e.g., patterned luxury hotel carpet, polished marble lobby, evening dark walnut, business navy carpet, sunlit terracotta tiles, modern terrazzo mall):
1. Do **not** rely on a single static `frames=None` reference photo whose floor bottle positions disagree with `<Video 1>` Frame 0 — otherwise SolarRenderer suppresses or teleports the target bottle during the first ~1.5 seconds.
2. Instead, use **`policy_eval/omp_prod/make_exact_f0.py`** (~0.3 s/episode in pure OpenCV) to composite each episode's exact lying red-cap bottles at the **pixel-exact coordinates and yaw of `structure_<case>.mp4` Frame 0** onto a bottle-free scene canvas, then run **`batch_solar_multiscene_b20z.py`** with `"bind_first": true` (`frames=[0]`).
3. Verify temporal continuity with dense consecutive frame strips (`f = 0, 12, 24, 36, 48, 56, 68, 80, 96, 112, 128, 144`) before exporting.

---

## Verified Production Benchmarks

Measured on our 54-episode (`omp-pi05-solar-54`, **21,114 frames / 11m 42s @ 30 Hz / 162 video streams / 220 MB**) production run:
- **6-Gate 480 Hz PhysX Screening**: 54/54 passed (`lift > 41 cm`, `carry bilateral grip = 100%`, `elbow error < 22 deg`, `0 bin mesh intersections`, `final settle speed < 0.0023 m/s`, `0 arm/body collisions`).
- **Native Morphic LeRobot / π0.5 Loader Check**: 270/270 sampled frames across all 54 episodes decoded cleanly (`162/162` MP4 streams exact 391 frames @ 30 Hz `atol=1e-6`, `max_abs_action_error = 1.19e-7 < 3e-5`).
- **Measured Compute per Valid Episode**:
  - `ali` (NVIDIA L20): ~47 s PhysX+QC + ~69 s 3-view structure render = **~1.93 GPU-min/episode**
  - `b20z` (NVIDIA B20Z 183 GB): **~3.47 GPU-min/episode** (3-GPU wall clock ~1.15 min/episode; 8-GPU wall clock ~26 s/episode)
