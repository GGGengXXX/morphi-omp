"""Closed-loop execution of Morphic ground_trash pi0.5 policy on MQ03 in Isaac Sim."""
import argparse
import base64
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation, Slerp
from isaacsim import SimulationApp

ROOT = Path(__file__).resolve().parent
OMP_ROOT = ROOT.parent
SOURCE = OMP_ROOT / "ground_trash"
sys.path.insert(0, str(SOURCE))
from drop_geometry import BIN_PROFILE, HANDLE_RADIUS, SIDES, RATE, bottle_profiles, ring_points
from geometry import load as load_ground_trash, transforms

parser = argparse.ArgumentParser()
parser.add_argument("--experience", required=True)
parser.add_argument("--policy-url", default="http://127.0.0.1:18055/predict")
parser.add_argument("--cal-json", type=Path, default=OMP_ROOT / "pi05_omp/cal.json")
parser.add_argument(
    "--info-json",
    type=Path,
    default=Path("/mnt/workspace/zgx/omp/omp-pi05-4/dataset/meta/info.json"),
)
parser.add_argument("--bottle-mode", choices=("original", "near", "holdout"), default="original")
parser.add_argument("--start-frame", type=int, default=1060)
parser.add_argument("--task", default="酒店捡垃圾")
parser.add_argument("--duration-s", type=float, default=14.0)
parser.add_argument("--replan-steps", type=int, default=12)
parser.add_argument("--friction", type=float, default=1.2)
parser.add_argument("--bottle-col-scale", type=float, default=0.72, help="Radial compliance factor of hollow PET bottle collision hull vs 68mm visual mesh (matches real Rgrip~0.47)")
parser.add_argument("--tcp-z-offset-mm", type=float, default=0.0)
parser.add_argument("--out-dir", type=Path, default=ROOT / "rollout_original")
args = parser.parse_args()

app = SimulationApp(
    {"headless": True, "multi_gpu": False, "renderer": "RayTracedLighting", "sync_loads": True},
    experience=args.experience,
)


def pose9(m: np.ndarray) -> np.ndarray:
    return np.concatenate((m[..., :3, 3], m[..., :3, 0], m[..., :3, 1]), axis=-1)


def pose9_to_mat(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    r0 = v[3:6]
    r0 = r0 / (np.linalg.norm(r0) + 1e-12)
    r1 = v[6:9]
    r1 = r1 - np.dot(r0, r1) * r0
    r1 = r1 / (np.linalg.norm(r1) + 1e-12)
    r2 = np.cross(r0, r1)
    m = np.eye(4, dtype=np.float64)
    m[:3, 0] = r0
    m[:3, 1] = r1
    m[:3, 2] = r2
    m[:3, 3] = v[:3]
    return m


def se2_to_mat(xy_yaw: np.ndarray) -> np.ndarray:
    x, y, yaw = float(xy_yaw[0]), float(xy_yaw[1]), float(xy_yaw[2])
    c, s = np.cos(yaw), np.sin(yaw)
    m = np.eye(4, dtype=np.float64)
    m[0, 0], m[0, 1] = c, -s
    m[1, 0], m[1, 1] = s, c
    m[0, 3], m[1, 3] = x, y
    return m


def mat_to_se2(m: np.ndarray) -> np.ndarray:
    return np.array([m[0, 3], m[1, 3], np.arctan2(m[1, 0], m[0, 0])], dtype=np.float64)


def query_policy(url: str, images: dict[str, np.ndarray], state64: np.ndarray, task: str):
    payload = {
        "image_shape": [448, 448],
        "images": {k: base64.b64encode(np.ascontiguousarray(v, dtype=np.uint8).tobytes()).decode("ascii") for k, v in images.items()},
        "state64": state64.astype(float).tolist(),
        "task": task,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=60) as resp:
        out = json.loads(resp.read().decode("utf-8"))
    return (
        np.asarray(out["world_chunk"], dtype=np.float64),
        np.asarray(out["local_chunk"], dtype=np.float64),
        float(out["elapsed_ms"]),
    )


class WholeBodyKinematics:
    """Exact Product-of-Exponentials FK & damped-least-squares Whole-Body IK for MQ03."""

    JOINT_NAMES = (
        ["Waist1_Joint", "Waist2_Joint", "Waist3_Joint"]
        + [f"Larm{i}_Joint" for i in range(1, 8)]
        + [f"Rarm{i}_Joint" for i in range(1, 8)]
    )

    def __init__(self, stage, measured_data, tracks, ref_idx: int):
        from pxr import Gf, UsdPhysics

        self.arm_prefix = "/World/Robot/root_joint/"
        self.base_path = self.arm_prefix + "base_link"
        self.links = list(tracks.keys())
        base_ref = tracks[self.base_path][ref_idx]
        inv_base = np.linalg.inv(base_ref)

        # Reference transforms of all links in base_link frame
        self.link_in_base_ref = {p: inv_base @ tracks[p][ref_idx] for p in self.links}

        names = list(measured_data["names"])
        self.q_ref = np.array([measured_data["joints"][ref_idx, names.index(n)] for n in self.JOINT_NAMES], dtype=np.float64)

        self.j_types = []
        self.axes = []
        self.origins = []
        self.lower = []
        self.upper = []
        self.child_links = []

        for jname in self.JOINT_NAMES:
            prim = stage.GetPrimAtPath(self.arm_prefix + "joints/" + jname)
            assert prim.IsValid(), f"Missing joint prim {jname}"
            if prim.IsA(UsdPhysics.PrismaticJoint):
                jt = UsdPhysics.PrismaticJoint(prim)
                jtype = "prismatic"
                lo = float(jt.GetLowerLimitAttr().Get())
                hi = float(jt.GetUpperLimitAttr().Get())
            else:
                jt = UsdPhysics.RevoluteJoint(prim)
                jtype = "revolute"
                lo = float(np.deg2rad(jt.GetLowerLimitAttr().Get()))
                hi = float(np.deg2rad(jt.GetUpperLimitAttr().Get()))
            body0 = str(jt.GetBody0Rel().GetTargets()[0])
            body1 = str(jt.GetBody1Rel().GetTargets()[0])
            parent_in_base = inv_base @ tracks[body0][ref_idx]
            axis_token = jt.GetAxisAttr().Get()
            v = Gf.Vec3f(*np.eye(3)["XYZ".index(axis_token)])
            local_rot = jt.GetLocalRot0Attr().Get()
            axis_b = parent_in_base[:3, :3] @ np.array(local_rot.Transform(v), dtype=np.float64)
            axis_b /= np.linalg.norm(axis_b)
            local_pos = np.array(jt.GetLocalPos0Attr().Get(), dtype=np.float64)
            origin_b = (parent_in_base @ np.r_[local_pos, 1.0])[:3]
            self.j_types.append(jtype)
            self.axes.append(axis_b)
            self.origins.append(origin_b)
            self.lower.append(lo)
            self.upper.append(hi)
            self.child_links.append(body1)

        self.axes = np.asarray(self.axes, dtype=np.float64)
        self.origins = np.asarray(self.origins, dtype=np.float64)
        self.lower = np.asarray(self.lower, dtype=np.float64)
        self.upper = np.asarray(self.upper, dtype=np.float64)

        # Map each link path to its ancestor chain of joint indices (0..16)
        self.link_ancestors = {}
        for path in self.links:
            name = path.rsplit("/", 1)[-1]
            if name in ("base_link",) or name.startswith(("turn", "tire")):
                anc = []
            elif name == "waist01_link":
                anc = [0]
            elif name == "waist02_link":
                anc = [0, 1]
            elif name in ("waist03_link", "head01_link", "head02_link", "Larm00_link", "Rarm00_link", "Larm_base_link", "Rarm_base_link"):
                anc = [0, 1, 2]
            elif name.startswith("Larm") and name.endswith("_Link") and name[4:-5].isdigit():
                k = int(name[4:-5])
                anc = [0, 1, 2] + list(range(3, 3 + k))
            elif name == "Lgripper_Link" or "/Native_left/" in path:
                anc = [0, 1, 2] + list(range(3, 10))
            elif name.startswith("Rarm") and name.endswith("_Link") and name[4:-5].isdigit():
                k = int(name[4:-5])
                anc = [0, 1, 2] + list(range(10, 10 + k))
            elif name == "Rgripper_Link" or "/Native_right/" in path:
                anc = [0, 1, 2] + list(range(10, 17))
            else:
                raise ValueError(f"Unmapped link {path}")
            self.link_ancestors[path] = anc

        # Verify FK accuracy against another recorded frame (grasp frame)
        check_idx = min(len(measured_data["frames"]) - 1, ref_idx + 80)
        q_chk = np.array([measured_data["joints"][check_idx, names.index(n)] for n in self.JOINT_NAMES], dtype=np.float64)
        fk_chk = self.fk_all(tracks[self.base_path][check_idx], q_chk)
        err_r = np.linalg.norm(fk_chk[self.arm_prefix + "Rgripper_Link"][:3, 3] - tracks[self.arm_prefix + "Rgripper_Link"][check_idx, :3, 3])
        err_l = np.linalg.norm(fk_chk[self.arm_prefix + "Lgripper_Link"][:3, 3] - tracks[self.arm_prefix + "Lgripper_Link"][check_idx, :3, 3])
        err_h = np.linalg.norm(fk_chk[self.arm_prefix + "head01_link"][:3, 3] - tracks[self.arm_prefix + "head01_link"][check_idx, :3, 3])
        print(f"[WBK] FK verification vs measured frame {check_idx}: R={err_r*1000:.2f}mm, L={err_l*1000:.2f}mm, Head={err_h*1000:.2f}mm", flush=True)
        assert err_r < 0.005 and err_l < 0.005 and err_h < 0.005, f"FK mismatch: R={err_r}, L={err_l}, H={err_h}"

    def _joint_pivots(self, q: np.ndarray) -> np.ndarray:
        dq = q - self.q_ref
        pivots = np.broadcast_to(np.eye(4), (len(q), 4, 4)).copy()
        # Joint 0 is prismatic
        pivots[0, :3, 3] = self.axes[0] * dq[0]
        # Joints 1..16 are revolute
        rots = Rotation.from_rotvec(self.axes[1:] * dq[1:, None]).as_matrix()
        pivots[1:, :3, :3] = rots
        pivots[1:, :3, 3] = self.origins[1:] - np.einsum("nij,nj->ni", rots, self.origins[1:])
        return pivots

    def fk_flanges_in_base(self, q: np.ndarray):
        pivots = self._joint_pivots(q)
        w = pivots[0] @ pivots[1] @ pivots[2]
        lm = w.copy()
        for j in range(3, 10):
            lm = lm @ pivots[j]
        rm = w.copy()
        for j in range(10, 17):
            rm = rm @ pivots[j]
        l_flange = lm @ self.link_in_base_ref[self.arm_prefix + "Lgripper_Link"]
        r_flange = rm @ self.link_in_base_ref[self.arm_prefix + "Rgripper_Link"]
        return l_flange, r_flange

    def fk_all(self, base_world: np.ndarray, q: np.ndarray) -> dict[str, np.ndarray]:
        pivots = self._joint_pivots(q)
        # Precompute chain products
        w0 = pivots[0]
        w1 = w0 @ pivots[1]
        w2 = w1 @ pivots[2]
        l_chain = [w2]
        for j in range(3, 10):
            l_chain.append(l_chain[-1] @ pivots[j])
        r_chain = [w2]
        for j in range(10, 17):
            r_chain.append(r_chain[-1] @ pivots[j])

        out = {}
        for path in self.links:
            anc = self.link_ancestors[path]
            if not anc:
                m_base = self.link_in_base_ref[path]
            elif anc[-1] == 0:
                m_base = w0 @ self.link_in_base_ref[path]
            elif anc[-1] == 1:
                m_base = w1 @ self.link_in_base_ref[path]
            elif anc[-1] == 2:
                m_base = w2 @ self.link_in_base_ref[path]
            elif 3 <= anc[-1] <= 9:
                m_base = l_chain[anc[-1] - 2] @ self.link_in_base_ref[path]
            else:
                m_base = r_chain[anc[-1] - 9] @ self.link_in_base_ref[path]
            out[path] = base_world @ m_base
        return out

    def solve_ik(
        self,
        base_world: np.ndarray,
        target_left_flange_world: np.ndarray,
        target_right_flange_world: np.ndarray,
        q_prev: np.ndarray,
        q_prior: np.ndarray,
    ):
        inv_base = np.linalg.inv(base_world)
        tl = inv_base @ target_left_flange_world
        tr = inv_base @ target_right_flange_world
        tl_p, tl_rt = tl[:3, 3], tl[:3, :3].T
        tr_p, tr_rt = tr[:3, 3], tr[:3, :3].T

        smooth_w = np.array([0.08, 0.05, 0.05] + [0.025] * 7 + [0.025] * 7, dtype=np.float64)
        prior_w = np.array([0.25, 0.012, 0.012] + [0.006, 0.006, 0.006, 0.018, 0.006, 0.006, 0.006] * 2, dtype=np.float64)

        def residual(q):
            lf, rf = self.fk_flanges_in_base(q)
            lp_err = lf[:3, 3] - tl_p
            lo_err = 0.18 * Rotation.from_matrix(lf[:3, :3] @ tl_rt).as_rotvec()
            rp_err = rf[:3, 3] - tr_p
            ro_err = 0.18 * Rotation.from_matrix(rf[:3, :3] @ tr_rt).as_rotvec()
            # Exact MQ03 WBC waist pitch coupling fitted from real measured.npz (slope -0.6114, anchored at q_prior):
            # 0 deg discontinuity at t=0, matches real W3=+33 deg at grasp (W2=-51 deg).
            desired_w3 = q_prior[2] + (-0.6114) * (q[1] - q_prior[1])
            waist_couple = np.array([0.08 * (q[2] - desired_w3)], dtype=np.float64)
            return np.concatenate([
                lp_err, lo_err, rp_err, ro_err,
                waist_couple,
                smooth_w * (q - q_prev),
                prior_w * (q - q_prior),
            ])

        x0 = np.clip(q_prev, self.lower + 1e-4, self.upper - 1e-4)
        res = least_squares(residual, x0, bounds=(self.lower, self.upper), max_nfev=35, xtol=1e-4, ftol=1e-4)
        q_sol = res.x
        lf, rf = self.fk_flanges_in_base(q_sol)
        err_l = float(np.linalg.norm(lf[:3, 3] - tl_p))
        err_r = float(np.linalg.norm(rf[:3, 3] - tr_p))
        return q_sol, err_l, err_r


def run():
    import cv2
    import omni.replicator.core as rep
    import omni.usd
    from isaacsim.core.api import SimulationContext
    from isaacsim.core.prims import Articulation
    from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics, UsdShade

    cv2.setNumThreads(1)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Load calibration, T_flange_tcp, and ground_trash reference data
    calibration = json.loads(args.cal_json.read_text())
    info = json.loads(args.info_json.read_text())
    T_flange_tcp = np.asarray(info["mobile_manipulation_64_conversion"]["T_flange_tcp"], dtype=np.float64)
    T_tcp_flange = np.linalg.inv(T_flange_tcp)
    source_meta = json.loads((SOURCE / "source.json").read_text())
    T_head_cam_from_head01 = np.linalg.inv(np.asarray(source_meta["cameras"]["head"]["T_camera_link"]["T_target_source"], dtype=np.float64))

    measured_data, tracks, _, _ = load_ground_trash()
    source_frames = measured_data["frames"]
    # Start at requested source frame (1060 = t=0 of retarget_pick episodes)
    start_idx = int(np.where(source_frames == args.start_frame)[0][0])

    # Open reconstructed hotel room + MQ03 scene (edit in memory only, never Save())
    ctx = omni.usd.get_context()
    assert ctx.open_stage(str(SOURCE / "replay.usda"))
    for _ in range(10):
        app.update()
    stage = ctx.get_stage()
    stage.SetEditTarget(stage.GetRootLayer())

    # Build exact Whole-Body Kinematics
    wbk = WholeBodyKinematics(stage, measured_data, tracks, ref_idx=start_idx)
    q_init = wbk.q_ref.copy()
    base_init = tracks[wbk.base_path][start_idx].copy()
    chassis_0 = base_init.copy()
    ref_from_world = np.linalg.inv(chassis_0)

    # Record per-link visual scale from replay.usda before overwriting transforms
    cache0 = UsdGeom.XformCache(float(start_idx))
    link_scales = {}
    link_ops = {}
    for path in wbk.links:
        prim = stage.GetPrimAtPath(path)
        sc = tuple(Gf.Transform(cache0.GetLocalToWorldTransform(prim)).GetScale())
        link_scales[path] = np.array(sc, dtype=np.float64)
        xf = UsdGeom.Xformable(prim)
        op = xf.MakeMatrixXform()
        xf.SetResetXformStack(True)
        link_ops[path] = op

    def set_visual_pose(prim_or_op, mat: np.ndarray, scale=None):
        m = mat.copy()
        if scale is not None:
            m[:3, :3] *= scale
        val = Gf.Matrix4d(m.T.tolist())
        if isinstance(prim_or_op, UsdGeom.XformOp):
            prim_or_op.Set(val)
        else:
            xf = UsdGeom.Xformable(prim_or_op)
            op = xf.MakeMatrixXform()
            xf.SetResetXformStack(True)
            op.Set(val)

    # Clear time samples on root layer in memory (never saved) so default values drive live visuals
    def clear_time_samples(path):
        prim = stage.GetPrimAtPath(path)
        for attr in prim.GetAttributes():
            if attr.GetNumTimeSamples() > 0:
                attr.Clear()

    for path in wbk.links + ["/World/PickedBottle", "/World/Bin", "/World/BinHandle", "/World/HeadReplay"]:
        clear_time_samples(path)
    # Switch back to session layer for all physics/scene additions (matching test_physx.py)
    stage.SetEditTarget(stage.GetSessionLayer())
    # Ensure /World/Robot is 100% visual-only (un-instance recursively, then deactivate all joints/colliders)
    robot_root = stage.GetPrimAtPath("/World/Robot")
    for _ in range(5):
        insts = [p for p in Usd.PrimRange(robot_root) if p.IsInstance()]
        if not insts:
            break
        for p in insts:
            p.SetInstanceable(False)
    for prim in list(Usd.PrimRange(robot_root)):
        if not prim.IsValid() or not prim.IsActive():
            continue
        if prim.IsA(UsdPhysics.Joint) or prim.GetName().lower() in ("collision", "collisions", "colliders"):
            prim.SetActive(False)
            continue
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            UsdPhysics.ArticulationRootAPI(prim).CreateArticulationEnabledAttr(False)
    # Also disable any physics APIs on the visual /World/PickedBottle and /World/Bin (our /World/Sim* handles physics)
    for vis_path in ("/World/PickedBottle", "/World/Bin", "/World/BinHandle"):
        vp = stage.GetPrimAtPath(vis_path)
        if vp.IsValid():
            for prim in Usd.PrimRange(vp):
                if prim.HasAPI(UsdPhysics.CollisionAPI):
                    UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
                if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                    UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
    # Re-create clean single matrix xform ops on links after clearing time samples
    stage.SetEditTarget(stage.GetRootLayer())
    for path in wbk.links:
        xf = UsdGeom.Xformable(stage.GetPrimAtPath(path))
        xf.ClearXformOpOrder()
        link_ops[path] = xf.MakeMatrixXform()
        xf.SetResetXformStack(True)
    stage.SetEditTarget(stage.GetSessionLayer())

    # Re-establish visual handles
    def reset_op(path):
        xf = UsdGeom.Xformable(stage.GetPrimAtPath(path))
        xf.ClearXformOpOrder()
        op = xf.MakeMatrixXform()
        xf.SetResetXformStack(True)
        return op

    bottle_vis_op = reset_op("/World/PickedBottle")
    bin_vis_op = reset_op("/World/Bin")
    head_vis_op = reset_op("/World/HeadReplay")
    handle_curve = UsdGeom.BasisCurves(stage.GetPrimAtPath("/World/BinHandle"))

    # Load bin offset & bottle geometry from retarget_pick/near/plan.npz
    ref_plan = np.load(OMP_ROOT / "retarget_pick/near/plan.npz")
    floor_z = float(ref_plan["floor_z"])
    bottle_len = float(ref_plan["length"])
    if args.bottle_mode == "original":
        bottle_init_mat = ref_plan["original"].copy()
    elif args.bottle_mode == "near":
        bottle_init_mat = ref_plan["initial"].copy()
    else:
        bottle_init_mat = np.load(OMP_ROOT / "retarget_pick/holdout/plan.npz")["initial"].copy()

    # Compute rigid offset between left gripper pad midpoint and bin/handle
    left_mid_0 = 0.5 * (
        tracks["/World/Robot/Native_left/Links/pos_pad"][start_idx, :3, 3]
        + tracks["/World/Robot/Native_left/Links/neg_pad"][start_idx, :3, 3]
    )
    bin_offset_from_left_mid = ref_plan["bin_path"][0] - left_mid_0
    handle_offset_from_bin = ref_plan["handle_path"][0] - ref_plan["bin_path"][0]

    # Configure PhysX scene (480 Hz + CCD, identical to planned_pick/execute.py)
    phys_prim = stage.GetPrimAtPath("/World/PhysicsScene")
    if not phys_prim.IsValid():
        UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
        phys_prim = stage.GetPrimAtPath("/World/PhysicsScene")
    physics = PhysxSchema.PhysxSceneAPI.Apply(phys_prim)
    physics.CreateEnableCCDAttr(True)
    physics.CreateTimeStepsPerSecondAttr(RATE)

    material = UsdShade.Material.Define(stage, "/World/SimBottleMaterial")
    contact = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    contact.CreateStaticFrictionAttr(float(args.friction))
    contact.CreateDynamicFrictionAttr(float(args.friction * 0.85))
    contact.CreateRestitutionAttr(0.03)
    # Invisible render shader for collision proxy hulls (keeps purpose=default & visibility=inherited so PhysX never skips them)
    from pxr import Sdf
    clear_mat = UsdShade.Material.Define(stage, "/World/ClearProxyMat")
    clear_sh = UsdShade.Shader.Define(stage, "/World/ClearProxyMat/Surface")
    clear_sh.CreateIdAttr("UsdPreviewSurface")
    clear_sh.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(0.0)
    clear_sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
    clear_mat.CreateSurfaceOutput().ConnectToSource(clear_sh.ConnectableAPI(), "surface")

    def make_convex(path: str, points: np.ndarray, visible: bool = False):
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
        if not visible:
            UsdGeom.Imageable(mesh.GetPrim()).MakeInvisible()

    def make_xform(path: str, pose: np.ndarray, visible: bool = False):
        xf = UsdGeom.Xform.Define(stage, path)
        xf.AddTransformOp().Set(Gf.Matrix4d(pose.T.tolist()))
        return xf.GetPrim()

    # Re-activate /World/Floor from preview.usda (top at z=-0.577).
    # When hollow PET bottle collision radius is scaled by bottle_col_scale (<1.0) to model wall compliance,
    # raise the invisible collision floor by (1 - scale) * 0.0345 m so the 68mm visual bottle rests flush on the carpet.
    col_scale = float(args.bottle_col_scale)
    floor_comp_z = (1.0 - col_scale) * 0.0345
    floor_prim = stage.GetPrimAtPath("/World/Floor")
    floor_prim.SetActive(True)
    UsdGeom.Imageable(floor_prim).MakeInvisible()
    floor_prim.GetAttribute("xformOp:translate").Set(Gf.Vec3d(0.0, 0.0, floor_z - 0.0105 + floor_comp_z))
    fcol = PhysxSchema.PhysxCollisionAPI.Apply(floor_prim)
    fcol.CreateContactOffsetAttr(0.0015)
    fcol.CreateRestOffsetAttr(0.0001)
    UsdShade.MaterialBindingAPI.Apply(floor_prim).Bind(material, materialPurpose="physics")

    # Invisible PhysX kinematic Bin collider
    bin_init_pose = np.eye(4)
    bin_init_pose[:3, 3] = left_mid_0 + bin_offset_from_left_mid
    sim_bin_prim = make_xform("/World/SimBin", bin_init_pose, visible=False)
    UsdPhysics.RigidBodyAPI.Apply(sim_bin_prim).CreateKinematicEnabledAttr(True)
    shell_margin = 0.003
    ring = np.arange(SIDES) * 2 * np.pi / SIDES
    for i in range(SIDES):
        profile = BIN_PROFILE[1:6].copy()
        for j in (-1, -2):
            r, z = profile[j]
            profile[j] = (r - shell_margin, z + shell_margin)
        make_convex(f"/World/SimBin/Wall{i}", ring_points(profile, ring[[i, (i + 1) % SIDES]]))
    make_convex("/World/SimBin/Floor", ring_points([(0.084, -0.22), (0.080, -0.205 + shell_margin)], ring))
    for i, (a, b) in enumerate(zip(handle_offset_from_bin, handle_offset_from_bin[1:])):
        axis = b - a
        u = np.cross(axis, [0.0, 0.0, 1.0])
        u /= np.linalg.norm(u)
        v = np.cross(axis, u)
        v /= np.linalg.norm(v)
        circle = (u * np.cos(ring[:, None]) + v * np.sin(ring[:, None])) * (HANDLE_RADIUS + 0.0008)
        make_convex(f"/World/SimBin/Handle{i}", np.vstack([a + circle, b + circle]))

    # Invisible PhysX dynamic Bottle
    sim_bottle_prim = make_xform("/World/SimBottle", bottle_init_mat, visible=False)
    UsdPhysics.RigidBodyAPI.Apply(sim_bottle_prim)
    pxb = PhysxSchema.PhysxRigidBodyAPI.Apply(sim_bottle_prim)
    pxb.CreateEnableCCDAttr(True)
    pxb.CreateSolverPositionIterationCountAttr(64)
    pxb.CreateSolverVelocityIterationCountAttr(12)
    PhysxSchema.PhysxContactReportAPI.Apply(sim_bottle_prim).CreateThresholdAttr(0)
    bprof = [(r * col_scale / np.cos(np.pi / 32), z) for part in bottle_profiles(bottle_len).values() for r, z in part]
    make_convex("/World/SimBottle/Hull", ring_points(bprof, np.arange(32) * 2 * np.pi / 32))
    bmass = UsdPhysics.MassAPI.Apply(sim_bottle_prim)
    bmass.CreateMassAttr(0.03)
    bmass.CreateCenterOfMassAttr(Gf.Vec3f(0, 0, -bottle_len * 0.53))
    ixy = 0.03 * (3 * 0.034 ** 2 + bottle_len ** 2) / 12
    bmass.CreateDiagonalInertiaAttr(Gf.Vec3f(ixy, ixy, 0.015 * 0.034 ** 2))

    # Invisible articulated PhysX Right Native Gripper mounted kinematically to Rgripper_Link
    fk_0 = wbk.fk_all(base_init, q_init)
    wrist_0 = fk_0["/World/Robot/Native_right/Links/base"]
    T_flange_to_gripbase = np.linalg.inv(fk_0[wbk.arm_prefix + "Rgripper_Link"]) @ wrist_0

    sim_mount_prim = make_xform("/World/SimMount", wrist_0, visible=False)
    UsdPhysics.RigidBodyAPI.Apply(sim_mount_prim).CreateKinematicEnabledAttr(True)
    sim_grip_prim = make_xform("/World/SimGripper", wrist_0, visible=False)
    sim_grip_prim.GetReferences().AddReference(
        str(OMP_ROOT / "assets/morphic-v1.2-native-gripper/inputs/gripper/NativeGripper0916Right.usda")
    )
    # Hide ONLY the visual geometry of /World/SimGripper (leaving its PhysX colliders intact);
    # /World/Robot/Native_right/Links/* renders the live PhysX link transforms synced every frame.
    for prim in Usd.PrimRange(sim_grip_prim):
        if prim.GetName() == "Visual":
            UsdGeom.Imageable(prim).MakeInvisible()
    fjoint = UsdPhysics.FixedJoint.Define(stage, "/World/SimWristMount")
    fjoint.CreateBody0Rel().SetTargets(["/World/SimMount"])
    fjoint.CreateBody1Rel().SetTargets(["/World/SimGripper/Links/base"])
    fjoint.CreateExcludeFromArticulationAttr(True)

    # Start PhysX simulation BEFORE creating Replicator render products (matches verified test_physx.py)
    sim = SimulationContext(
        physics_dt=1.0 / RATE,
        rendering_dt=1.0 / 30.0,
        stage_units_in_meters=1.0,
        physics_prim_path="/World/PhysicsScene",
        backend="numpy",
    )
    sim.initialize_physics()
    sim.play()

    rig = Articulation("/World/SimGripper/Links/base")
    rig.initialize()
    view_rig = rig._physics_view
    grip_link_paths = [p.replace("/World/SimGripper", "/World/Robot/Native_right") for p in view_rig.link_paths[0]]
    screw_idx = np.array([next(i for i, p in enumerate(view_rig.dof_paths[0]) if p.endswith("/screw"))])
    bottle_view = sim.physics_sim_view.create_rigid_body_view("/World/SimBottle")
    bin_view = sim.physics_sim_view.create_rigid_body_view("/World/SimBin")
    mount_view = sim.physics_sim_view.create_rigid_body_view("/World/SimMount")
    pad_contacts = [
        sim.physics_sim_view.create_rigid_contact_view(f"/World/SimGripper/Links/{side}_pad", ["/World/SimBottle"])
        for side in ("pos", "neg")
    ]
    one = np.array([0], dtype=np.int32)

    # Settle bottle on floor before t=0
    mount_pos0 = wrist_0[:3, 3]
    mount_quat0 = Rotation.from_matrix(wrist_0[:3, :3]).as_quat()
    bin_quat0 = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    open_screw = np.array([[np.pi]], dtype=np.float32)
    for step in range(-2 * RATE, 0):
        if step == -RATE // 4:
            settled = bottle_view.get_transforms().copy()
            grasp = (transforms(settled[0]) @ np.array([0, 0, -0.092, 1]))[:3]
            desired = (bottle_init_mat @ np.array([0, 0, -0.092, 1]))[:3]
            settled[0, :2] += desired[:2] - grasp[:2]
            bottle_view.set_transforms(settled, one)
            bottle_view.set_velocities(np.zeros((1, 6), np.float32), one)
        mount_view.set_kinematic_targets(np.array([[*mount_pos0, *mount_quat0]], dtype=np.float32), one)
        bin_view.set_kinematic_targets(np.array([[*bin_init_pose[:3, 3], *bin_quat0]], dtype=np.float32), one)
        rig.set_joint_position_targets(open_screw, joint_indices=screw_idx)
        sim.step(render=False)

    bottle_start_z = float(transforms(bottle_view.get_transforms()[0])[2, 3])
    print(f"[ClosedLoop] Bottle settled at z={bottle_start_z:.4f}m (floor={floor_z:.4f}m), starting rollout ({args.duration_s}s @ 30Hz, replan every {args.replan_steps} steps)", flush=True)
    assert abs(bottle_start_z - floor_z) < 0.12, f"Bottle fell through floor! z={bottle_start_z}"

    # Update initial visual poses and attach Replicator cameras AFTER PhysX settles cleanly
    def update_visuals(fk_links, grip_link_mats, bottle_mat, bin_pos_xyz):
        for path, mat in fk_links.items():
            if path in grip_link_mats:
                set_visual_pose(link_ops[path], grip_link_mats[path], link_scales[path])
            else:
                set_visual_pose(link_ops[path], mat, link_scales[path])
        head_cam_usd = fk_links[wbk.arm_prefix + "head01_link"] @ T_head_cam_from_head01 @ np.diag([1.0, -1.0, -1.0, 1.0])
        set_visual_pose(head_vis_op, head_cam_usd)
        set_visual_pose(bottle_vis_op, bottle_mat)
        bm = np.eye(4)
        bm[:3, 3] = bin_pos_xyz
        set_visual_pose(bin_vis_op, bm)
        h_pts = bin_pos_xyz[None, :] + handle_offset_from_bin
        handle_curve.GetPointsAttr().Set([Gf.Vec3f(*map(float, p)) for p in h_pts])

    update_visuals(fk_0, {}, transforms(bottle_view.get_transforms()[0]), bin_init_pose[:3, 3])

    # Define the 3 calibrated fisheye policy cameras + 1 Overview camera
    policy_streams = {}
    for view in ("head", "left", "right"):
        cal = calibration[view]["intr"]["calibration"]
        bounds = (152, 1048, 512, 1408) if view == "head" else (230, 1030, 560, 1360)
        y, x = np.indices((448, 448), dtype=float)
        y = bounds[0] + (y + 0.5) * (bounds[1] - bounds[0]) / 448 - 0.5
        x = bounds[2] + (x + 0.5) * (bounds[3] - bounds[2]) / 448 - 0.5
        K = np.asarray(cal["k"])
        xd, yd = (x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1]
        a, b, c, d, p1, p2 = cal["d"]
        u, v = xd.copy(), yd.copy()
        for _ in range(24):
            r = u * u + v * v
            s = 1 + r * (a + r * (b + r * (c + r * d)))
            u, v = (xd - 2 * p1 * u * v - p2 * (r + 2 * u * u)) / s, (yd - p1 * (r + 2 * v * v) - 2 * p2 * u * v) / s
        xi = cal["omni_xi"]
        q_val = (xi + np.sqrt(1 + (1 - xi * xi) * (u * u + v * v))) / (1 + u * u + v * v)
        rays = np.stack((u * q_val / (q_val - xi), v * q_val / (q_val - xi)))
        size = 512
        focal = (size / 2 - 2) / np.abs(rays).max()
        maps = (rays * focal + (size - 1) / 2).astype(np.float32)

        parent = "/World/HeadReplay" if view == "head" else f"/World/Robot/root_joint/{'L' if view == 'left' else 'R'}gripper_Link"
        cam = UsdGeom.Camera.Define(stage, parent + "/PolicyOptical")
        cam.CreateHorizontalApertureAttr(36)
        cam.CreateVerticalApertureAttr(36)
        cam.CreateFocalLengthAttr(float(focal * 36 / size))
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.008, 70))
        local = np.eye(4)
        if view != "head":
            ext = next(t["T_target_source"] for t in calibration[view]["extr"] if t["target_frame"] == "camera4")
            local = np.linalg.inv(ext) @ np.diag([1.0, -1.0, -1.0, 1.0])
            local = np.diag([*np.reciprocal(link_scales[parent]), 1.0]) @ local
        cam.MakeMatrixXform().Set(Gf.Matrix4d(local.T.tolist()))
        prod = rep.create.render_product(str(cam.GetPath()), (size, size))
        rd = rep.AnnotatorRegistry.get_annotator("rgb")
        rd.attach(prod)
        policy_streams[view] = (prod, rd, maps)

    # Third-person overview camera
    ov_cam = UsdGeom.Camera.Define(stage, "/World/PolicyOverview")
    ov_cam.CreateHorizontalApertureAttr(36)
    ov_cam.CreateVerticalApertureAttr(36)
    ov_cam.CreateFocalLengthAttr(32)
    ov_cam.CreateClippingRangeAttr(Gf.Vec2f(0.02, 70))
    ov_mat = Gf.Matrix4d().SetLookAt(Gf.Vec3d(1.85, -1.20, 0.85), Gf.Vec3d(0.45, -0.05, -0.08), Gf.Vec3d(0, 0, 1)).GetInverse()
    ov_cam.MakeMatrixXform().Set(ov_mat)
    ov_prod = rep.create.render_product(str(ov_cam.GetPath()), (640, 448))
    ov_rd = rep.AnnotatorRegistry.get_annotator("rgb")
    ov_rd.attach(ov_prod)

    # Helper to read current gripper state & link transforms
    def get_grip_links_and_open():
        tfs = transforms(view_rig.get_link_transforms()[0])
        gmap = {p: tfs[i] for i, p in enumerate(grip_link_paths)}
        base_m = gmap["/World/Robot/Native_right/Links/base"]
        slider_m = gmap["/World/Robot/Native_right/Links/slider"]
        nut = float((np.linalg.inv(base_m) @ slider_m)[1, 3])
        r_open = float(np.clip((0.008 - nut) / 0.020, 0.0, 1.0))
        return gmap, r_open

    def build_state64(base_world, q_cur, fk_links, r_open_meas, l_open_meas=0.0):
        st = np.zeros(64, dtype=np.float32)
        chassis_ref = ref_from_world @ base_world
        st[61:64] = [chassis_ref[0, 3], chassis_ref[1, 3], np.arctan2(chassis_ref[1, 0], chassis_ref[0, 0])]
        head_cv_world = fk_links[wbk.arm_prefix + "head01_link"] @ T_head_cam_from_head01
        head_ref = ref_from_world @ head_cv_world
        h9 = pose9(head_ref)
        st[1:10] = h9
        st[27:36] = h9
        l_tcp_ref = ref_from_world @ fk_links[wbk.arm_prefix + "Lgripper_Link"] @ T_flange_tcp
        r_tcp_ref = ref_from_world @ fk_links[wbk.arm_prefix + "Rgripper_Link"] @ T_flange_tcp
        st[10:19] = pose9(l_tcp_ref)
        st[36:45] = pose9(r_tcp_ref)
        st[19:26] = q_cur[3:10]
        st[45:52] = q_cur[10:17]
        st[0] = l_open_meas
        st[26] = r_open_meas
        return st

    import carb.settings
    carb_settings = carb.settings.get_settings()

    def capture_views(warmup_renders: int = 2):
        # Disable Kit auto-physics while Replicator steps the renderer so:
        # 1) PhysX NEVER steps at a coarse 30Hz dt during rendering, AND
        # 2) timeline stays PLAYING (sim.is_playing() == True) for 480 Hz sim.step(render=False).
        carb_settings.set("/app/player/playSimulations", False)
        try:
            for attempt in range(6):
                rep.orchestrator.step(
                    rt_subframes=warmup_renders if attempt == 0 else 2,
                    delta_time=0.0,
                    pause_timeline=False,
                )
                if all(rd.get_data().ndim == 3 for _, rd, _ in policy_streams.values()) and ov_rd.get_data().ndim == 3:
                    break
        finally:
            carb_settings.set("/app/player/playSimulations", True)
        assert sim.is_playing(), "Timeline unexpectedly paused after Replicator render!"
        imgs = {}
        for view, (_, rd, maps) in policy_streams.items():
            raw = rd.get_data()[:, :, :3]
            imgs[view] = cv2.remap(raw, maps[0], maps[1], cv2.INTER_LINEAR)
        ov = ov_rd.get_data()[:, :, :3].copy()
        return imgs, ov

    # Set up MP4 video writer: 640x448 overview on left + 3 stacked/grid 224x224 policy views on right = 1088x448
    vid_w, vid_h = 640 + 448, 448
    video_path = args.out_dir / "policy-rollout.mp4"
    writer = subprocess.Popen(
        [
            "ffmpeg", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{vid_w}x{vid_h}", "-r", "30", "-i", "-",
            "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(video_path),
        ],
        stdin=subprocess.PIPE,
    )

    total_steps = int(round(args.duration_s * 30))
    substeps_per_frame = RATE // 30  # 16 substeps at 480 Hz

    q_cur = q_init.copy()
    base_cur = base_init.copy()
    fk_cur = fk_0
    r_cmd_cur = 1.0
    action_chunk = None
    chunk_ptr = 0

    max_lift_m = 0.0
    bilateral_steps = 0
    ik_err_r_list = []
    ik_err_l_list = []
    replan_logs = []
    bottle_z_hist = []

    for step_idx in range(total_steps):
        gmap, r_open_meas = get_grip_links_and_open()
        bottle_mat = transforms(bottle_view.get_transforms()[0])
        left_mid_cur = 0.5 * (
            fk_cur["/World/Robot/Native_left/Links/pos_pad"][:3, 3]
            + fk_cur["/World/Robot/Native_left/Links/neg_pad"][:3, 3]
        )
        bin_pos_cur = left_mid_cur + bin_offset_from_left_mid
        update_visuals(fk_cur, gmap, bottle_mat, bin_pos_cur)

        imgs, ov = capture_views(warmup_renders=8 if step_idx == 0 else 2)

        # Replan every `replan_steps`
        if action_chunk is None or chunk_ptr >= args.replan_steps or chunk_ptr >= len(action_chunk):
            state64 = build_state64(base_cur, q_cur, fk_cur, r_open_meas)
            world_chunk, local_chunk, ms = query_policy(args.policy_url, imgs, state64, args.task)
            action_chunk = world_chunk
            chunk_ptr = 0
            replan_logs.append(
                {
                    "step": step_idx,
                    "t_s": round(step_idx / 30.0, 3),
                    "infer_ms": round(ms, 1),
                    "r_open_meas": round(r_open_meas, 3),
                    "r_grip_pred_0": round(float(world_chunk[0, 10]), 3),
                    "r_grip_pred_10": round(float(world_chunk[min(10, len(world_chunk)-1), 10]), 3),
                    "base_cur": np.round(mat_to_se2(ref_from_world @ base_cur), 3).tolist(),
                    "base_pred_10": np.round(world_chunk[min(10, len(world_chunk)-1), 20:23], 3).tolist(),
                    "r_tcp_cur": np.round(state64[36:39], 3).tolist(),
                    "r_tcp_pred_10": np.round(world_chunk[min(10, len(world_chunk)-1), 11:14], 3).tolist(),
                    "bottle_z_cm": round((float(bottle_mat[2, 3]) - bottle_start_z) * 100.0, 2),
                }
            )
            grip_base_err_mm = float(
                np.linalg.norm(
                    gmap["/World/Robot/Native_right/Links/base"][:3, 3]
                    - (fk_cur[wbk.arm_prefix + "Rgripper_Link"] @ T_flange_to_gripbase)[:3, 3]
                )
                * 1000.0
            )
            print(
                f"[t={step_idx/30:4.2f}s] replan {ms:5.1f}ms | R_grip meas={r_open_meas:.2f} pred0={world_chunk[0,10]:.2f} pred10={world_chunk[10,10]:.2f} | "
                f"R_tcp cur={np.round(state64[36:39],3)} -> p10={np.round(world_chunk[10,11:14],3)} | "
                f"base={np.round(mat_to_se2(ref_from_world @ base_cur),3)} -> {np.round(world_chunk[10,20:23],3)} | "
                f"waist2={np.degrees(q_cur[1]):.1f}deg | grip_err={grip_base_err_mm:.1f}mm | lift={(float(bottle_mat[2,3])-bottle_start_z)*100:+.1f}cm",
                flush=True,
            )

        # Compose visualization frame: left=Overview (640x448), right=2x2 grid (Head, Right Wrist, Left Wrist, Telemetry)
        canvas = np.zeros((vid_h, vid_w, 3), dtype=np.uint8)
        canvas[:, :640] = ov
        canvas[:224, 640:864] = cv2.resize(imgs["head"], (224, 224))
        canvas[:224, 864:1088] = cv2.resize(imgs["right"], (224, 224))
        canvas[224:448, 640:864] = cv2.resize(imgs["left"], (224, 224))
        # Telemetry panel bottom-right
        panel = canvas[224:448, 864:1088]
        panel[:] = (22, 24, 28)
        lift_cm = (float(bottle_mat[2, 3]) - bottle_start_z) * 100.0
        lines = [
            f"t = {step_idx/30:5.2f} s",
            f"mode: {args.bottle_mode}",
            f"replan: every {args.replan_steps} st",
            f"R_grip cmd: {r_cmd_cur:.2f}",
            f"R_grip meas: {r_open_meas:.2f}",
            f"Waist2: {np.degrees(q_cur[1]):5.1f} deg",
            f"Bottle lift: {lift_cm:+5.1f} cm",
        ]
        for li, txt in enumerate(lines):
            cv2.putText(panel, txt, (10, 28 + li * 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 240, 245), 1, cv2.LINE_AA)
        cv2.putText(canvas, "Overview (MQ03 PhysX)", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, "Head", (648, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 230, 80), 2, cv2.LINE_AA)
        cv2.putText(canvas, "Right Wrist", (872, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 230, 80), 2, cv2.LINE_AA)
        cv2.putText(canvas, "Left Wrist", (648, 246), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 230, 80), 2, cv2.LINE_AA)
        writer.stdin.write(canvas.tobytes())

        # Consume one 30 Hz action target from the chunk
        act = action_chunk[chunk_ptr]
        chunk_ptr += 1

        # Smoothly clamp base step velocity (max 0.6 m/s linear, 1.2 rad/s angular)
        cur_se2 = mat_to_se2(ref_from_world @ base_cur)
        tgt_se2 = act[20:23].copy()
        dxy = tgt_se2[:2] - cur_se2[:2]
        dn = np.linalg.norm(dxy)
        if dn > 0.025:
            dxy *= 0.025 / dn
        dyaw = (tgt_se2[2] - cur_se2[2] + np.pi) % (2 * np.pi) - np.pi
        dyaw = float(np.clip(dyaw, -0.05, 0.05))
        next_se2 = np.array([cur_se2[0] + dxy[0], cur_se2[1] + dxy[1], cur_se2[2] + dyaw])
        base_next = chassis_0 @ se2_to_mat(next_se2)

        tgt_l_flange = chassis_0 @ pose9_to_mat(act[1:10]) @ T_tcp_flange
        r_tcp_tgt_mat = pose9_to_mat(act[11:20])
        if args.tcp_z_offset_mm != 0.0:
            # Apply smoothly only during low reach (z < -0.25m) to isolate floor/grasp-height gap without altering bin release height
            w_low = float(np.clip((-0.25 - r_tcp_tgt_mat[2, 3]) / 0.20, 0.0, 1.0))
            r_tcp_tgt_mat[2, 3] += w_low * (args.tcp_z_offset_mm / 1000.0)
        tgt_r_flange = chassis_0 @ r_tcp_tgt_mat @ T_tcp_flange
        r_cmd_next = float(np.clip(act[10], 0.0, 1.0))

        q_next, err_l, err_r = wbk.solve_ik(base_next, tgt_l_flange, tgt_r_flange, q_cur, q_init)
        ik_err_l_list.append(err_l)
        ik_err_r_list.append(err_r)
        fk_next = wbk.fk_all(base_next, q_next)

        # Interpolate mount, bin, and right gripper screw across 16 PhysX substeps (480 Hz)
        w0_mat = fk_cur[wbk.arm_prefix + "Rgripper_Link"] @ T_flange_to_gripbase
        w1_mat = fk_next[wbk.arm_prefix + "Rgripper_Link"] @ T_flange_to_gripbase
        slerp_w = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([w0_mat[:3, :3], w1_mat[:3, :3]])))
        left_mid_next = 0.5 * (
            fk_next["/World/Robot/Native_left/Links/pos_pad"][:3, 3]
            + fk_next["/World/Robot/Native_left/Links/neg_pad"][:3, 3]
        )
        bin_pos_next = left_mid_next + bin_offset_from_left_mid

        for sub in range(1, substeps_per_frame + 1):
            alpha = sub / substeps_per_frame
            m_pos = (1.0 - alpha) * w0_mat[:3, 3] + alpha * w1_mat[:3, 3]
            m_quat = slerp_w(alpha).as_quat()
            b_pos = (1.0 - alpha) * bin_pos_cur + alpha * bin_pos_next
            g_open = (1.0 - alpha) * r_cmd_cur + alpha * r_cmd_next
            screw_rad = -2.0 * np.pi / 3.0 + g_open * (5.0 * np.pi / 3.0)

            mount_view.set_kinematic_targets(np.array([[*m_pos, *m_quat]], dtype=np.float32), one)
            bin_view.set_kinematic_targets(np.array([[*b_pos, *bin_quat0]], dtype=np.float32), one)
            rig.set_joint_position_targets(np.array([[screw_rad]], dtype=np.float32), joint_indices=screw_idx)
            sim.step(render=False)

        # Check contact & bottle height
        f_pos = float(np.linalg.norm(pad_contacts[0].get_contact_force_matrix(dt=1.0 / RATE)))
        f_neg = float(np.linalg.norm(pad_contacts[1].get_contact_force_matrix(dt=1.0 / RATE)))
        if f_pos > 0.05 and f_neg > 0.05:
            bilateral_steps += 1
        cur_bz = float(transforms(bottle_view.get_transforms()[0])[2, 3])
        bottle_z_hist.append(cur_bz - bottle_start_z)
        max_lift_m = max(max_lift_m, cur_bz - bottle_start_z)

        q_cur = q_next
        base_cur = base_next
        fk_cur = fk_next
        r_cmd_cur = r_cmd_next

    writer.stdin.close()
    assert writer.wait() == 0

    final_bottle = transforms(bottle_view.get_transforms()[0])
    final_bin_pos = (
        0.5 * (fk_cur["/World/Robot/Native_left/Links/pos_pad"][:3, 3] + fk_cur["/World/Robot/Native_left/Links/neg_pad"][:3, 3])
        + bin_offset_from_left_mid
    )
    bottle_center_final = (final_bottle @ np.array([0.0, 0.0, -0.092, 1.0]))[:3]
    dist_to_bin_xy = float(np.linalg.norm(bottle_center_final[:2] - final_bin_pos[:2]))
    in_bin = bool(dist_to_bin_xy < 0.11 and (final_bin_pos[2] - 0.22) < bottle_center_final[2] < final_bin_pos[2])

    summary = {
        "bottle_mode": args.bottle_mode,
        "task": args.task,
        "duration_s": args.duration_s,
        "replan_steps": args.replan_steps,
        "max_lift_cm": round(max_lift_m * 100.0, 2),
        "final_lift_cm": round((float(final_bottle[2, 3]) - bottle_start_z) * 100.0, 2),
        "bilateral_contact_frames": bilateral_steps,
        "dist_bottle_to_bin_xy_cm": round(dist_to_bin_xy * 100.0, 2),
        "bottle_in_bin_approx": in_bin,
        "ik_err_r_mm_median": round(float(np.median(ik_err_r_list)) * 1000.0, 2),
        "ik_err_r_mm_max": round(float(np.max(ik_err_r_list)) * 1000.0, 2),
        "ik_err_l_mm_median": round(float(np.median(ik_err_l_list)) * 1000.0, 2),
        "ik_err_l_mm_max": round(float(np.max(ik_err_l_list)) * 1000.0, 2),
        "video": str(video_path),
        "replans": replan_logs,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print("\n=== CLOSED-LOOP SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "replans"}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    import traceback

    exit_code = 0
    try:
        run()
    except BaseException:
        traceback.print_exc()
        exit_code = 1
    finally:
        app.close()
    sys.exit(exit_code)
