"""Plan right-arm poses from a new object pose, using the MQ03 USD joint frames and limits."""
import argparse
from pathlib import Path
import sys

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "ground_trash"
sys.path.insert(0, str(SOURCE))
from geometry import load, transforms

parser = argparse.ArgumentParser()
parser.add_argument("--xy", type=float, nargs=2, default=[.54, -.31], help="Bottle grasp centre in scene metres")
parser.add_argument("--yaw", type=float, default=0., help="Bottle heading on floor in degrees")
args = parser.parse_args()
reference = 85
data, links, _, _ = load()
stage = Usd.Stage.Open(str(SOURCE / "replay.usda"))
floor_z = -.577
length = float(np.load(SOURCE / "drop_inputs.npz")["length"])
offset = .092  # distance from cap to grasp point on body
body = np.array([*args.xy, floor_z + .0355])
heading = Rotation.from_euler("z", args.yaw, degrees=True)
home = links["/World/Robot/Native_right/Links/base"][reference]
cols = list(data["names"])
indices = [cols.index(f"Rarm{i}_Joint") for i in range(1, 8)]
seed = data["joints"][reference, indices]
origins, axes, limits = [], [], []
for i in range(1, 8):
    j = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath(f"/World/Robot/root_joint/joints/Rarm{i}_Joint"))
    parent = links[str(j.GetBody0Rel().GetTargets()[0])][reference]
    axis = np.eye(3)["XYZ".index(j.GetAxisAttr().Get())]
    axis = np.asarray(j.GetLocalRot0Attr().Get().Transform(Gf.Vec3f(*axis)))
    axes.append(parent[:3,:3] @ axis)
    origins.append((parent @ np.r_[j.GetLocalPos0Attr().Get(), 1])[:3])
    limits.append(np.deg2rad([j.GetLowerLimitAttr().Get(), j.GetUpperLimitAttr().Get()]))

def fk(q, stop=7, end=home):
    m = np.eye(4)
    for origin, axis, angle in zip(origins[:stop], axes[:stop], (q-seed)[:stop]):
        r = Rotation.from_rotvec(axis*angle).as_matrix()
        pivot = np.eye(4)
        pivot[:3,:3] = r
        pivot[:3,3] = origin - r @ origin
        m = m @ pivot
    return m @ end

def orientation(tilt):
    vertical = np.eye(3)[:,[1,2,0]]
    return heading.as_matrix() @ Rotation.from_euler("y", tilt, degrees=True).as_matrix() @ vertical

bucket = UsdGeom.Xformable(stage.GetPrimAtPath("/World/Bin"))
bin_pos = np.array(bucket.GetLocalTransformation(reference).ExtractTranslation())
handle = np.array(UsdGeom.BasisCurves(stage.GetPrimAtPath("/World/BinHandle")).GetPointsAttr().Get(reference))
reference_odom = transforms(data["odometry"][:,:7])
delta = np.linalg.inv(reference_odom[0]) @ reference_odom[reference]
world_from_robot = np.eye(4)
world_from_robot[:3,:3] = Rotation.from_euler("z", np.arctan2(delta[1,0],delta[0,0])).as_matrix()
world_from_robot[:2,3] = delta[:2,3]
drop = bin_pos + [0, -.031, .135]
# Each knot describes the midpoint of the opposing contact bands on the jaws.
knots = [
    (0, body + [-.045, .008, .20], -22, 1, "Approach"),
    (1.3, body + [0,0,.105], -8, 1, "Approach"),
    (2.6, body, -8, 1, "Descend"),
    (3.3, body, -8, 0, "Close jaws"),
    (3.6, body, -8, 0, "Close jaws"),
    (5.1, body + [0,0,.19], -25, 0, "Lift"),
    (8.6, drop + [0,0,.025], -67, 0, "Transfer"),
    (9.6, drop, -67, 0, "Align over bin"),
    (10.1, drop, -67, 1, "Release"),
    (10.5, drop, -67, 1, "Release"),
    (11.7, drop + [0,-.05,.04], -67, 1, "Retreat"),
    (12.5, drop + [0,-.05,.04], -67, 1, "Settle"),
]
times=np.arange(round(knots[-1][0]*20)+1)/20
q=seed.copy()
qs=[]; apertures=[]; phases=[]; wrists=[]; errors=[]
rng = np.random.default_rng(19)
lo, hi = np.array(limits).T
knot_q = []
for t, position, tilt, _, label in knots:
    r = orientation(tilt)
    goal = np.asarray(position) + r[:,1]*.099
    prior = q.copy()
    def residual(x):
        actual = fk(x)
        return np.r_[actual[:3,3]-goal, .23*Rotation.from_matrix(actual[:3,:3]@r.T).as_rotvec(), .0006*(x-prior)]
    options = []
    for guess in [prior, seed] + [np.clip(prior+rng.normal(0, .85, 7), lo, hi) for _ in range(10)]:
        candidate = least_squares(residual, np.clip(guess, lo, hi), bounds=(lo,hi), max_nfev=110).x
        err = np.linalg.norm(residual(candidate)[:6])
        options.append((err, np.linalg.norm(candidate-prior), candidate))
        if err < .001 and options[-1][1] < 2.3: break
    err, motion, q = min(options, key=lambda item: (max(0, item[0]-.0008), item[1]))
    print(label, t, "pose error", round(err,5), "joint change", round(motion, 2), flush=True)
    if err > .004: raise RuntimeError(f"Unreachable wrist waypoint at {t}s")
    knot_q.append(q.copy())
    errors.append(np.linalg.norm(fk(q)[:3,3]-goal))
bottle=np.eye(4)
bottle[:3,:3]=orientation(0)
bottle[:3,3]=body + bottle[:3,2]*offset
# Search joint space for a carry via-point. A solid cylinder conservatively encloses the bin.
# Treat the held bottle as overlapping spheres, enlarged to cover the gaps between samples.
lift_i=next(i for i,k in enumerate(knots) if k[4]=="Lift")
a,b=knot_q[lift_i:lift_i+2]
bottle_in_hand=np.linalg.inv(fk(knot_q[2]))@bottle
depths=np.linspace(-length,.002,19)
def bin_clearance(q):
    bottle_world=fk(q)@bottle_in_hand
    pts=bottle_world[:3,3]+depths[:,None]*bottle_world[:3,2]
    radial=np.linalg.norm(pts[:,:2]-bin_pos[:2],axis=1)-.105
    vertical=pts[:,2]-bin_pos[2]
    delta=np.column_stack([radial,vertical])
    signed=np.linalg.norm(np.maximum(delta,0),axis=1)+np.minimum(delta.max(axis=1),0)
    return signed.min()-.038
guide=np.random.default_rng(65)
best=None
for _ in range(480):
    w=guide.uniform(.25,.85)
    q=np.clip((1-w)*a+w*b+guide.normal(0,[.4,.32,.38,.52,.43,.2,.42]),lo+.005,hi-.005)
    cap=(fk(q)@bottle_in_hand)[:3,3]
    if cap[2]<bin_pos[2]+.16 or cap[1]>bin_pos[1]-.09: continue
    margin=min(bin_clearance((1-w)*v+w*u) for v,u in [(a,q),(q,b)] for w in np.linspace(0,1,40))
    if margin<.025: continue
    score=min(margin,.055)-.005*(np.linalg.norm(q-a)+np.linalg.norm(q-b))
    if best is None or score>best[0]: best=(score,q,margin)
if best is None: raise RuntimeError("No carry route with clearance over the bin")
knot_q.insert(lift_i+1,best[1])
knots.insert(lift_i+1,(6.95,None,None,0,"Raise clear of rim"))
print("Planned minimum carry clearance",best[2],flush=True)
for t in times:
    hi_idx = min(np.searchsorted([k[0] for k in knots], t, side="right"),len(knots)-1)
    a,b = knots[hi_idx-1],knots[hi_idx]
    w = np.clip((t-a[0])/(b[0]-a[0]),0,1)
    w = w*w*(3-2*w)
    q = (1-w)*knot_q[hi_idx-1] + w*knot_q[hi_idx]
    qs.append(q); apertures.append((1-w)*a[3]+w*b[3]); phases.append(b[4]); wrists.append(fk(q))
original=np.array(UsdGeom.Xformable(stage.GetPrimAtPath("/World/PickedBottle")).GetLocalTransformation(0)).T
# Carry forward static links and generate exact FK for each of the seven moving links.
link_names=list(links)
link_frames=[]
for path in link_names:
    ref=links[path][reference]
    name=path.split("/")[-1]
    if name.startswith("Rarm") and name.endswith("_Link") and name[4:-5].isdigit():
        n=int(name[4:-5])
    elif name=="Rgripper_Link" or "/Native_right/" in path: n=7
    else: n=0
    link_frames.append([fk(q, n, ref) for q in qs])
np.savez_compressed(ROOT/"plan.npz", links=link_names, link_matrices=np.swapaxes(link_frames,0,1), times=times, q=qs, open_fraction=apertures, phases=phases, wrists=wrists,
                    initial=bottle, original=original, bin=bin_pos, handle=handle, length=length,
                    reference=reference, world_from_robot=world_from_robot, floor_z=floor_z, carry_clearance=best[2], errors=errors)
