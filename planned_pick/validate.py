"""Verify pickup by bilateral contact, independent open-jaw control, and mesh containment."""
from pathlib import Path
import json, sys
import numpy as np

root=Path(__file__).resolve().parent
source=root.parent/"ground_trash"
sys.path.insert(0,str(source))
from geometry import transforms
from check_contacts import inspect

plan=np.load(root/"plan.npz")
run=np.load(root/"execution.npz")
control=np.load(root/"open_control.npz")
inspect(root/"planned-pick.usda",root/"mesh-check.json")
audit=json.loads((root/"mesh-check.json").read_text())
world=plan["world_from_robot"]
dt=1/int(run["rate"])
t=np.arange(len(run["bottle"]))*dt
body_centre=np.array([0,0,-.092,1.])
new=(plan["initial"]@body_centre)[:2]
old=(plan["original"]@body_centre)[:2]
m=world@transforms(run["bottle"])
ctrl=world@transforms(control["bottle"])
centre=(m@body_centre)[:,:3]
other_centre=(ctrl@body_centre)[:,:3]
lift=centre[:,2]-centre[0,2]
forces=run["pad_forces"]
bilateral=np.all(forces>.03,axis=1)
held=(t>=4.)&(t<9.6)
active=np.flatnonzero(bilateral)
last=np.max(np.linalg.norm(run["bottle_velocity"][-240:,:3],axis=1))
report={
    "bottle_grasp_point_world_xy_m":new.tolist(),"original_grasp_point_world_xy_m":old.tolist(),
    "planar_displacement_m":float(np.linalg.norm(new-old)),
    "grasp_height_gain_at_end_of_lift_m":float(lift[round(5.1/dt)]),
    "max_grasp_point_height_gain_m":float(lift.max()),
    "first_and_last_bilateral_contact_s":([float(t[active[0]]),float(t[active[-1]])] if len(active) else []),
    "bilateral_contact_fraction_during_carry":float(np.mean(bilateral[held])),
    "jaw_force_threshold_per_pad_N":.03,
    "open_control_max_grasp_point_height_gain_m":float(np.max(other_centre[:,2]-other_centre[0,2])),
    "final_half_second_max_linear_speed_m_s":float(last),
    "meshes":{k:v for k,v in audit.items() if k != "first_intersection_source_frame"},
    "max_ik_waypoint_position_error_m":float(plan["errors"].max()),
    "planned_carry_clearance_m":float(plan["carry_clearance"]),
    "physics_hz":int(run["rate"]),
    "assumptions":"Known object and bin poses, fixed chassis and torso, static left-hand bin. Kinematic arm drives the wrist mount. Native screw-controlled gripper and bottle use PhysX dynamics. 30 g rigid bottle, approximate friction.",
}
report["passed"]=bool(report["planar_displacement_m"]>.1 and report["grasp_height_gain_at_end_of_lift_m"]>.12 and report["bilateral_contact_fraction_during_carry"]>.85 and report["open_control_max_grasp_point_height_gain_m"]<.025 and last<.015 and audit["passed"])
(root/"validation.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report,indent=2))
if not report["passed"]: raise SystemExit(1)
