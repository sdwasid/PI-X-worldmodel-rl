import os
import json
import csv
import runpy
from pathlib import Path

import numpy as np
import mujoco
from scipy.optimize import least_squares

assert os.environ.get("ACTIVE_SCALE") == "0.0"

OUT = Path("outputs/b393_mujoco/b393_18_dynamic_robustness/C")
OUT.mkdir(parents=True, exist_ok=True)

# Reproduce the previously verified dynamic closure.
ctx = runpy.run_path(
    "outputs/b393_mujoco/"
    "b393_18_dynamic_robustness/C/closure.py"
)

m = ctx["m"]
d = ctx["d"]
qbase = ctx["qbase"].copy()
qids = ctx["qids"]
actids = ctx["actids"]
oq = ctx["oq"]
og = ctx["og"]

contact_state = ctx["contact_state"]

assert not ctx["unstable"], "BASELINE_UNSTABLE"
assert ctx["first_dual"] is not None, "NO_DUAL_CONTACT"

# Preserve the current physical state for the lift phase.
qstart = np.rad2deg(d.qpos[qids]).copy()

fixed_body = mujoco.mj_name2id(
    m,
    mujoco.mjtObj.mjOBJ_BODY,
    "gripper"
)
assert fixed_body >= 0

# Record the initial gripper-body world position.
p0 = d.xpos[fixed_body].copy()
target_pos = p0 + np.array([0.0, 0.0, 0.010])

# Use a separate kinematic state for IK planning.
plan = mujoco.MjData(m)

plan.qpos[:] = d.qpos
plan.qvel[:] = 0.0

def fk(x):
    plan.qpos[qids[:5]] = x
    mujoco.mj_forward(m, plan)
    return plan.xpos[fixed_body].copy()

def residual(x):
    position_error = (fk(x) - target_pos) * 1000.0
    regularization = 0.05 * (x - np.deg2rad(qstart[:5]))
    return np.concatenate([
        position_error,
        regularization
    ])

lower = np.array([
    m.jnt_range[ctx["jids"][i], 0]
    for i in range(5)
])

upper = np.array([
    m.jnt_range[ctx["jids"][i], 1]
    for i in range(5)
])

x0 = np.clip(
    np.deg2rad(qstart[:5]),
    lower + 1e-6,
    upper - 1e-6
)

opt = least_squares(
    residual,
    x0,
    bounds=(lower, upper),
    max_nfev=200
)

achieved = fk(opt.x)
ik_error_mm = float(
    np.linalg.norm(achieved - target_pos) * 1000
)

qtarget = qstart.copy()
qtarget[:5] = np.rad2deg(opt.x)
qtarget[5] = 15.0

joint_delta = np.abs(qtarget[:5] - qstart[:5])
max_joint_delta = float(joint_delta.max())

print("=" * 72)
print("B393.8 DYNAMIC LIFT")
print("=" * 72)

print("IK_SUCCESS:", opt.success)
print("IK_ERROR_MM:", round(ik_error_mm, 4))
print("MAX_JOINT_DELTA_DEG:", round(max_joint_delta, 4))
print("START_Q_DEG:", np.round(qstart, 4).tolist())
print("TARGET_Q_DEG:", np.round(qtarget, 4).tolist())

# Conservative screening before any simulated lift.
# This is not a full collision-free path certification.
if (
    not opt.success
    or ik_error_mm > 1.0
    or max_joint_delta > 15.0
):
    print("LIFT_ABORTED: IK_SCREEN_FAILED")
    raise SystemExit(0)

initial_object_z = float(d.qpos[oq + 2])
initial_gripper_z = float(d.xpos[fixed_body, 2])

dt = float(m.opt.timestep)
lift_steps = int(round(2.0 / dt))
hold_steps = int(round(1.0 / dt))

records = []
abort_reason = None

for step in range(lift_steps + hold_steps):

    if step < lift_steps:
        u = (step + 1) / lift_steps
        # Smooth interpolation.
        alpha = u * u * (3.0 - 2.0 * u)
    else:
        alpha = 1.0

    target = qstart + alpha * (qtarget - qstart)
    target[5] = 15.0

    d.ctrl[actids] = np.deg2rad(target)

    mujoco.mj_step(m, d)

    if (
        not np.all(np.isfinite(d.qpos))
        or not np.all(np.isfinite(d.qvel))
    ):
        abort_reason = "NONFINITE_STATE"
        break

    fixed, moving, g53, jaw_pen, all_pen = contact_state()

    obj_z_mm = (
        float(d.qpos[oq + 2]) - initial_object_z
    ) * 1000

    gripper_z_mm = (
        float(d.xpos[fixed_body, 2]) - initial_gripper_z
    ) * 1000

    table_contacts = 0
    table_pen_mm = 0.0

    for c in d.contact[:d.ncon]:
        a, b = int(c.geom1), int(c.geom2)

        if og not in (a, b):
            continue

        other = b if a == og else a
        gn = mujoco.mj_id2name(
            m, mujoco.mjtObj.mjOBJ_GEOM, other
        ) or ""

        if gn == "b386_table" and c.dist <= 0:
            table_contacts += 1
            table_pen_mm = max(
                table_pen_mm,
                -float(c.dist) * 1000
            )

    row = {
        "time_s": float(d.time),
        "lift_progress": float(alpha),
        "object_dz_mm": obj_z_mm,
        "gripper_dz_mm": gripper_z_mm,
        "fixed_contacts": fixed,
        "moving_contacts": moving,
        "geom53_contacts": g53,
        "table_contacts": table_contacts,
        "table_pen_mm": table_pen_mm,
        "jaw_pen_mm": jaw_pen,
        "all_object_pen_mm": all_pen
    }

    records.append(row)

    if step % 40 == 0:
        print(
            f"T={d.time:.2f}",
            f"OBJ_DZ={obj_z_mm:+.3f}mm",
            f"GRIPPER_DZ={gripper_z_mm:+.3f}mm",
            f"FIXED={fixed}",
            f"MOVING={moving}",
            f"TABLE={table_contacts}",
            f"PEN={all_pen:.3f}mm"
        )

    if all_pen > 5.0:
        abort_reason = "PENETRATION_GT_5MM"
        break

    if abs(obj_z_mm) > 100:
        abort_reason = "OBJECT_DISPLACEMENT_GT_100MM"
        break

csv_path = OUT / "B393_8_TIMESERIES.csv"

if records:
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(records[0].keys())
        )
        writer.writeheader()
        writer.writerows(records)

hold = [
    r for r in records
    if r["lift_progress"] >= 1.0
]

dual_ratio = (
    sum(
        r["fixed_contacts"] > 0
        and r["moving_contacts"] > 0
        for r in hold
    ) / len(hold)
    if hold else 0.0
)

table_free_ratio = (
    sum(r["table_contacts"] == 0 for r in hold)
    / len(hold)
    if hold else 0.0
)

final = records[-1] if records else None

# Screening only; not yet a complete grasp-success criterion.
screen_pass = bool(
    abort_reason is None
    and len(records) == lift_steps + hold_steps
    and final is not None
    and final["object_dz_mm"] >= 5.0
    and final["gripper_dz_mm"] >= 8.0
    and dual_ratio >= 0.95
    and table_free_ratio >= 0.95
    and max(r["all_object_pen_mm"] for r in records) <= 1.0
)

report = {
    "stage": "B393.8",
    "ik_error_mm": ik_error_mm,
    "max_joint_delta_deg": max_joint_delta,
    "steps_completed": len(records),
    "abort_reason": abort_reason,
    "hold_dual_ratio": dual_ratio,
    "hold_table_free_ratio": table_free_ratio,
    "final": final,
    "lift_screen_pass": screen_pass,
    "full_robot_collision_verified": False,
    "force_closure_verified": False,
    "complete_grasp_success_verified": False,
    "original_xml_modified": False,
    "active_scale": 0.0,
    "hardware_connected": False,
    "torque_enable": False
}

result_path = OUT / "B393_8_RESULTS.json"
result_path.write_text(json.dumps(report, indent=2))

print("\n========== SUMMARY ==========")
print("STEPS_COMPLETED:", len(records))
print("ABORT_REASON:", abort_reason)
print("HOLD_DUAL_RATIO:", round(dual_ratio, 4))
print("HOLD_TABLE_FREE_RATIO:", round(table_free_ratio, 4))
print(
    "FINAL_OBJECT_DZ_MM:",
    None if final is None else round(final["object_dz_mm"], 4)
)
print(
    "FINAL_GRIPPER_DZ_MM:",
    None if final is None else round(final["gripper_dz_mm"], 4)
)
print("LIFT_SCREEN_PASS:", screen_pass)
print("FULL_ROBOT_COLLISION_VERIFIED: False")
print("FORCE_CLOSURE_VERIFIED: False")
print("COMPLETE_GRASP_SUCCESS_VERIFIED: False")
print("ORIGINAL_XML_MODIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", result_path)
print("TIMESERIES_FILE:", csv_path)
print("B393.8 COMPLETE")
