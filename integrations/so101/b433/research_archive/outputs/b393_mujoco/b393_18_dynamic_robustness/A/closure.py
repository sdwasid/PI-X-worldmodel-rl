import os
import json
import csv
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs")
OUT = ROOT / "b393_mujoco/b393_16_dynamic_retest"
OUT.mkdir(parents=True, exist_ok=True)

SCENE = ROOT / (
    "b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/"
    "scene_b388_1_gap50.xml"
)

SOURCE = ROOT / (
    "b391_mujoco/"
    "b391_21_3_camera_collision_ablation/"
    "EP56_CONTACT_EXCLUDED/"
    "B391_21_3_EP56_CONTACT_EXCLUDED.json"
)

P74 = ROOT / (
    "b392_mujoco/"
    "b392_74_full_pose_search/"
    "B392_74_RESULTS.json"
)

source = json.loads(SOURCE.read_text())
p74 = json.loads(P74.read_text())

record = source["records"][45]

xyz = np.asarray(record["object_xyz"], dtype=float)
quat = np.asarray(record["object_quaternion"], dtype=float)
quat /= np.linalg.norm(quat)

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

jnames = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper"
]

jids = [
    mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_JOINT, name
    )
    for name in jnames
]

assert all(j >= 0 for j in jids)

qids = [int(m.jnt_qposadr[j]) for j in jids]
dofids = [int(m.jnt_dofadr[j]) for j in jids]

og = mujoco.mj_name2id(
    m,
    mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom"
)
assert og >= 0

ob = int(m.geom_bodyid[og])
oj = int(m.body_jntadr[ob])

assert m.jnt_type[oj] == mujoco.mjtJoint.mjJNT_FREE

oq = int(m.jnt_qposadr[oj])
ov = int(m.jnt_dofadr[oj])

# Explicitly verify actuator-to-joint mapping.
actids = []

for jid in jids:
    matches = [
        i for i in range(m.nu)
        if (
            m.actuator_trntype[i]
            == mujoco.mjtTrn.mjTRN_JOINT
            and int(m.actuator_trnid[i, 0]) == jid
        )
    ]
    assert len(matches) == 1, (
        "ACTUATOR_MAPPING_ERROR", jid, matches
    )
    actids.append(matches[0])

qbase = np.asarray(
    p74["best_screening_candidate"]["q_open_deg"],
    dtype=float
)

# B393.16: local collision-free candidate
qbase = np.asarray([-33.486673696570456, 38.19812210121401, -59.4195625156198, 98.78923623407778, 60.17462841296773, 45.0], dtype=float)


qbase[5] = 45.0

# Initialize only once. Subsequent motion uses actuators.
d.qpos[:] = m.qpos0
d.qvel[:] = 0.0

d.qpos[qids] = np.deg2rad(qbase)
d.qpos[oq:oq+3] = xyz
d.qpos[oq+3:oq+7] = quat

d.ctrl[actids] = np.deg2rad(qbase)

mujoco.mj_forward(m, d)

initial_object_xyz = d.qpos[oq:oq+3].copy()

def gname(g):
    return (
        mujoco.mj_id2name(
            m, mujoco.mjtObj.mjOBJ_GEOM, g
        ) or f"GEOM_{g}"
    )

def bname(g):
    return (
        mujoco.mj_id2name(
            m,
            mujoco.mjtObj.mjOBJ_BODY,
            int(m.geom_bodyid[g])
        ) or ""
    )

def contact_state():
    fixed = 0
    moving = 0
    g53 = 0
    max_pen = 0.0
    max_pen_all = 0.0

    for c in d.contact[:d.ncon]:
        a = int(c.geom1)
        b = int(c.geom2)

        if og not in (a, b):
            continue

        g = b if a == og else a
        gn = gname(g)
        bn = bname(g)

        # Count only contacts at or below zero distance.
        if c.dist > 0:
            continue

        pen = max(0.0, -float(c.dist) * 1000)
        max_pen_all = max(max_pen_all, pen)

        if gn.startswith("fixed_jaw"):
            fixed += 1
            max_pen = max(max_pen, pen)

        if "moving_jaw" in gn or "moving_jaw" in bn:
            moving += 1
            max_pen = max(max_pen, pen)

        if g == 53:
            g53 += 1

    return fixed, moving, g53, max_pen, max_pen_all

# Time schedule:
# 0.0–0.5 s: hold at 45 degrees
# 0.5–3.5 s: close from 45 to 15 degrees
# 3.5–4.0 s: hold at 15 degrees

HOLD_OPEN = 0.5
CLOSE_TIME = 3.0
HOLD_CLOSED = 0.5
TOTAL_TIME = HOLD_OPEN + CLOSE_TIME + HOLD_CLOSED

dt = float(m.opt.timestep)
steps = int(round(TOTAL_TIME / dt))

rows = []
first_fixed = None
first_moving = None
first_dual = None
first_g53 = None

unstable = False
unstable_reason = None

print("=" * 72)
print("B393.6 DYNAMIC CLOSURE")
print("=" * 72)

for step in range(steps):

    t = step * dt

    if t < HOLD_OPEN:
        target_angle = 45.0

    elif t < HOLD_OPEN + CLOSE_TIME:
        ratio = (
            t - HOLD_OPEN
        ) / CLOSE_TIME

        target_angle = 45.0 - 30.0 * ratio

    else:
        target_angle = 15.0

    # Keep the first five joints at the selected pose.
    # Only the gripper target changes.
    targets = qbase.copy()
    targets[5] = target_angle

    d.ctrl[actids] = np.deg2rad(targets)

    mujoco.mj_step(m, d)

    if (
        not np.all(np.isfinite(d.qpos))
        or not np.all(np.isfinite(d.qvel))
    ):
        unstable = True
        unstable_reason = "NONFINITE_STATE"
        break

    obj = d.qpos[oq:oq+3].copy()
    obj_delta = (obj - initial_object_xyz) * 1000

    fixed, moving, g53, pen, all_pen = contact_state()

    actual_gripper = float(
        np.rad2deg(d.qpos[qids[5]])
    )

    if fixed and first_fixed is None:
        first_fixed = float(d.time)

    if moving and first_moving is None:
        first_moving = float(d.time)

    if g53 and first_g53 is None:
        first_g53 = float(d.time)

    if fixed and moving and first_dual is None:
        first_dual = float(d.time)

    row = {
        "time_s": float(d.time),
        "target_gripper_deg": float(target_angle),
        "actual_gripper_deg": actual_gripper,
        "object_dx_mm": float(obj_delta[0]),
        "object_dy_mm": float(obj_delta[1]),
        "object_dz_mm": float(obj_delta[2]),
        "fixed_contacts": fixed,
        "moving_contacts": moving,
        "geom53_contacts": g53,
        "jaw_max_pen_mm": pen,
        "object_all_max_pen_mm": all_pen,
        "object_speed_m_s": float(
            np.linalg.norm(d.qvel[ov:ov+3])
        ),
        "max_robot_joint_error_deg": float(
            np.max(
                np.abs(
                    np.rad2deg(d.qpos[qids[:5]])
                    - qbase[:5]
                )
            )
        )
    }

    rows.append(row)

    if step % 40 == 0:
        print(
            f"T={d.time:.2f}",
            f"TARGET={target_angle:.1f}",
            f"ACTUAL={actual_gripper:.1f}",
            f"OBJ_DY={obj_delta[1]:+.2f}mm",
            f"OBJ_DZ={obj_delta[2]:+.2f}mm",
            f"FIXED={fixed}",
            f"MOVING={moving}",
            f"G53={g53}",
            f"PEN={pen:.3f}mm"
        )

    # Diagnostic guard: stop on severe penetration.
    if all_pen > 10.0:
        unstable = True
        unstable_reason = "OBJECT_CONTACT_PENETRATION_GT_10MM"
        break

csv_path = OUT / "B393_6_TIMESERIES.csv"

if rows:
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)

max_pen = max(
    (r["jaw_max_pen_mm"] for r in rows),
    default=0.0
)

max_all_pen = max(
    (r["object_all_max_pen_mm"] for r in rows),
    default=0.0
)

max_joint_error = max(
    (r["max_robot_joint_error_deg"] for r in rows),
    default=0.0
)

max_speed = max(
    (r["object_speed_m_s"] for r in rows),
    default=0.0
)

final = rows[-1] if rows else None

report = {
    "stage": "B393.6",
    "steps_completed": len(rows),
    "simulation_time_s": float(d.time),
    "first_fixed_contact_s": first_fixed,
    "first_moving_contact_s": first_moving,
    "first_geom53_contact_s": first_g53,
    "first_dual_contact_s": first_dual,
    "max_jaw_pen_mm": max_pen,
    "max_object_contact_pen_mm": max_all_pen,
    "max_robot_joint_error_deg": max_joint_error,
    "max_object_speed_m_s": max_speed,
    "final_state": final,
    "unstable": unstable,
    "unstable_reason": unstable_reason,
    "dynamic_closure_executed": True,
    "dynamic_grasp_success_verified": False,
    "lift_executed": False,
    "original_xml_modified": False,
    "active_scale": 0.0,
    "hardware_connected": False,
    "torque_enable": False
}

output = OUT / "B393_6_RESULTS.json"
output.write_text(json.dumps(report, indent=2))

print("\n========== SUMMARY ==========")
print("STEPS_COMPLETED:", len(rows))
print("SIMULATION_TIME_S:", round(float(d.time), 4))
print("FIRST_FIXED_CONTACT_S:", first_fixed)
print("FIRST_MOVING_CONTACT_S:", first_moving)
print("FIRST_GEOM53_CONTACT_S:", first_g53)
print("FIRST_DUAL_CONTACT_S:", first_dual)
print("MAX_JAW_PEN_MM:", round(max_pen, 4))
print("MAX_OBJECT_CONTACT_PEN_MM:", round(max_all_pen, 4))
print("MAX_ROBOT_JOINT_ERROR_DEG:", round(max_joint_error, 4))
print("MAX_OBJECT_SPEED_M_S:", round(max_speed, 4))
print("UNSTABLE:", unstable)
print("UNSTABLE_REASON:", unstable_reason)
print("DYNAMIC_CLOSURE_EXECUTED: True")
print("DYNAMIC_GRASP_SUCCESS_VERIFIED: False")
print("LIFT_EXECUTED: False")
print("ORIGINAL_XML_MODIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", output)
print("TIMESERIES_FILE:", csv_path)
print("B393.6 COMPLETE")
