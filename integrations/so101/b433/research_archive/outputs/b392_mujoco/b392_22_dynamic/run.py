import os
import json
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

OUT = Path("outputs/b392_mujoco/b392_22_dynamic")
OUT.mkdir(parents=True, exist_ok=True)

SCENE = Path(
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/"
    "scene_b388_1_gap50.xml"
)

SOURCE = Path(
    "outputs/b391_mujoco/"
    "b391_21_3_camera_collision_ablation/"
    "EP56_CONTACT_EXCLUDED/"
    "B391_21_3_EP56_CONTACT_EXCLUDED.json"
)

START_FILE = Path(
    "outputs/b392_mujoco/"
    "b392_15_dynamic/"
    "B392_15_RESULTS.json"
)

GOAL_FILE = Path(
    "outputs/b392_mujoco/"
    "b392_19_height_constrained/"
    "B392_19_RESULTS.json"
)

PATH_FILE = Path(
    "outputs/b392_mujoco/"
    "b392_21_path_validation/"
    "B392_21_RESULTS.json"
)

source = json.loads(SOURCE.read_text())
start_data = json.loads(START_FILE.read_text())
goal_data = json.loads(GOAL_FILE.read_text())
path_data = json.loads(PATH_FILE.read_text())

assert start_data["summary"]["passed"]
assert path_data["passed"]

start_q = np.asarray(
    start_data["summary"]["final_q_deg"],
    dtype=float
)

goal_q = np.asarray(
    goal_data["best"]["q_deg"],
    dtype=float
)

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

m.opt.timestep = 0.005

names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper"
]

jids = [
    mujoco.mj_name2id(
        m,
        mujoco.mjtObj.mjOBJ_JOINT,
        name
    )
    for name in names
]

qids = [
    int(m.jnt_qposadr[j])
    for j in jids
]

aids = [
    mujoco.mj_name2id(
        m,
        mujoco.mjtObj.mjOBJ_ACTUATOR,
        name
    )
    for name in names
]

assert all(i >= 0 for i in aids)

og = mujoco.mj_name2id(
    m,
    mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom"
)

ob = int(m.geom_bodyid[og])
oj = int(m.body_jntadr[ob])
oq = int(m.jnt_qposadr[oj])

record = source["records"][45]

object_xyz = np.asarray(
    record["object_xyz"],
    dtype=float
)

object_quat = np.asarray(
    record["object_quaternion"],
    dtype=float
)

object_quat /= np.linalg.norm(object_quat)

robot_bodies = {
    int(m.jnt_bodyid[j])
    for j in jids
}

for bid in range(1, m.nbody):

    parent = int(m.body_parentid[bid])

    while parent > 0:

        if parent in robot_bodies:
            robot_bodies.add(bid)
            break

        parent = int(m.body_parentid[parent])

robot_geoms = {
    i for i in range(m.ngeom)
    if int(m.geom_bodyid[i]) in robot_bodies
}

object_geoms = {
    i for i in range(m.ngeom)
    if int(m.geom_bodyid[i]) == ob
}

env_geoms = (
    set(range(m.ngeom))
    - robot_geoms
    - object_geoms
)

def geom_name(i):
    return (
        mujoco.mj_id2name(
            m,
            mujoco.mjtObj.mjOBJ_GEOM,
            int(i)
        )
        or f"geom_{i}"
    )

d.qpos[:] = m.qpos0
d.qvel[:] = 0

d.qpos[qids] = np.deg2rad(start_q)

d.qpos[oq:oq+3] = object_xyz
d.qpos[oq+3:oq+7] = object_quat

mujoco.mj_forward(m, d)

hold_start = 1.0
move_duration = 8.0
hold_end = 2.0

total_time = (
    hold_start + move_duration + hold_end
)

total_steps = int(
    round(total_time / m.opt.timestep)
)

max_tracking_error = 0.0
max_env_pen = 0.0
max_object_pen = 0.0
max_internal_pen = 0.0

max_object_xy_shift = 0.0
max_object_z_shift = 0.0

failure_reason = None
steps_executed = 0

def quintic(s):
    return (
        10 * s**3
        - 15 * s**4
        + 6 * s**5
    )

def desired_q(t):

    if t <= hold_start:
        return start_q.copy()

    if t >= hold_start + move_duration:
        return goal_q.copy()

    s = (
        (t - hold_start)
        / move_duration
    )

    alpha = quintic(s)

    return (
        (1.0 - alpha) * start_q
        + alpha * goal_q
    )

print("=" * 76)
print("B392.22 MUJOCO DYNAMIC PATH EXECUTION")
print("=" * 76)

print("TIMESTEP:", m.opt.timestep)
print("TOTAL_STEPS:", total_steps)
print("START_Q_DEG:", start_q.tolist())
print("GOAL_Q_DEG:", goal_q.tolist())

for step in range(total_steps):

    t = step * m.opt.timestep

    target_deg = desired_q(t)

    target_rad = np.deg2rad(target_deg)

    for aid, value in zip(aids, target_rad):
        d.ctrl[aid] = value

    mujoco.mj_step(m, d)

    steps_executed += 1

    actual_deg = np.rad2deg(
        d.qpos[qids]
    )

    error = float(
        np.max(
            np.abs(actual_deg - target_deg)
        )
    )

    max_tracking_error = max(
        max_tracking_error,
        error
    )

    current_object = d.qpos[oq:oq+3]

    xy_shift = (
        np.linalg.norm(
            current_object[:2]
            - object_xyz[:2]
        ) * 1000
    )

    z_shift = (
        abs(
            current_object[2]
            - object_xyz[2]
        ) * 1000
    )

    max_object_xy_shift = max(
        max_object_xy_shift,
        xy_shift
    )

    max_object_z_shift = max(
        max_object_z_shift,
        z_shift
    )

    for c in d.contact[:d.ncon]:

        if c.dist >= 0:
            continue

        a = int(c.geom1)
        b = int(c.geom2)

        ar = a in robot_geoms
        br = b in robot_geoms

        pen_mm = (
            -float(c.dist) * 1000
        )

        if (
            (ar and b in env_geoms)
            or (br and a in env_geoms)
        ):
            max_env_pen = max(
                max_env_pen,
                pen_mm
            )

        elif (
            (ar and b in object_geoms)
            or (br and a in object_geoms)
        ):
            max_object_pen = max(
                max_object_pen,
                pen_mm
            )

        elif ar and br:
            max_internal_pen = max(
                max_internal_pen,
                pen_mm
            )

    if not np.all(
        np.isfinite(d.qpos)
    ):
        failure_reason = "NONFINITE_QPOS"
        break

    if max_env_pen > 1.0:
        failure_reason = "ENVIRONMENT_COLLISION"
        break

    if max_object_pen > 1.0:
        failure_reason = "OBJECT_COLLISION"
        break

    if max_internal_pen > 1.0:
        failure_reason = "INTERNAL_COLLISION"
        break

    if max_object_xy_shift > 2.0:
        failure_reason = "OBJECT_XY_SHIFT"
        break

    if max_object_z_shift > 2.0:
        failure_reason = "OBJECT_Z_SHIFT"
        break

final_q = np.rad2deg(
    d.qpos[qids]
)

final_error = float(
    np.max(
        np.abs(final_q - goal_q)
    )
)

passed = bool(
    failure_reason is None
    and steps_executed == total_steps
    and final_error <= 2.0
    and max_tracking_error <= 5.0
    and max_env_pen <= 0.05
    and max_object_pen <= 0.05
    and max_internal_pen <= 0.05
    and max_object_xy_shift <= 2.0
    and max_object_z_shift <= 2.0
)

if not passed and failure_reason is None:
    failure_reason = "FINAL_THRESHOLD_FAILURE"

summary = {
    "stage": "B392.22",
    "passed": passed,
    "failure_reason": failure_reason,
    "steps_executed": steps_executed,
    "simulated_time_s": float(d.time),
    "final_error_deg": final_error,
    "max_tracking_error_deg": max_tracking_error,
    "max_env_pen_mm": max_env_pen,
    "max_object_pen_mm": max_object_pen,
    "max_internal_pen_mm": max_internal_pen,
    "max_object_xy_shift_mm": max_object_xy_shift,
    "max_object_z_shift_mm": max_object_z_shift,
    "final_q_deg": final_q.tolist(),
    "target_q_deg": goal_q.tolist(),
    "dynamic_grasp_verified": False,
    "hardware_connected": False,
    "torque_enabled": False,
    "active_scale": 0.0
}

output = OUT / "B392_22_RESULTS.json"

output.write_text(
    json.dumps(
        {"summary": summary},
        indent=2,
        ensure_ascii=False
    )
)

print("\n========== SUMMARY ==========")

for key, value in summary.items():
    print(
        f"{key.upper()}: {value}"
    )

print("\nRESULT_FILE:", output)

print("\n========== SAFETY ==========")
print("SOURCE_XML_MODIFIED=NO")
print("HARDWARE_CONNECTED=NO")
print("TORQUE_ENABLE=NO")
print("ACTIVE_SCALE=0.0")

print("\nB392.22 COMPLETE")
