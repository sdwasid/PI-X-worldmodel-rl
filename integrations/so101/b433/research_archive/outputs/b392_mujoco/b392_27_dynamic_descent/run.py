import os
import json
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

OUT = Path(
    "outputs/b392_mujoco/b392_27_dynamic_descent"
)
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
    "b392_22_dynamic/"
    "B392_22_RESULTS.json"
)

PATH_FILE = Path(
    "outputs/b392_mujoco/"
    "b392_26_descent/"
    "B392_26_RESULTS.json"
)

source = json.loads(SOURCE.read_text())
start_data = json.loads(START_FILE.read_text())
path_data = json.loads(PATH_FILE.read_text())

assert start_data["summary"]["passed"]
assert path_data["passed"]
assert len(path_data["records"]) == 30

start_q = np.asarray(
    start_data["summary"]["final_q_deg"],
    dtype=float
)

waypoints = np.asarray(
    [start_q] + [
        r["q_deg"]
        for r in path_data["records"]
    ],
    dtype=float
)

goal_q = waypoints[-1].copy()

assert waypoints.shape == (31, 6)
assert np.all(np.isfinite(waypoints))
assert np.max(
    np.abs(waypoints[0] - start_q)
) < 1e-8

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

m.opt.timestep = 0.005

names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

jids = [
    mujoco.mj_name2id(
        m,
        mujoco.mjtObj.mjOBJ_JOINT,
        name
    )
    for name in names
]

aids = [
    mujoco.mj_name2id(
        m,
        mujoco.mjtObj.mjOBJ_ACTUATOR,
        name
    )
    for name in names
]

assert all(x >= 0 for x in jids)
assert all(x >= 0 for x in aids)

qids = np.asarray([
    int(m.jnt_qposadr[j])
    for j in jids
])

limits = np.asarray([
    m.jnt_range[j]
    for j in jids
])

assert np.all(
    np.deg2rad(waypoints)
    >= limits[:, 0] - 1e-8
)
assert np.all(
    np.deg2rad(waypoints)
    <= limits[:, 1] + 1e-8
)

og = mujoco.mj_name2id(
    m,
    mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom"
)

assert og >= 0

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

tip_names = [
    f"{side}_jaw_sph_tip{i}"
    for side in ("fixed", "moving")
    for i in (1, 2, 3)
]

tip_ids = [
    mujoco.mj_name2id(
        m,
        mujoco.mjtObj.mjOBJ_GEOM,
        name
    )
    for name in tip_names
]

assert all(x >= 0 for x in tip_ids)

# Build robot-body set without mutating
# the set being iterated.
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
    gid
    for gid in range(m.ngeom)
    if int(m.geom_bodyid[gid]) in robot_bodies
}

object_geoms = {
    gid
    for gid in range(m.ngeom)
    if int(m.geom_bodyid[gid]) == ob
}

env_geoms = (
    set(range(m.ngeom))
    - robot_geoms
    - object_geoms
)

# In-memory only: conservatively enable
# the two previously excluded jaw boxes.
for name in (
    "moving_jaw_box2",
    "moving_jaw_box3",
):
    gid = mujoco.mj_name2id(
        m,
        mujoco.mjtObj.mjOBJ_GEOM,
        name
    )
    assert gid >= 0
    m.geom_contype[gid] = 1
    m.geom_conaffinity[gid] = 1

def geom_name(gid):
    return (
        mujoco.mj_id2name(
            m,
            mujoco.mjtObj.mjOBJ_GEOM,
            gid
        ) or f"geom_{gid}"
    )

def quintic(s):
    return (
        10 * s**3
        - 15 * s**4
        + 6 * s**5
    )

hold_start = 1.0
move_duration = 6.0
hold_end = 2.0

total_time = (
    hold_start
    + move_duration
    + hold_end
)

total_steps = int(
    round(total_time / m.opt.timestep)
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

    progress = quintic(s)

    index = progress * (len(waypoints) - 1)

    low = min(
        int(np.floor(index)),
        len(waypoints) - 2
    )

    alpha = index - low

    return (
        (1.0 - alpha) * waypoints[low]
        + alpha * waypoints[low + 1]
    )

d.qpos[:] = m.qpos0
d.qvel[:] = 0

d.qpos[qids] = np.deg2rad(start_q)

d.qpos[oq:oq+3] = object_xyz
d.qpos[oq+3:oq+7] = object_quat

mujoco.mj_forward(m, d)

# Measure the actual initial object pose.
initial_object = d.qpos[oq:oq+3].copy()

max_tracking_error = 0.0
max_env_pen = 0.0
max_object_pen = 0.0
max_internal_pen = 0.0

max_object_xy_shift = 0.0
max_object_z_shift = 0.0

failure_reason = None
first_collision = None
steps_executed = 0

trace = []

print("=" * 76)
print("B392.27 DYNAMIC DESCENT VALIDATION")
print("=" * 76)

print("START_Q_DEG:", start_q.tolist())
print("GOAL_Q_DEG:", goal_q.tolist())
print("WAYPOINT_COUNT:", len(waypoints))
print("TOTAL_TIME_S:", total_time)
print("TOTAL_STEPS:", total_steps)
print("TIMESTEP_S:", m.opt.timestep)

for step in range(total_steps):

    t = step * m.opt.timestep

    target_deg = desired_q(t)

    target_rad = np.deg2rad(target_deg)

    d.ctrl[aids] = target_rad

    mujoco.mj_step(m, d)

    steps_executed += 1

    if (
        not np.all(np.isfinite(d.qpos))
        or not np.all(np.isfinite(d.qvel))
    ):
        failure_reason = "NONFINITE_STATE"
        break

    actual_deg = np.rad2deg(
        d.qpos[qids]
    )

    tracking_error = float(
        np.max(
            np.abs(actual_deg - target_deg)
        )
    )

    max_tracking_error = max(
        max_tracking_error,
        tracking_error
    )

    current_object = d.qpos[oq:oq+3].copy()

    object_xy_shift = float(
        np.linalg.norm(
            current_object[:2]
            - initial_object[:2]
        ) * 1000
    )

    object_z_shift = float(
        abs(
            current_object[2]
            - initial_object[2]
        ) * 1000
    )

    max_object_xy_shift = max(
        max_object_xy_shift,
        object_xy_shift
    )

    max_object_z_shift = max(
        max_object_z_shift,
        object_z_shift
    )

    for c in d.contact[:d.ncon]:

        if c.dist >= 0:
            continue

        a = int(c.geom1)
        b = int(c.geom2)

        ar = a in robot_geoms
        br = b in robot_geoms

        pen_mm = float(
            -c.dist * 1000
        )

        category = None

        if (
            (ar and b in env_geoms)
            or (br and a in env_geoms)
        ):
            category = "ENVIRONMENT"
            max_env_pen = max(
                max_env_pen,
                pen_mm
            )

        elif (
            (ar and b in object_geoms)
            or (br and a in object_geoms)
        ):
            category = "OBJECT"
            max_object_pen = max(
                max_object_pen,
                pen_mm
            )

        elif ar and br:
            category = "INTERNAL"
            max_internal_pen = max(
                max_internal_pen,
                pen_mm
            )

        if (
            category
            and pen_mm > 0.05
            and first_collision is None
        ):
            first_collision = {
                "step": step,
                "time_s": float(d.time),
                "type": category,
                "geom1": geom_name(a),
                "geom2": geom_name(b),
                "penetration_mm": pen_mm,
            }

    if step % 100 == 0:
        trace.append({
            "step": step,
            "time_s": float(d.time),
            "target_q_deg": target_deg.tolist(),
            "actual_q_deg": actual_deg.tolist(),
            "tracking_error_deg": tracking_error,
            "object_xy_shift_mm": object_xy_shift,
            "object_z_shift_mm": object_z_shift,
        })

    # Stop immediately on an unacceptable condition.
    if max_env_pen > 0.05:
        failure_reason = "ENVIRONMENT_COLLISION"
        break

    if max_object_pen > 0.05:
        failure_reason = "OBJECT_COLLISION"
        break

    if max_internal_pen > 0.05:
        failure_reason = "INTERNAL_COLLISION"
        break

    if max_object_xy_shift > 2.0:
        failure_reason = "OBJECT_XY_SHIFT"
        break

    if max_object_z_shift > 2.0:
        failure_reason = "OBJECT_Z_SHIFT"
        break

    if tracking_error > 5.0:
        failure_reason = "TRACKING_ERROR"
        break

final_q = np.rad2deg(
    d.qpos[qids]
)

final_error = float(
    np.max(
        np.abs(final_q - goal_q)
    )
)

# Use actual simulated object pose and
# actual tip geom positions at the end.
object_center = d.geom_xpos[og].copy()
object_R = d.geom_xmat[og].reshape(3, 3).copy()

# Calculate world-space top from the
# eight corners of the oriented box.
half = m.geom_size[og].copy()

corners = np.array([
    [sx * half[0], sy * half[1], sz * half[2]]
    for sx in (-1, 1)
    for sy in (-1, 1)
    for sz in (-1, 1)
])

world_corners = (
    object_center
    + corners @ object_R.T
)

object_top_z = float(
    np.max(world_corners[:, 2])
)

tips = np.array([
    d.geom_xpos[gid].copy()
    for gid in tip_ids
])

fixed_center = tips[:3].mean(axis=0)
moving_center = tips[3:].mean(axis=0)

jaw_center = tips.mean(axis=0)

tip_clearance_mm = float(
    (tips[:, 2].min() - object_top_z)
    * 1000
)

jaw_height_diff_mm = float(
    abs(
        fixed_center[2]
        - moving_center[2]
    ) * 1000
)

jaw_xy_error_mm = float(
    np.linalg.norm(
        jaw_center[:2]
        - object_center[:2]
    ) * 1000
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
    and tip_clearance_mm >= 5.0
    and jaw_height_diff_mm <= 5.0
    and jaw_xy_error_mm <= 5.0
)

if not passed and failure_reason is None:
    failure_reason = "FINAL_THRESHOLD_FAILURE"

summary = {
    "stage": "B392.27",
    "passed": passed,
    "failure_reason": failure_reason,
    "steps_executed": steps_executed,
    "simulated_time_s": float(d.time),
    "waypoint_count": len(waypoints),
    "final_error_deg": final_error,
    "max_tracking_error_deg": max_tracking_error,
    "max_env_pen_mm": max_env_pen,
    "max_object_pen_mm": max_object_pen,
    "max_internal_pen_mm": max_internal_pen,
    "max_object_xy_shift_mm": max_object_xy_shift,
    "max_object_z_shift_mm": max_object_z_shift,
    "final_tip_clearance_mm": tip_clearance_mm,
    "final_xy_error_mm": jaw_xy_error_mm,
    "final_height_diff_mm": jaw_height_diff_mm,
    "final_q_deg": final_q.tolist(),
    "target_q_deg": goal_q.tolist(),
    "first_collision": first_collision,
    "dynamic_descent_verified": passed,
    "dynamic_grasp_verified": False,
    "original_xml_modified": False,
    "hardware_connected": False,
    "torque_enabled": False,
    "active_scale": 0.0,
}

output = OUT / "B392_27_RESULTS.json"

output.write_text(
    json.dumps(
        {
            "summary": summary,
            "trace": trace,
        },
        indent=2,
        ensure_ascii=False
    )
)

print("\n========== SUMMARY ==========")

for key, value in summary.items():
    print(f"{key.upper()}: {value}")

print("\nRESULT_FILE:", output)

print("\n========== SAFETY ==========")
print("ORIGINAL_XML_MODIFIED=NO")
print("HARDWARE_CONNECTED=NO")
print("TORQUE_ENABLE=NO")
print("ACTIVE_SCALE=0.0")
print("B392.27 COMPLETE")
