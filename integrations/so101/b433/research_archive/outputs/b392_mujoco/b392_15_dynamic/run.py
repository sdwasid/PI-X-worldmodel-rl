import os
import json
import hashlib
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

OUT = Path("outputs/b392_mujoco/b392_15_dynamic")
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

PATH_FILE = Path(
    "outputs/b392_mujoco/"
    "b392_14_rrt/"
    "B392_14_RESULTS.json"
)

source = json.loads(SOURCE.read_text())
path_data = json.loads(PATH_FILE.read_text())

assert hashlib.sha256(
    SCENE.read_bytes()
).hexdigest() == source["scene_hash"]

assert path_data["path_found"]
assert path_data["path_verified_sampled"]

path = np.asarray(
    path_data["path_q_deg"],
    dtype=float
)

assert path.ndim == 2
assert path.shape[1] == 6
assert len(path) >= 2

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

joint_names = [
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
    for name in joint_names
]

assert all(j >= 0 for j in jids)

qids = np.asarray(
    [int(m.jnt_qposadr[j]) for j in jids],
    dtype=int
)

dofids = np.asarray(
    [int(m.jnt_dofadr[j]) for j in jids],
    dtype=int
)

act_ids = [
    mujoco.mj_name2id(
        m,
        mujoco.mjtObj.mjOBJ_ACTUATOR,
        name
    )
    for name in joint_names
]

assert all(a >= 0 for a in act_ids)

for aid, jid in zip(act_ids, jids):
    assert int(m.actuator_trnid[aid, 0]) == jid
    assert int(m.actuator_gaintype[aid]) == 0
    assert int(m.actuator_biastype[aid]) == 1

limits = np.asarray(
    [m.jnt_range[j] for j in jids],
    dtype=float
)

for i, aid in enumerate(act_ids):
    if m.actuator_ctrllimited[aid]:
        limits[i, 0] = max(
            limits[i, 0],
            m.actuator_ctrlrange[aid, 0]
        )
        limits[i, 1] = min(
            limits[i, 1],
            m.actuator_ctrlrange[aid, 1]
        )

og = mujoco.mj_name2id(
    m,
    mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom"
)

assert og >= 0

object_body = int(m.geom_bodyid[og])
object_joint = int(m.body_jntadr[object_body])
object_qadr = int(m.jnt_qposadr[object_joint])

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
    if int(m.geom_bodyid[i]) == object_body
}

def geom_name(i):
    return (
        mujoco.mj_id2name(
            m,
            mujoco.mjtObj.mjOBJ_GEOM,
            int(i)
        )
        or f"geom_{i}"
    )

tip_geoms = {
    i for i in robot_geoms
    if (
        geom_name(i).startswith("fixed_jaw_sph_tip")
        or geom_name(i).startswith("moving_jaw_sph_tip")
    )
}

env_geoms = (
    set(range(m.ngeom))
    - robot_geoms
    - object_geoms
)

# Initialize the actual dynamic state at ACT frame 46.
d.qpos[:] = m.qpos0
d.qvel[:] = 0

d.qpos[qids] = np.deg2rad(path[0])

d.qpos[object_qadr:object_qadr+3] = object_xyz
d.qpos[object_qadr+3:object_qadr+7] = object_quat

d.ctrl[:] = 0
d.ctrl[act_ids] = np.deg2rad(path[0])

mujoco.mj_forward(m, d)

initial_object_pos = d.geom_xpos[og].copy()

START_HOLD_S = 1.0
MOVE_S = 6.0
END_HOLD_S = 2.0

dt = float(m.opt.timestep)

total_time = (
    START_HOLD_S
    + MOVE_S
    + END_HOLD_S
)

total_steps = int(np.ceil(total_time / dt))

q_start = np.deg2rad(path[0])
q_goal = np.deg2rad(path[-1])

max_tracking_error_deg = 0.0
max_environment_pen_mm = 0.0
max_internal_pen_mm = 0.0
max_nonpad_pen_mm = 0.0
max_object_xy_shift_mm = 0.0
max_object_z_shift_mm = 0.0

failure_reason = None
records = []

def smoothstep5(t):
    t = np.clip(t, 0.0, 1.0)
    return (
        10 * t**3
        - 15 * t**4
        + 6 * t**5
    )

def collision_metrics():

    result = {
        "environment_mm": 0.0,
        "internal_mm": 0.0,
        "nonpad_object_mm": 0.0
    }

    for c in d.contact[:d.ncon]:

        a = int(c.geom1)
        b = int(c.geom2)

        distance_mm = float(c.dist) * 1000

        ar = a in robot_geoms
        br = b in robot_geoms
        ao = a in object_geoms
        bo = b in object_geoms

        if (
            (ar and b in env_geoms)
            or (br and a in env_geoms)
        ):
            result["environment_mm"] = min(
                result["environment_mm"],
                distance_mm
            )

        elif ar and br:
            result["internal_mm"] = min(
                result["internal_mm"],
                distance_mm
            )

        elif (ar and bo) or (br and ao):
            rg = a if ar else b

            if rg not in tip_geoms:
                result["nonpad_object_mm"] = min(
                    result["nonpad_object_mm"],
                    distance_mm
                )

    return result

print("=" * 76)
print("B392.15 MUJOCO DYNAMIC PATH EXECUTION")
print("=" * 76)

print("TIMESTEP:", dt)
print("TOTAL_STEPS:", total_steps)
print("START_Q_DEG:", path[0].tolist())
print("GOAL_Q_DEG:", path[-1].tolist())

for step in range(total_steps):

    t = step * dt

    if t < START_HOLD_S:
        target = q_start.copy()

    elif t < START_HOLD_S + MOVE_S:

        progress = (
            t - START_HOLD_S
        ) / MOVE_S

        alpha = smoothstep5(progress)

        target = (
            q_start
            + alpha * (q_goal - q_start)
        )

    else:
        target = q_goal.copy()

    target = np.clip(
        target,
        limits[:, 0],
        limits[:, 1]
    )

    d.ctrl[act_ids] = target

    mujoco.mj_step(m, d)

    if (
        not np.all(np.isfinite(d.qpos))
        or not np.all(np.isfinite(d.qvel))
    ):
        failure_reason = "NONFINITE_STATE"
        break

    actual = d.qpos[qids].copy()

    error_deg = np.rad2deg(
        np.abs(actual - target)
    )

    tracking_error = float(
        np.max(error_deg)
    )

    max_tracking_error_deg = max(
        max_tracking_error_deg,
        tracking_error
    )

    collision = collision_metrics()

    max_environment_pen_mm = max(
        max_environment_pen_mm,
        -collision["environment_mm"]
    )

    max_internal_pen_mm = max(
        max_internal_pen_mm,
        -collision["internal_mm"]
    )

    max_nonpad_pen_mm = max(
        max_nonpad_pen_mm,
        -collision["nonpad_object_mm"]
    )

    object_pos = d.geom_xpos[og].copy()

    xy_shift_mm = float(
        np.linalg.norm(
            object_pos[:2]
            - initial_object_pos[:2]
        ) * 1000
    )

    z_shift_mm = float(
        abs(
            object_pos[2]
            - initial_object_pos[2]
        ) * 1000
    )

    max_object_xy_shift_mm = max(
        max_object_xy_shift_mm,
        xy_shift_mm
    )

    max_object_z_shift_mm = max(
        max_object_z_shift_mm,
        z_shift_mm
    )

    if step % 20 == 0:

        records.append({
            "step": step,
            "time_s": float(d.time),
            "target_deg": np.rad2deg(
                target
            ).tolist(),
            "actual_deg": np.rad2deg(
                actual
            ).tolist(),
            "tracking_error_deg": tracking_error,
            "collision": collision,
            "object_xy_shift_mm": xy_shift_mm,
            "object_z_shift_mm": z_shift_mm
        })

    # Stop when a serious collision or abnormal
    # object displacement is detected.
    if max_environment_pen_mm > 1.0:
        failure_reason = "ENVIRONMENT_COLLISION"
        break

    if max_internal_pen_mm > 1.0:
        failure_reason = "SELF_COLLISION"
        break

    if max_nonpad_pen_mm > 1.0:
        failure_reason = "NONPAD_OBJECT_COLLISION"
        break

    if max_object_xy_shift_mm > 5.0:
        failure_reason = "OBJECT_XY_DISPLACEMENT"
        break

    if max_object_z_shift_mm > 5.0:
        failure_reason = "OBJECT_Z_DISPLACEMENT"
        break

final_error_deg = float(
    np.max(
        np.rad2deg(
            np.abs(
                d.qpos[qids] - q_goal
            )
        )
    )
)

passed = bool(
    failure_reason is None
    and final_error_deg <= 2.0
    and max_environment_pen_mm <= 0.05
    and max_internal_pen_mm <= 0.05
    and max_nonpad_pen_mm <= 0.05
    and max_object_xy_shift_mm <= 2.0
    and max_object_z_shift_mm <= 2.0
)

summary = {
    "stage": "B392.15",
    "passed": passed,
    "failure_reason": failure_reason,
    "steps_executed": step + 1,
    "simulated_time_s": float(d.time),
    "final_error_deg": final_error_deg,
    "max_tracking_error_deg": max_tracking_error_deg,
    "max_environment_pen_mm": max_environment_pen_mm,
    "max_internal_pen_mm": max_internal_pen_mm,
    "max_nonpad_pen_mm": max_nonpad_pen_mm,
    "max_object_xy_shift_mm": max_object_xy_shift_mm,
    "max_object_z_shift_mm": max_object_z_shift_mm,
    "final_q_deg": np.rad2deg(
        d.qpos[qids]
    ).tolist(),
    "target_q_deg": path[-1].tolist(),
    "dynamic_grasp_verified": False,
    "hardware_connected": False,
    "torque_enabled": False,
    "active_scale": 0.0
}

(OUT / "B392_15_RESULTS.json").write_text(
    json.dumps({
        "summary": summary,
        "records": records
    }, indent=2, ensure_ascii=False)
)

print("\n========== SUMMARY ==========")

for key, value in summary.items():
    print(f"{key.upper()}: {value}")

print("\nRESULT_FILE:", OUT / "B392_15_RESULTS.json")

print("\n========== SAFETY ==========")
print("SOURCE_XML_MODIFIED=NO")
print("HARDWARE_CONNECTED=NO")
print("TORQUE_ENABLE=NO")
print("ACTIVE_SCALE=0.0")

print("\nB392.15 COMPLETE")
