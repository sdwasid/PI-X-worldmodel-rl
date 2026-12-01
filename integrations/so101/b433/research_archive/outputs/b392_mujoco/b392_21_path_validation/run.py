import os
import json
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

OUT = Path(
    "outputs/b392_mujoco/b392_21_path_validation"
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
    "b392_15_dynamic/"
    "B392_15_RESULTS.json"
)

GOAL_FILE = Path(
    "outputs/b392_mujoco/"
    "b392_19_height_constrained/"
    "B392_19_RESULTS.json"
)

source = json.loads(SOURCE.read_text())
start_data = json.loads(START_FILE.read_text())
goal_data = json.loads(GOAL_FILE.read_text())

assert start_data["summary"]["passed"]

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

limits = np.rad2deg(
    np.array([
        m.jnt_range[j]
        for j in jids
    ])
)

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

max_step_deg = 0.5

steps = max(
    1,
    int(
        np.ceil(
            np.max(
                np.abs(goal_q - start_q)
            ) / max_step_deg
        )
    )
)

failures = []

max_env_pen = 0.0
max_object_pen = 0.0
max_internal_pen = 0.0

print("=" * 76)
print("B392.21 STATIC PATH VALIDATION")
print("=" * 76)

print("START_Q:", start_q.tolist())
print("GOAL_Q:", goal_q.tolist())
print("INTERPOLATION_STEPS:", steps)
print("MAX_STEP_DEG:", max_step_deg)

for step in range(steps + 1):

    alpha = step / steps

    q = (
        (1.0 - alpha) * start_q
        + alpha * goal_q
    )

    if (
        np.any(q < limits[:, 0] - 1e-8)
        or np.any(q > limits[:, 1] + 1e-8)
    ):
        failures.append({
            "step": step,
            "type": "JOINT_LIMIT",
            "q_deg": q.tolist()
        })
        continue

    d.qpos[:] = m.qpos0
    d.qvel[:] = 0

    d.qpos[qids] = np.deg2rad(q)

    d.qpos[oq:oq+3] = object_xyz
    d.qpos[oq+3:oq+7] = object_quat

    mujoco.mj_forward(m, d)

    for c in d.contact[:d.ncon]:

        if c.dist >= -0.00005:
            continue

        a = int(c.geom1)
        b = int(c.geom2)

        ar = a in robot_geoms
        br = b in robot_geoms

        penetration_mm = (
            -float(c.dist) * 1000
        )

        collision_type = None

        if (
            (ar and b in env_geoms)
            or (br and a in env_geoms)
        ):
            collision_type = "ENVIRONMENT"
            max_env_pen = max(
                max_env_pen,
                penetration_mm
            )

        elif (
            (ar and b in object_geoms)
            or (br and a in object_geoms)
        ):
            collision_type = "OBJECT"
            max_object_pen = max(
                max_object_pen,
                penetration_mm
            )

        elif ar and br:
            collision_type = "INTERNAL"
            max_internal_pen = max(
                max_internal_pen,
                penetration_mm
            )

        if collision_type:

            failures.append({
                "step": step,
                "alpha": alpha,
                "type": collision_type,
                "penetration_mm": penetration_mm,
                "geom1": geom_name(a),
                "geom2": geom_name(b)
            })

passed = len(failures) == 0

result = {
    "stage": "B392.21",
    "passed": passed,
    "start_q_deg": start_q.tolist(),
    "goal_q_deg": goal_q.tolist(),
    "interpolation_steps": steps,
    "max_step_deg": max_step_deg,
    "max_env_pen_mm": max_env_pen,
    "max_object_pen_mm": max_object_pen,
    "max_internal_pen_mm": max_internal_pen,
    "failure_count": len(failures),
    "first_failures": failures[:20],
    "dynamic_path_verified": False,
    "dynamic_grasp_verified": False,
    "hardware_connected": False,
    "active_scale": 0.0
}

output = OUT / "B392_21_RESULTS.json"

output.write_text(
    json.dumps(
        result,
        indent=2,
        ensure_ascii=False
    )
)

print("\n========== SUMMARY ==========")
print("PASSED:", passed)
print("FAILURE_COUNT:", len(failures))
print("MAX_ENV_PEN_MM:", max_env_pen)
print("MAX_OBJECT_PEN_MM:", max_object_pen)
print("MAX_INTERNAL_PEN_MM:", max_internal_pen)

if failures:
    print("FIRST_FAILURE:", failures[0])

print("DYNAMIC_PATH_VERIFIED: False")
print("DYNAMIC_GRASP_VERIFIED: False")
print("RESULT_FILE:", output)

print("\nACTIVE_SCALE=0.0")
print("HARDWARE_CONNECTED=NO")
print("TORQUE_ENABLE=NO")
print("B392.21 COMPLETE")
