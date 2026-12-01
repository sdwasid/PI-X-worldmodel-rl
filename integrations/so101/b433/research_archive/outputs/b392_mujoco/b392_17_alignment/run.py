import json
import os
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

OUT = Path("outputs/b392_mujoco/b392_17_alignment")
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

DYNAMIC = Path(
    "outputs/b392_mujoco/"
    "b392_15_dynamic/"
    "B392_15_RESULTS.json"
)

source = json.loads(SOURCE.read_text())
dynamic = json.loads(DYNAMIC.read_text())

assert dynamic["summary"]["passed"]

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

fixed_tips = [
    i for i in robot_geoms
    if geom_name(i).startswith(
        "fixed_jaw_sph_tip"
    )
]

moving_tips = [
    i for i in robot_geoms
    if geom_name(i).startswith(
        "moving_jaw_sph_tip"
    )
]

assert len(fixed_tips) == 3
assert len(moving_tips) == 3

q_ref = np.asarray(
    dynamic["summary"]["final_q_deg"],
    dtype=float
)

def evaluate(q):

    if np.any(q < limits[:, 0]):
        return None

    if np.any(q > limits[:, 1]):
        return None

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

        if (
            (ar and b in env_geoms)
            or (br and a in env_geoms)
        ):
            return None

        if ar and br:
            return None

        if (
            (ar and b in object_geoms)
            or (br and a in object_geoms)
        ):
            return None

    fixed = np.mean(
        [d.geom_xpos[i] for i in fixed_tips],
        axis=0
    )

    moving = np.mean(
        [d.geom_xpos[i] for i in moving_tips],
        axis=0
    )

    jaw_center = 0.5 * (fixed + moving)

    height_diff_mm = abs(
        moving[2] - fixed[2]
    ) * 1000

    xy_error_mm = (
        np.linalg.norm(
            jaw_center[:2]
            - object_xyz[:2]
        ) * 1000
    )

    object_top = (
        object_xyz[2]
        + m.geom_size[og][2]
    )

    lowest_tip_z = min(
        min(d.geom_xpos[i][2] for i in fixed_tips),
        min(d.geom_xpos[i][2] for i in moving_tips)
    )

    tip_clearance_mm = (
        lowest_tip_z - object_top
    ) * 1000

    delta_deg = float(
        np.linalg.norm(q - q_ref)
    )

    score = (
        2.0 * height_diff_mm
        + 1.0 * xy_error_mm
        + 0.1 * delta_deg
    )

    return {
        "q_deg": q.tolist(),
        "score": float(score),
        "height_diff_mm": float(height_diff_mm),
        "xy_error_mm": float(xy_error_mm),
        "tip_clearance_mm": float(tip_clearance_mm),
        "jaw_center_world": jaw_center.tolist(),
        "fixed_center_world": fixed.tolist(),
        "moving_center_world": moving.tolist()
    }

baseline = evaluate(q_ref)

assert baseline is not None

results = []

print("=" * 76)
print("B392.17 WRIST ALIGNMENT")
print("=" * 76)

print("BASELINE_Q:", q_ref.tolist())
print(
    "BASELINE_HEIGHT_DIFF_MM:",
    baseline["height_diff_mm"]
)
print(
    "BASELINE_XY_ERROR_MM:",
    baseline["xy_error_mm"]
)

for flex_delta in np.arange(-20, 20.1, 2.0):
    for roll_delta in np.arange(-30, 30.1, 2.0):

        q = q_ref.copy()

        q[3] += flex_delta
        q[4] += roll_delta

        result = evaluate(q)

        if result is None:
            continue

        result["flex_delta_deg"] = float(flex_delta)
        result["roll_delta_deg"] = float(roll_delta)

        results.append(result)

results.sort(key=lambda x: x["score"])

best = results[0] if results else None

print("\n========== SUMMARY ==========")

print("TESTED:", 21 * 31)
print("COLLISION_FREE:", len(results))

if best:

    print("BEST_Q_DEG:", best["q_deg"])

    print(
        "BEST_HEIGHT_DIFF_MM:",
        best["height_diff_mm"]
    )

    print(
        "BEST_XY_ERROR_MM:",
        best["xy_error_mm"]
    )

    print(
        "BEST_TIP_CLEARANCE_MM:",
        best["tip_clearance_mm"]
    )

    print(
        "BEST_WRIST_DELTA_DEG:",
        [
            best["flex_delta_deg"],
            best["roll_delta_deg"]
        ]
    )

    print(
        "HEIGHT_IMPROVEMENT_MM:",
        baseline["height_diff_mm"]
        - best["height_diff_mm"]
    )

else:
    print("BEST_Q_DEG: NONE")

output = OUT / "B392_17_RESULTS.json"

output.write_text(
    json.dumps({
        "stage": "B392.17",
        "baseline": baseline,
        "best": best,
        "collision_free_count": len(results),
        "top20": results[:20],
        "path_verified": False,
        "dynamic_grasp_verified": False,
        "hardware_connected": False,
        "active_scale": 0.0
    }, indent=2, ensure_ascii=False)
)

print("RESULT_FILE:", output)

print("\nACTIVE_SCALE=0.0")
print("HARDWARE_CONNECTED=NO")
print("TORQUE_ENABLE=NO")
print("B392.17 COMPLETE")
