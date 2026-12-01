import os
import json
import hashlib
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

OUT = Path("outputs/b392_mujoco/b392_6_feasibility")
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

GOALS = Path(
    "outputs/b391_mujoco/"
    "b391_62_global_collision/"
    "B391_62_RESULTS.json"
)

source = json.loads(SOURCE.read_text())

assert hashlib.sha256(
    SCENE.read_bytes()
).hexdigest() == source["scene_hash"]

records = source["records"]
goals = json.loads(GOALS.read_text())["results"]

goal = next(
    r for r in goals
    if r["frame"] == 119
    and r["seed_height_mm"] == 20
)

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

qids = [
    int(m.jnt_qposadr[j])
    for j in jids
]

og = mujoco.mj_name2id(
    m,
    mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom"
)

body = int(m.geom_bodyid[og])
oj = int(m.body_jntadr[body])
oq = int(m.jnt_qposadr[oj])

def name(i):
    return (
        mujoco.mj_id2name(
            m,
            mujoco.mjtObj.mjOBJ_GEOM,
            int(i)
        )
        or f"geom_{i}"
    )

robot_bodies = set(
    int(m.jnt_bodyid[j])
    for j in jids
)

for body_id in range(1, m.nbody):
    parent = int(m.body_parentid[body_id])

    while parent > 0:
        if parent in robot_bodies:
            robot_bodies.add(body_id)
            break
        parent = int(m.body_parentid[parent])

robot_geoms = {
    i for i in range(m.ngeom)
    if int(m.geom_bodyid[i]) in robot_bodies
}

object_geoms = {
    i for i in range(m.ngeom)
    if int(m.geom_bodyid[i]) == body
}

tip_geoms = {
    i for i in range(m.ngeom)
    if (
        name(i).startswith("fixed_jaw_sph_tip")
        or name(i).startswith("moving_jaw_sph_tip")
    )
}

environment_geoms = (
    set(range(m.ngeom))
    - robot_geoms
    - object_geoms
)

def evaluate(q_deg, record):

    d.qpos[:] = m.qpos0
    d.qpos[qids] = np.deg2rad(q_deg)

    d.qpos[oq:oq+3] = record["object_xyz"]

    quat = np.asarray(
        record["object_quaternion"],
        dtype=float
    )
    quat /= np.linalg.norm(quat)

    d.qpos[oq+3:oq+7] = quat
    d.qvel[:] = 0

    mujoco.mj_forward(m, d)

    categories = {
        "environment": [],
        "internal": [],
        "object_nonpad": [],
        "object_tip": []
    }

    for c in d.contact[:d.ncon]:

        a, b = int(c.geom1), int(c.geom2)
        dist = float(c.dist) * 1000

        a_robot = a in robot_geoms
        b_robot = b in robot_geoms
        a_object = a in object_geoms
        b_object = b in object_geoms

        if (
            (a_robot and b in environment_geoms)
            or (b_robot and a in environment_geoms)
        ):
            category = "environment"

        elif a_robot and b_robot:
            category = "internal"

        elif (
            (a_robot and b_object)
            or (b_robot and a_object)
        ):
            robot_geom = a if a_robot else b
            category = (
                "object_tip"
                if robot_geom in tip_geoms
                else "object_nonpad"
            )

        else:
            continue

        categories[category].append({
            "geom1": name(a),
            "geom2": name(b),
            "distance_mm": dist
        })

    summary = {}

    for category, contacts in categories.items():

        worst = min(
            (c["distance_mm"] for c in contacts),
            default=0.0
        )

        summary[category] = {
            "count": len(contacts),
            "worst_mm": float(min(worst, 0.0)),
            "worst_pair": (
                min(
                    contacts,
                    key=lambda x: x["distance_mm"]
                )
                if contacts else None
            )
        }

    summary["non_tip_collision_pass"] = all(
        summary[key]["worst_mm"] >= -0.05
        for key in (
            "environment",
            "internal",
            "object_nonpad"
        )
    )

    return summary

q_start = np.asarray(
    records[45]["actual_deg"],
    dtype=float
)

q_goal = np.asarray(
    goal["after"]["q_deg"],
    dtype=float
)

q_start_open = q_start.copy()
q_start_open[5] = 45.0

q_goal_open = q_goal.copy()
q_goal_open[5] = 45.0

# Planning uses the pre-contact object pose.
# The same fixed object pose is used at every
# endpoint and closure sample.
record = records[45]

tests = {
    "ACT_FRAME46": q_start,
    "ACT_FRAME46_OPEN45": q_start_open,
    "GOAL_ORIGINAL": q_goal,
    "GOAL_OPEN45": q_goal_open
}

results = {}

print("=" * 76)
print("B392.6 START GOAL AND CLOSURE FEASIBILITY")
print("=" * 76)

for label, q in tests.items():

    result = evaluate(q, record)
    results[label] = result

    print(f"\n========== {label} ==========")

    for key in (
        "environment",
        "internal",
        "object_nonpad",
        "object_tip"
    ):
        c = result[key]
        print(
            f"{key}: "
            f"COUNT={c['count']} "
            f"WORST={c['worst_mm']:.3f}mm "
            f"PAIR={c['worst_pair']}"
        )

    print(
        "NON_TIP_COLLISION_PASS:",
        result["non_tip_collision_pass"]
    )

closure = []

print("\n========== GOAL CLOSURE SWEEP ==========")

for angle in np.linspace(
    45.0,
    float(q_goal[5]),
    31
):

    q = q_goal_open.copy()
    q[5] = angle

    result = evaluate(q, record)

    closure.append({
        "gripper_deg": float(angle),
        "result": result
    })

    print(
        f"GRIPPER={angle:7.3f} "
        f"ENV={result['environment']['worst_mm']:8.3f} "
        f"NONPAD={result['object_nonpad']['worst_mm']:8.3f} "
        f"TIP={result['object_tip']['worst_mm']:8.3f} "
        f"PASS={result['non_tip_collision_pass']}"
    )

output = OUT / "B392_6_RESULTS.json"

output.write_text(
    json.dumps({
        "stage": "B392.6",
        "object_pose_source_frame": 46,
        "tests": results,
        "closure": closure,
        "all_closure_non_tip_pass": all(
            r["result"]["non_tip_collision_pass"]
            for r in closure
        ),
        "path_planning_executed": False,
        "dynamic_grasp_verified": False,
        "source_modified": False,
        "hardware_connected": False,
        "torque_enabled": False,
        "active_scale": 0.0
    }, indent=2, ensure_ascii=False)
)

print("\n========== SUMMARY ==========")

print(
    "START_PASS:",
    results["ACT_FRAME46"]["non_tip_collision_pass"]
)

print(
    "START_OPEN45_PASS:",
    results["ACT_FRAME46_OPEN45"]["non_tip_collision_pass"]
)

print(
    "GOAL_OPEN45_PASS:",
    results["GOAL_OPEN45"]["non_tip_collision_pass"]
)

print(
    "CLOSURE_PASS:",
    all(
        r["result"]["non_tip_collision_pass"]
        for r in closure
    )
)

print("RESULT_FILE:", output)

print("\n========== SAFETY ==========")
print("SOURCE_XML_MODIFIED=NO")
print("HARDWARE_CONNECTED=NO")
print("TORQUE_ENABLE=NO")
print("ACTIVE_SCALE=0.0")

print("\nB392.6 COMPLETE")
