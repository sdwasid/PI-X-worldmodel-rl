import os
import json
import hashlib
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs/b391_mujoco")

scene = Path(
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/"
    "scene_b388_1_gap50.xml"
)

source_path = ROOT / (
    "b391_21_3_camera_collision_ablation/"
    "EP56_CONTACT_EXCLUDED/"
    "B391_21_3_EP56_CONTACT_EXCLUDED.json"
)

goal_path = ROOT / (
    "b391_62_global_collision/"
    "B391_62_RESULTS.json"
)

out = ROOT / "b391_68_pregrasp_diagnosis"
out.mkdir(parents=True, exist_ok=True)

source = json.loads(source_path.read_text())
goals = json.loads(goal_path.read_text())["results"]

assert hashlib.sha256(
    scene.read_bytes()
).hexdigest() == source["scene_hash"]

goal = next(
    r for r in goals
    if r["frame"] == 119
    and r["seed_height_mm"] == 20
)

record = source["records"][118]

m = mujoco.MjModel.from_xml_path(str(scene))
d = mujoco.MjData(m)

def gid(name):
    result = mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_GEOM, name
    )
    assert result >= 0, name
    return int(result)

def gname(i):
    return (
        mujoco.mj_id2name(
            m, mujoco.mjtObj.mjOBJ_GEOM, int(i)
        ) or f"geom_{i}"
    )

joint_names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

jids = [
    mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_JOINT, n
    )
    for n in joint_names
]

assert all(j >= 0 for j in jids)

qids = np.array([
    int(m.jnt_qposadr[j])
    for j in jids
])

og = gid("b386_object_geom")
table = gid("b386_table")

body = int(m.geom_bodyid[og])
oj = int(m.body_jntadr[body])
oq = int(m.jnt_qposadr[oj])

tip_ids = [
    gid(f"{side}_jaw_sph_tip{i}")
    for side in ("fixed", "moving")
    for i in (1, 2, 3)
]

tip_set = set(tip_ids)

q_goal = np.deg2rad(
    np.asarray(goal["after"]["q_deg"], dtype=float)
)

def set_state(q):
    d.qpos[:] = m.qpos0
    d.qpos[qids] = q

    d.qpos[oq:oq+3] = record["object_xyz"]

    quat = np.asarray(
        record["object_quaternion"], dtype=float
    )
    quat /= np.linalg.norm(quat)

    d.qpos[oq+3:oq+7] = quat
    d.qvel[:] = 0

    mujoco.mj_forward(m, d)

def signed_box_gap(local_point_mm, radius_mm):
    half = np.asarray(m.geom_size[og][:3]) * 1000
    delta = np.abs(local_point_mm) - half

    outside = np.linalg.norm(
        np.maximum(delta, 0)
    )
    inside = min(float(np.max(delta)), 0.0)

    return float(outside + inside - radius_mm)

def tip_geometry():
    R = d.geom_xmat[og].reshape(3, 3)
    center = d.geom_xpos[og]

    points = []
    radii = []

    for i in tip_ids:
        p = (
            R.T @ (d.geom_xpos[i] - center)
        ) * 1000

        points.append(p)
        radii.append(float(m.geom_size[i, 0]) * 1000)

    return np.asarray(points), np.asarray(radii)

def contacts_summary():
    result = {
        "environment_worst_mm": 0.0,
        "object_nonpad_worst_mm": 0.0,
        "object_tip_worst_mm": 0.0,
        "object_robot_contacts": 0,
    }

    for k in range(d.ncon):
        c = d.contact[k]
        a, b = int(c.geom1), int(c.geom2)
        dist = float(c.dist) * 1000

        if og in (a, b):
            other = b if a == og else a

            if other == table:
                continue

            result["object_robot_contacts"] += 1

            key = (
                "object_tip_worst_mm"
                if other in tip_set
                else "object_nonpad_worst_mm"
            )
            result[key] = min(result[key], dist)

        else:
            ba = int(m.geom_bodyid[a])
            bb = int(m.geom_bodyid[b])

            if ba == 0 or bb == 0:
                result["environment_worst_mm"] = min(
                    result["environment_worst_mm"], dist
                )

    return result

print("=" * 72)
print("B391.68 CARTESIAN RETREAT AND GRIPPER OPENING AUDIT")
print("=" * 72)

set_state(q_goal)

points, radii = tip_geometry()

print("\n========== GOAL TIP GEOMETRY ==========")

for i, (p, r) in enumerate(zip(points, radii)):
    print(
        f"TIP{i+1}: "
        f"LOCAL_MM={np.round(p,3).tolist()} "
        f"RADIUS_MM={r:.3f} "
        f"GAP_MM={signed_box_gap(p,r):.3f}"
    )

# Virtual translation only:
# shift the six sphere centers relative to the object.
# This does NOT move the complete robot and is not a
# robot/environment collision validation.
directions = {
    "+X": [1, 0, 0],
    "-X": [-1, 0, 0],
    "+Y": [0, 1, 0],
    "-Y": [0, -1, 0],
    "+Z": [0, 0, 1],
    "-Z": [0, 0, -1],
}

distances = [3, 5, 10, 15, 20, 30, 40, 60]

translation_results = []

print("\n========== VIRTUAL CARTESIAN RETREAT ==========")

for direction_name, direction in directions.items():
    direction = np.asarray(direction, dtype=float)

    for distance in distances:
        shifted = points + distance * direction

        gaps = [
            signed_box_gap(p, r)
            for p, r in zip(shifted, radii)
        ]

        minimum = float(min(gaps))

        passed = minimum >= 3.0

        translation_results.append({
            "direction": direction_name,
            "distance_mm": distance,
            "min_tip_gap_mm": minimum,
            "tip_clearance_pass": bool(passed)
        })

        print(
            f"DIR={direction_name:2s} "
            f"DIST={distance:2d}mm "
            f"MIN_TIP_GAP={minimum:8.3f}mm "
            f"PASS={passed}"
        )

# Actual MuJoCo kinematics for gripper joint sweep.
gripper_jid = jids[5]
limited = bool(m.jnt_limited[gripper_jid])

if limited:
    low, high = map(
        float, m.jnt_range[gripper_jid]
    )
else:
    low = high = None

print("\n========== GRIPPER JOINT ==========")
print("JOINT_TYPE:", int(m.jnt_type[gripper_jid]))
print("JOINT_LIMITED:", limited)
print("RANGE_RAD:", [low, high])
print("GOAL_RAD:", float(q_goal[5]))

# Only scan the model's declared limits.
# If the gripper has no declared limits, do not
# invent an opening range.
gripper_results = []

if limited and high > low:
    samples = np.linspace(low, high, 21)

    for value in samples:
        q = q_goal.copy()
        q[5] = value

        set_state(q)

        p, r = tip_geometry()

        gaps = [
            signed_box_gap(x, radius)
            for x, radius in zip(p, r)
        ]

        cs = contacts_summary()

        # Distance between the two groups of tip centers.
        fixed_center = np.mean(
            [
                d.geom_xpos[i]
                for i in tip_ids[:3]
            ],
            axis=0
        )

        moving_center = np.mean(
            [
                d.geom_xpos[i]
                for i in tip_ids[3:]
            ],
            axis=0
        )

        jaw_center_distance = float(
            np.linalg.norm(
                fixed_center - moving_center
            ) * 1000
        )

        row = {
            "gripper_deg": float(np.rad2deg(value)),
            "min_tip_gap_mm": float(min(gaps)),
            "jaw_center_distance_mm": jaw_center_distance,
            **cs
        }

        gripper_results.append(row)

        print(
            f"GRIPPER={row['gripper_deg']:8.3f}deg "
            f"JAW_CENTER={jaw_center_distance:8.3f}mm "
            f"TIP_GAP={row['min_tip_gap_mm']:8.3f}mm "
            f"ENV={cs['environment_worst_mm']:8.3f}mm "
            f"NONPAD={cs['object_nonpad_worst_mm']:8.3f}mm "
            f"OBJ_CONTACTS={cs['object_robot_contacts']}"
        )
else:
    print("GRIPPER_SWEEP_SKIPPED: NO_VALID_DECLARED_LIMITS")

output = out / "B391_68_RESULTS.json"

output.write_text(
    json.dumps({
        "stage": "B391.68",
        "frame": 119,
        "seed_height_mm": 20,
        "translation_results": translation_results,
        "gripper_results": gripper_results,
        "virtual_translation_only": True,
        "full_robot_cartesian_ik_verified": False,
        "gripper_opening_direction_verified": False,
        "path_verified": False,
        "dynamics_verified": False,
        "source_modified": False,
        "hardware_connected": False,
        "torque_enabled": False,
        "active_scale": 0.0
    }, indent=2, ensure_ascii=False)
)

passing = [
    x for x in translation_results
    if x["tip_clearance_pass"]
]

print("\n========== SUMMARY ==========")
print(
    "VIRTUAL_RETREAT_PASS:",
    len(passing), "/", len(translation_results)
)

print(
    "GRIPPER_SWEEP_SAMPLES:",
    len(gripper_results)
)

print("RESULT_FILE:", output)

print("\n========== SAFETY ==========")
print("SOURCE_XML_MODIFIED=NO")
print("HARDWARE_CONNECTED=NO")
print("TORQUE_ENABLE=NO")
print("ACTIVE_SCALE=0.0")

print("\nB391.68 COMPLETE")
