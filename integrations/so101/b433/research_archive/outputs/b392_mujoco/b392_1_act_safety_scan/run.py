import os
import csv
import json
import hashlib
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs/b392_mujoco/b392_1_act_safety_scan")
ROOT.mkdir(parents=True, exist_ok=True)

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

source = json.loads(SOURCE.read_text())

scene_hash = hashlib.sha256(
    SCENE.read_bytes()
).hexdigest()

assert scene_hash == source["scene_hash"], (
    "SCENE_HASH_MISMATCH"
)

records = source["records"]

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

def get_id(kind, name):
    idx = mujoco.mj_name2id(m, kind, name)
    assert idx >= 0, name
    return int(idx)

def gname(idx):
    return (
        mujoco.mj_id2name(
            m,
            mujoco.mjtObj.mjOBJ_GEOM,
            int(idx)
        ) or f"geom_{idx}"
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
    get_id(
        mujoco.mjtObj.mjOBJ_JOINT,
        name
    )
    for name in joint_names
]

qids = np.array([
    int(m.jnt_qposadr[j])
    for j in jids
])

lower = np.array([
    m.jnt_range[j, 0]
    if m.jnt_limited[j]
    else -np.inf
    for j in jids
])

upper = np.array([
    m.jnt_range[j, 1]
    if m.jnt_limited[j]
    else np.inf
    for j in jids
])

og = get_id(
    mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom"
)

table = get_id(
    mujoco.mjtObj.mjOBJ_GEOM,
    "b386_table"
)

object_body = int(m.geom_bodyid[og])
oj = int(m.body_jntadr[object_body])
oq = int(m.jnt_qposadr[oj])

assert int(m.jnt_type[oj]) == int(
    mujoco.mjtJoint.mjJNT_FREE
), "OBJECT_NOT_FREE_JOINT"

tip_ids = {
    side: [
        get_id(
            mujoco.mjtObj.mjOBJ_GEOM,
            f"{side}_jaw_sph_tip{i}"
        )
        for i in (1, 2, 3)
    ]
    for side in ("fixed", "moving")
}

all_tips = set(
    tip_ids["fixed"] +
    tip_ids["moving"]
)

# Build the robot geom set from the kinematic
# subtree of the robot's six joints.
# This avoids assuming all non-world bodies
# belong to the robot.
robot_bodies = set()

for jid in jids:
    body = int(m.jnt_bodyid[jid])
    robot_bodies.add(body)

for body in range(1, m.nbody):
    parent = int(m.body_parentid[body])

    while parent > 0:
        if parent in robot_bodies:
            robot_bodies.add(body)
            break
        parent = int(m.body_parentid[parent])

robot_geoms = {
    i for i in range(m.ngeom)
    if int(m.geom_bodyid[i]) in robot_bodies
}

# Include robot collision geoms attached to
# the same bodies as the named joints.
assert all(
    idx in robot_geoms
    for idx in all_tips
), "ROBOT_GEOM_CLASSIFICATION_FAILED"

object_geoms = {
    i for i in range(m.ngeom)
    if int(m.geom_bodyid[i]) == object_body
}

environment_geoms = (
    set(range(m.ngeom))
    - robot_geoms
    - object_geoms
)

half = np.asarray(
    m.geom_size[og][:3],
    dtype=float
) * 1000

def signed_sphere_box_gap(point_mm, radius_mm):
    delta = np.abs(point_mm) - half

    outside = np.linalg.norm(
        np.maximum(delta, 0.0)
    )

    inside = min(
        float(np.max(delta)),
        0.0
    )

    return float(
        outside + inside - radius_mm
    )

def set_frame(record):

    q_deg = np.asarray(
        record["actual_deg"],
        dtype=float
    )

    if q_deg.shape != (6,):
        raise ValueError(
            f"INVALID_JOINT_SHAPE:{q_deg.shape}"
        )

    if not np.all(np.isfinite(q_deg)):
        raise ValueError(
            "NONFINITE_JOINT_VALUES"
        )

    q = np.deg2rad(q_deg)

    d.qpos[:] = m.qpos0
    d.qpos[qids] = q

    object_xyz = np.asarray(
        record["object_xyz"],
        dtype=float
    )

    quat = np.asarray(
        record["object_quaternion"],
        dtype=float
    )

    if (
        object_xyz.shape != (3,)
        or quat.shape != (4,)
        or not np.all(np.isfinite(object_xyz))
        or not np.all(np.isfinite(quat))
        or np.linalg.norm(quat) < 1e-10
    ):
        raise ValueError(
            "INVALID_OBJECT_POSE"
        )

    quat = quat / np.linalg.norm(quat)

    d.qpos[oq:oq+3] = object_xyz
    d.qpos[oq+3:oq+7] = quat

    d.qvel[:] = 0

    mujoco.mj_forward(m, d)

    limits_ok = bool(
        np.all(q >= lower - 1e-8)
        and np.all(q <= upper + 1e-8)
    )

    return limits_ok

def tip_gaps():

    R = d.geom_xmat[og].reshape(3, 3)
    center = d.geom_xpos[og]

    result = {}

    for side, ids in tip_ids.items():

        gaps = []

        for idx in ids:

            point = (
                R.T @ (
                    d.geom_xpos[idx] - center
                )
            ) * 1000

            radius = (
                float(m.geom_size[idx, 0])
                * 1000
            )

            gaps.append(
                signed_sphere_box_gap(
                    point,
                    radius
                )
            )

        result[side] = gaps

    return result

def contact_audit():

    categories = {
        "environment": [],
        "internal": [],
        "object_nonpad": [],
        "object_tip": [],
        "object_table": [],
        "other": [],
    }

    for k in range(d.ncon):

        c = d.contact[k]

        a = int(c.geom1)
        b = int(c.geom2)

        distance = float(c.dist) * 1000

        a_robot = a in robot_geoms
        b_robot = b in robot_geoms

        a_object = a in object_geoms
        b_object = b in object_geoms

        a_env = a in environment_geoms
        b_env = b in environment_geoms

        if (
            (a_robot and b_env)
            or (b_robot and a_env)
        ):
            category = "environment"

        elif a_robot and b_robot:
            category = "internal"

        elif (
            (a_robot and b_object)
            or (b_robot and a_object)
        ):

            robot_geom = a if a_robot else b

            if robot_geom in all_tips:
                category = "object_tip"
            else:
                category = "object_nonpad"

        elif (
            (a_object and b == table)
            or (b_object and a == table)
        ):
            category = "object_table"

        else:
            category = "other"

        categories[category].append({
            "geom1": gname(a),
            "geom2": gname(b),
            "distance_mm": distance
        })

    summary = {}

    for name, contacts in categories.items():

        worst = min(
            (x["distance_mm"] for x in contacts),
            default=0.0
        )

        summary[name] = {
            "count": len(contacts),
            "worst_mm": float(min(worst, 0.0)),
            "worst_contact": (
                min(
                    contacts,
                    key=lambda x: x["distance_mm"]
                )
                if contacts else None
            )
        }

    return summary

rows = []

print("=" * 78)
print("B392.1 FULL EP56 ACT SAFETY SCAN")
print("=" * 78)

print("TOTAL_FRAMES:", len(records))
print("SCENE_HASH:", scene_hash)
print("ROBOT_GEOMS:", len(robot_geoms))
print("ENVIRONMENT_GEOMS:", len(environment_geoms))

for index, record in enumerate(records):

    frame = index + 1

    limits_ok = set_frame(record)

    gaps = tip_gaps()
    contacts = contact_audit()

    all_gaps = (
        gaps["fixed"]
        + gaps["moving"]
    )

    min_tip_gap = float(min(all_gaps))

    environment = contacts["environment"]
    internal = contacts["internal"]
    nonpad = contacts["object_nonpad"]
    tip = contacts["object_tip"]

    no_object_contact = (
        nonpad["count"] == 0
        and tip["count"] == 0
    )

    strict_pass = bool(
        limits_ok
        and environment["worst_mm"] >= -0.05
        and internal["worst_mm"] >= -0.05
        and nonpad["worst_mm"] >= -0.05
        and min_tip_gap >= 3.0
        and no_object_contact
    )

    exploratory_pass = bool(
        limits_ok
        and environment["worst_mm"] >= -0.25
        and internal["worst_mm"] >= -0.25
        and nonpad["worst_mm"] >= -0.25
        and min_tip_gap >= 3.0
        and no_object_contact
    )

    row = {
        "frame": frame,
        "limits_ok": limits_ok,
        "environment_worst_mm":
            environment["worst_mm"],
        "internal_worst_mm":
            internal["worst_mm"],
        "object_nonpad_worst_mm":
            nonpad["worst_mm"],
        "object_tip_worst_mm":
            tip["worst_mm"],
        "object_tip_contacts":
            tip["count"],
        "object_nonpad_contacts":
            nonpad["count"],
        "min_tip_gap_mm":
            min_tip_gap,
        "fixed_min_gap_mm":
            float(min(gaps["fixed"])),
        "moving_min_gap_mm":
            float(min(gaps["moving"])),
        "strict_pass":
            strict_pass,
        "exploratory_pass":
            exploratory_pass,
        "q_deg":
            record["actual_deg"],
        "object_xyz":
            record["object_xyz"],
        "contacts":
            contacts
    }

    rows.append(row)

    if (
        frame == 1
        or frame % 20 == 0
        or frame == len(records)
    ):
        print(
            f"FRAME={frame:3d} "
            f"STRICT={strict_pass} "
            f"EXPLORE={exploratory_pass} "
            f"ENV={environment['worst_mm']:8.3f} "
            f"NONPAD={nonpad['worst_mm']:8.3f} "
            f"TIP_GAP={min_tip_gap:8.3f}"
        )

def intervals(values):

    result = []
    start = None

    for index, valid in enumerate(values, start=1):

        if valid and start is None:
            start = index

        if not valid and start is not None:
            result.append([start, index - 1])
            start = None

    if start is not None:
        result.append([start, len(values)])

    return result

strict_intervals = intervals([
    r["strict_pass"]
    for r in rows
])

explore_intervals = intervals([
    r["exploratory_pass"]
    for r in rows
])

strict_candidates = [
    r for r in rows
    if r["strict_pass"]
]

explore_candidates = [
    r for r in rows
    if r["exploratory_pass"]
]

last_strict = (
    strict_candidates[-1]
    if strict_candidates else None
)

last_explore = (
    explore_candidates[-1]
    if explore_candidates else None
)

# The latest passing frame is only a candidate.
# It is not automatically a valid switching point:
# the next action, approach path and grasp phase
# still require independent verification.

summary = {
    "stage": "B392.1",
    "total_frames": len(rows),
    "strict_pass_count":
        len(strict_candidates),
    "exploratory_pass_count":
        len(explore_candidates),
    "strict_intervals":
        strict_intervals,
    "exploratory_intervals":
        explore_intervals,
    "last_strict_candidate_frame":
        last_strict["frame"]
        if last_strict else None,
    "last_exploratory_candidate_frame":
        last_explore["frame"]
        if last_explore else None,
    "strict_candidate_validated_as_switch": False,
    "exploratory_candidate_validated_as_switch": False,
    "full_robot_trajectory_verified": False,
    "continuous_path_verified": False,
    "dynamic_grasp_verified": False,
    "source_modified": False,
    "hardware_connected": False,
    "torque_enabled": False,
    "active_scale": 0.0
}

json_path = ROOT / "B392_1_RESULTS.json"

json_path.write_text(
    json.dumps({
        "summary": summary,
        "rows": rows
    }, indent=2, ensure_ascii=False)
)

csv_path = ROOT / "B392_1_FRAMES.csv"

csv_columns = [
    "frame",
    "limits_ok",
    "environment_worst_mm",
    "internal_worst_mm",
    "object_nonpad_worst_mm",
    "object_tip_worst_mm",
    "object_tip_contacts",
    "object_nonpad_contacts",
    "min_tip_gap_mm",
    "fixed_min_gap_mm",
    "moving_min_gap_mm",
    "strict_pass",
    "exploratory_pass"
]

with csv_path.open("w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=csv_columns
    )

    writer.writeheader()

    for row in rows:
        writer.writerow({
            key: row[key]
            for key in csv_columns
        })

print("\n========== SUMMARY ==========")

print(
    "TOTAL_FRAMES:",
    len(rows)
)

print(
    "STRICT_PASS:",
    len(strict_candidates),
    "/",
    len(rows)
)

print(
    "EXPLORATORY_PASS:",
    len(explore_candidates),
    "/",
    len(rows)
)

print(
    "STRICT_INTERVALS:",
    strict_intervals
)

print(
    "EXPLORATORY_INTERVALS:",
    explore_intervals
)

print(
    "LAST_STRICT_CANDIDATE:",
    summary["last_strict_candidate_frame"]
)

print(
    "LAST_EXPLORATORY_CANDIDATE:",
    summary["last_exploratory_candidate_frame"]
)

print("RESULT_JSON:", json_path)
print("RESULT_CSV:", csv_path)

print("\n========== SAFETY ==========")
print("SOURCE_XML_MODIFIED=NO")
print("HARDWARE_CONNECTED=NO")
print("TORQUE_ENABLE=NO")
print("ACTIVE_SCALE=0.0")

print("\nB392.1 COMPLETE")
