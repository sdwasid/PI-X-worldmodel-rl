import os
import json
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

OUT = Path("outputs/b392_mujoco/b392_25_gripper_collision")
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

PREVIOUS = Path(
    "outputs/b392_mujoco/"
    "b392_22_dynamic/"
    "B392_22_RESULTS.json"
)

source = json.loads(SOURCE.read_text())
previous = json.loads(PREVIOUS.read_text())

assert previous["summary"]["passed"]

record = source["records"][45]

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

assert og >= 0

ob = int(m.geom_bodyid[og])
oj = int(m.body_jntadr[ob])
oq = int(m.jnt_qposadr[oj])

q_ref = np.asarray(
    previous["summary"]["final_q_deg"],
    dtype=float
)

xyz = np.asarray(
    record["object_xyz"],
    dtype=float
)

quat = np.asarray(
    record["object_quaternion"],
    dtype=float
)

quat /= np.linalg.norm(quat)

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

def geom_name(gid):
    return (
        mujoco.mj_id2name(
            m,
            mujoco.mjtObj.mjOBJ_GEOM,
            gid
        ) or f"geom_{gid}"
    )

def initialize(gripper_deg):

    q = q_ref.copy()
    q[5] = gripper_deg

    d.qpos[:] = m.qpos0
    d.qvel[:] = 0

    d.qpos[qids] = np.deg2rad(q)

    d.qpos[oq:oq+3] = xyz
    d.qpos[oq+3:oq+7] = quat

    mujoco.mj_forward(m, d)

def collect():

    result = {
        "object_contacts": [],
        "environment_contacts": [],
        "internal_contacts": [],
        "background_contacts": []
    }

    for c in d.contact[:d.ncon]:

        a = int(c.geom1)
        b = int(c.geom2)

        ar = a in robot_geoms
        br = b in robot_geoms

        entry = {
            "geom1": geom_name(a),
            "geom2": geom_name(b),
            "distance_mm": float(c.dist * 1000),
            "penetration_mm": float(
                max(0.0, -c.dist * 1000)
            )
        }

        if (
            (ar and b in object_geoms)
            or (br and a in object_geoms)
        ):
            result["object_contacts"].append(entry)

        elif (
            (ar and b in env_geoms)
            or (br and a in env_geoms)
        ):
            result["environment_contacts"].append(entry)

        elif ar and br:
            result["internal_contacts"].append(entry)

        else:
            result["background_contacts"].append(entry)

    return result

def scan(mode):

    records = []

    for angle in np.linspace(45.0, 0.0, 91):

        initialize(float(angle))

        contacts = collect()

        records.append({
            "gripper_deg": float(angle),
            **contacts
        })

    return records

print("=" * 76)
print("B392.25 GRIPPER COLLISION SCAN")
print("=" * 76)

print("SCENE:", SCENE)
print("GRIPPER_RANGE_DEG: 45 TO 0")
print("STEP_DEG: 0.5")

baseline = scan("baseline")

disabled_names = [
    "moving_jaw_box2",
    "moving_jaw_box3"
]

modified = {}

for name in disabled_names:

    gid = mujoco.mj_name2id(
        m,
        mujoco.mjtObj.mjOBJ_GEOM,
        name
    )

    assert gid >= 0, name

    modified[gid] = (
        int(m.geom_contype[gid]),
        int(m.geom_conaffinity[gid])
    )

    m.geom_contype[gid] = 1
    m.geom_conaffinity[gid] = 1

enabled = scan("enabled")

for gid, (ct, ca) in modified.items():
    m.geom_contype[gid] = ct
    m.geom_conaffinity[gid] = ca

def summarize(records):

    object_angles = []
    env_angles = []
    internal_angles = []

    max_object_pen = 0.0
    max_env_pen = 0.0
    max_internal_pen = 0.0

    for r in records:

        angle = r["gripper_deg"]

        if r["object_contacts"]:
            object_angles.append(angle)

        if r["environment_contacts"]:
            env_angles.append(angle)

        if r["internal_contacts"]:
            internal_angles.append(angle)

        for c in r["object_contacts"]:
            max_object_pen = max(
                max_object_pen,
                c["penetration_mm"]
            )

        for c in r["environment_contacts"]:
            max_env_pen = max(
                max_env_pen,
                c["penetration_mm"]
            )

        for c in r["internal_contacts"]:
            max_internal_pen = max(
                max_internal_pen,
                c["penetration_mm"]
            )

    return {
        "object_contact_angles": object_angles,
        "environment_contact_angles": env_angles,
        "internal_contact_angles": internal_angles,
        "max_object_pen_mm": max_object_pen,
        "max_environment_pen_mm": max_env_pen,
        "max_internal_pen_mm": max_internal_pen
    }

base_summary = summarize(baseline)
enabled_summary = summarize(enabled)

def contact_pairs(records):

    pairs = set()

    for r in records:
        for category in (
            "object_contacts",
            "environment_contacts",
            "internal_contacts"
        ):
            for c in r[category]:
                pairs.add((
                    category,
                    *sorted([
                        c["geom1"],
                        c["geom2"]
                    ])
                ))

    return pairs

new_pairs = sorted(
    contact_pairs(enabled)
    - contact_pairs(baseline)
)

output = OUT / "B392_25_RESULTS.json"

output.write_text(
    json.dumps({
        "stage": "B392.25",
        "baseline_summary": base_summary,
        "enabled_summary": enabled_summary,
        "new_contact_pairs": new_pairs,
        "baseline_records": baseline,
        "enabled_records": enabled,
        "static_scan_only": True,
        "descent_verified": False,
        "dynamic_grasp_verified": False,
        "original_xml_modified": False,
        "hardware_connected": False,
        "active_scale": 0.0
    }, indent=2, ensure_ascii=False)
)

print("\n========== BASELINE ==========")
print(
    json.dumps(
        base_summary,
        indent=2
    )
)

print("\n========== ENABLED ==========")
print(
    json.dumps(
        enabled_summary,
        indent=2
    )
)

print("\n========== NEW CONTACT PAIRS ==========")
for pair in new_pairs[:30]:
    print(pair)

print("\n========== SUMMARY ==========")
print("BASELINE_OBJECT_CONTACT_STEPS:",
      len(base_summary["object_contact_angles"]))
print("ENABLED_OBJECT_CONTACT_STEPS:",
      len(enabled_summary["object_contact_angles"]))
print("BASELINE_ENV_CONTACT_STEPS:",
      len(base_summary["environment_contact_angles"]))
print("ENABLED_ENV_CONTACT_STEPS:",
      len(enabled_summary["environment_contact_angles"]))
print("BASELINE_INTERNAL_CONTACT_STEPS:",
      len(base_summary["internal_contact_angles"]))
print("ENABLED_INTERNAL_CONTACT_STEPS:",
      len(enabled_summary["internal_contact_angles"]))
print("NEW_CONTACT_PAIR_COUNT:", len(new_pairs))
print("STATIC_SCAN_ONLY: True")
print("DESCENT_VERIFIED: False")
print("DYNAMIC_GRASP_VERIFIED: False")
print("ORIGINAL_XML_MODIFIED: False")
print("RESULT_FILE:", output)

print("\nACTIVE_SCALE=0.0")
print("HARDWARE_CONNECTED=NO")
print("TORQUE_ENABLE=NO")
print("B392.25 COMPLETE")
