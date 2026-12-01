import os
import json
import hashlib
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs/b391_mujoco")

SCENE = Path(
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/"
    "scene_b388_1_gap50.xml"
)

SOURCE = ROOT / (
    "b391_21_3_camera_collision_ablation/"
    "EP56_CONTACT_EXCLUDED/"
    "B391_21_3_EP56_CONTACT_EXCLUDED.json"
)

PREVIOUS = ROOT / (
    "b391_62_global_collision/"
    "B391_62_RESULTS.json"
)

OUT = ROOT / "b391_63_global_audit"
OUT.mkdir(parents=True, exist_ok=True)

source = json.loads(SOURCE.read_text())
previous = json.loads(PREVIOUS.read_text())["results"]

assert hashlib.sha256(
    SCENE.read_bytes()
).hexdigest() == source["scene_hash"]

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

def geom_name(i):
    return (
        mujoco.mj_id2name(
            m,
            mujoco.mjtObj.mjOBJ_GEOM,
            i
        ) or f"geom_{i}"
    )

def geom_id(name):
    i = mujoco.mj_name2id(
        m,
        mujoco.mjtObj.mjOBJ_GEOM,
        name
    )
    assert i >= 0, name
    return int(i)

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
        m,
        mujoco.mjtObj.mjOBJ_JOINT,
        n
    )
    for n in joint_names
]

assert all(i >= 0 for i in jids)

qids = [
    int(m.jnt_qposadr[i])
    for i in jids
]

og = geom_id("b386_object_geom")

body = int(m.geom_bodyid[og])
oj = int(m.body_jntadr[body])
oq = int(m.jnt_qposadr[oj])

table_id = geom_id("b386_table")

# The object and table are not robot parts.
excluded = {og, table_id}

def classify(a, b):

    body_a = int(m.geom_bodyid[a])
    body_b = int(m.geom_bodyid[b])

    name_a = geom_name(a)
    name_b = geom_name(b)

    if og in (a, b):
        return "OBJECT_CONTACT"

    if table_id in (a, b):
        return "TABLE_CONTACT"

    world_a = body_a == 0
    world_b = body_b == 0

    if world_a != world_b:
        return "ROBOT_ENVIRONMENT"

    if not world_a and not world_b:
        return "ROBOT_INTERNAL"

    return "WORLD_WORLD"

results = []

print("=" * 78)
print("B391.63 GLOBAL CONTACT AUDIT")
print("=" * 78)

for row in previous:

    frame = int(row["frame"])
    height = int(row["seed_height_mm"])

    record = source["records"][frame - 1]

    q = np.deg2rad(
        np.asarray(
            row["after"]["q_deg"],
            dtype=float
        )
    )

    d.qpos[:] = m.qpos0
    d.qpos[qids] = q

    d.qpos[oq:oq+3] = record["object_xyz"]

    quat = np.asarray(
        record["object_quaternion"],
        dtype=float
    )

    quat /= np.linalg.norm(quat)

    d.qpos[oq+3:oq+7] = quat
    d.qvel[:] = 0

    mujoco.mj_forward(m, d)

    contacts = []

    for k in range(d.ncon):

        c = d.contact[k]

        a = int(c.geom1)
        b = int(c.geom2)

        contacts.append({
            "geom1": geom_name(a),
            "geom2": geom_name(b),
            "body1": mujoco.mj_id2name(
                m,
                mujoco.mjtObj.mjOBJ_BODY,
                int(m.geom_bodyid[a])
            ),
            "body2": mujoco.mj_id2name(
                m,
                mujoco.mjtObj.mjOBJ_BODY,
                int(m.geom_bodyid[b])
            ),
            "category": classify(a, b),
            "distance_mm": float(c.dist) * 1000
        })

    contacts.sort(
        key=lambda x: x["distance_mm"]
    )

    categories = [
        "ROBOT_ENVIRONMENT",
        "ROBOT_INTERNAL",
        "OBJECT_CONTACT",
        "TABLE_CONTACT",
        "WORLD_WORLD"
    ]

    summary = {}

    for category in categories:

        subset = [
            c for c in contacts
            if c["category"] == category
        ]

        summary[category] = {
            "count": len(subset),
            "worst_mm": min(
                [c["distance_mm"] for c in subset],
                default=0.0
            ),
            "worst_contacts": subset[:5]
        }

    result = {
        "frame": frame,
        "seed_height_mm": height,
        "q_deg": row["after"]["q_deg"],
        "summary": summary,
        "all_contacts": contacts
    }

    results.append(result)

    print(
        f"\n========== FRAME={frame} "
        f"HEIGHT={height} =========="
    )

    for category in categories:

        s = summary[category]

        print(
            f"{category:20s} "
            f"COUNT={s['count']:3d} "
            f"WORST_MM={s['worst_mm']:9.4f}"
        )

        for c in s["worst_contacts"][:3]:

            print(
                " ",
                c["geom1"],
                "<->",
                c["geom2"],
                round(c["distance_mm"], 4)
            )

output = OUT / "B391_63_RESULTS.json"

output.write_text(
    json.dumps({
        "stage": "B391.63",
        "results": results,
        "static_only": True,
        "contact_classification": "body-based",
        "robot_internal_may_include_expected_contacts": True,
        "environment_contacts_not_yet_policy_filtered": True,
        "path_verified": False,
        "grasp_dynamics_verified": False,
        "source_modified": False,
        "hardware_connected": False,
        "torque_enabled": False,
        "active_scale": 0.0
    }, indent=2, ensure_ascii=False)
)

print("\n========== SUMMARY ==========")

for category in [
    "ROBOT_ENVIRONMENT",
    "ROBOT_INTERNAL"
]:

    worst = min(
        r["summary"][category]["worst_mm"]
        for r in results
    )

    print(
        category,
        "GLOBAL_WORST_MM=",
        round(worst, 4)
    )

print("TOTAL_CANDIDATES:", len(results))
print("RESULT_FILE:", output)

print("\n========== SAFETY ==========")
print("SOURCE_XML_MODIFIED=NO")
print("HARDWARE_CONNECTED=NO")
print("TORQUE_ENABLE=NO")
print("ACTIVE_SCALE=0.0")

print("\nB391.63 COMPLETE")
