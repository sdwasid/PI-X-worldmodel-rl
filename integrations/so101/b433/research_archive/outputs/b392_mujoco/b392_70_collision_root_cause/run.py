import os
import json
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs")
OUT = ROOT / "b392_mujoco/b392_70_collision_root_cause"
OUT.mkdir(parents=True, exist_ok=True)

SCENE = ROOT / (
    "b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/"
    "scene_b388_1_gap50.xml"
)

SOURCE = ROOT / (
    "b391_mujoco/"
    "b391_21_3_camera_collision_ablation/"
    "EP56_CONTACT_EXCLUDED/"
    "B391_21_3_EP56_CONTACT_EXCLUDED.json"
)

P69 = ROOT / (
    "b392_mujoco/"
    "b392_69_wrist_optimization/"
    "B392_69_RESULTS.json"
)

source = json.loads(SOURCE.read_text())
p69 = json.loads(P69.read_text())

record = source["records"][45]

xyz = np.asarray(record["object_xyz"], dtype=float)
quat = np.asarray(record["object_quaternion"], dtype=float)
quat /= np.linalg.norm(quat)

rot = np.zeros(9)
mujoco.mju_quat2Mat(rot, quat)
R = rot.reshape(3, 3)

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

jnames = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper"
]

jids = [
    mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_JOINT, n
    )
    for n in jnames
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

assert oj >= 0
assert m.jnt_type[oj] == mujoco.mjtJoint.mjJNT_FREE

oq = int(m.jnt_qposadr[oj])

def gname(g):
    return (
        mujoco.mj_id2name(
            m, mujoco.mjtObj.mjOBJ_GEOM, g
        ) or f"GEOM_{g}"
    )

def bname(g):
    return (
        mujoco.mj_id2name(
            m,
            mujoco.mjtObj.mjOBJ_BODY,
            int(m.geom_bodyid[g])
        ) or ""
    )

def forward(q):
    d.qpos[:] = m.qpos0
    d.qvel[:] = 0

    d.qpos[qids] = np.deg2rad(q)
    d.qpos[oq:oq+3] = xyz
    d.qpos[oq+3:oq+7] = quat

    mujoco.mj_forward(m, d)

def contact_report(q):
    forward(q)

    contacts = []

    for c in d.contact[:d.ncon]:

        a = int(c.geom1)
        b = int(c.geom2)

        if og not in (a, b):
            continue

        g = b if a == og else a

        gn = gname(g)
        bn = bname(g)

        local_pos = R.T @ (
            np.asarray(c.pos) - xyz
        ) * 1000

        item = {
            "geom": gn,
            "body": bn,
            "distance_mm": float(c.dist * 1000),
            "penetration_mm": max(
                0.0, -float(c.dist) * 1000
            ),
            "local_xyz_mm": local_pos.tolist()
        }

        contacts.append(item)

    return sorted(
        contacts,
        key=lambda x: x["penetration_mm"],
        reverse=True
    )

best = p69["best_screening_candidate"]

qbase = np.asarray(
    best["q_open_deg"],
    dtype=float
)

assert len(qbase) == 6

angles = [
    45.0,
    40.0,
    37.0,
    36.0,
    35.5,
    35.25,
    35.0,
    34.0,
    30.0,
    25.0,
    22.0,
    20.0,
    19.0,
    18.0,
    17.0,
    15.0
]

results = []

print("=" * 72)
print("B392.70 COLLISION ROOT CAUSE")
print("=" * 72)

for angle in angles:

    q = qbase.copy()
    q[5] = angle

    contacts = contact_report(q)

    fixed = [
        c for c in contacts
        if c["geom"].startswith("fixed_jaw")
    ]

    moving = [
        c for c in contacts
        if (
            "moving_jaw" in c["geom"]
            or "moving_jaw" in c["body"]
        )
    ]

    other = [
        c for c in contacts
        if c not in fixed and c not in moving
    ]

    max_pen = max(
        [c["penetration_mm"] for c in contacts],
        default=0.0
    )

    worst = contacts[0] if contacts else None

    print(
        f"\nANGLE={angle:.2f}",
        f"FIXED={len(fixed)}",
        f"MOVING={len(moving)}",
        f"OTHER={len(other)}",
        f"MAX_PEN={max_pen:.4f}"
    )

    if worst:
        print(
            "WORST=",
            worst["geom"],
            "XYZ=",
            np.round(
                worst["local_xyz_mm"], 3
            ).tolist(),
            "PEN=",
            round(
                worst["penetration_mm"], 4
            )
        )

    for c in contacts[:5]:
        print(
            " CONTACT",
            c["geom"],
            "XYZ=",
            np.round(
                c["local_xyz_mm"], 3
            ).tolist(),
            "PEN=",
            round(
                c["penetration_mm"], 4
            )
        )

    results.append({
        "angle_deg": angle,
        "fixed_count": len(fixed),
        "moving_count": len(moving),
        "other_count": len(other),
        "max_pen_mm": max_pen,
        "worst": worst,
        "contacts": contacts
    })

output = OUT / "B392_70_RESULTS.json"

output.write_text(
    json.dumps({
        "stage": "B392.70",
        "q_open_deg": qbase.tolist(),
        "results": results,
        "object_related_contacts_only": True,
        "full_scene_collision_verified": False,
        "force_closure_verified": False,
        "dynamic_grasp_verified": False,
        "original_xml_modified": False,
        "active_scale": 0.0,
        "hardware_connected": False,
        "torque_enable": False
    }, indent=2)
)

print("\n========== SUMMARY ==========")

print("ANGLES:", len(results))

print(
    "DUAL_CONTACT_ANGLES:",
    sum(
        r["fixed_count"] > 0
        and r["moving_count"] > 0
        for r in results
    )
)

print(
    "OPEN_PEN_MM:",
    next(
        r["max_pen_mm"]
        for r in results
        if r["angle_deg"] == 45.0
    )
)

print("OBJECT_RELATED_CONTACTS_ONLY: True")
print("FULL_SCENE_COLLISION_VERIFIED: False")
print("FORCE_CLOSURE_VERIFIED: False")
print("DYNAMIC_GRASP_VERIFIED: False")
print("ORIGINAL_XML_MODIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", output)
print("B392.70 COMPLETE")
