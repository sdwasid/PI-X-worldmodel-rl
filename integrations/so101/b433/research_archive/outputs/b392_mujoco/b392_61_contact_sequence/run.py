import os
import json
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs")
OUT = ROOT / "b392_mujoco/b392_61_contact_sequence"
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

P60 = ROOT / (
    "b392_mujoco/"
    "b392_60_wrist_diagnostic/"
    "B392_60_RESULTS.json"
)

source = json.loads(SOURCE.read_text())
p60 = json.loads(P60.read_text())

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
            m,
            mujoco.mjtObj.mjOBJ_GEOM,
            g
        ) or f"GEOM_{g}"
    )

def bname(g):
    bid = int(m.geom_bodyid[g])
    return (
        mujoco.mj_id2name(
            m,
            mujoco.mjtObj.mjOBJ_BODY,
            bid
        ) or ""
    )

def forward(q):
    d.qpos[:] = m.qpos0
    d.qvel[:] = 0

    d.qpos[qids] = np.deg2rad(q)

    d.qpos[oq:oq+3] = xyz
    d.qpos[oq+3:oq+7] = quat

    mujoco.mj_forward(m, d)

def contacts(q):
    forward(q)

    rows = []

    for c in d.contact[:d.ncon]:
        a = int(c.geom1)
        b = int(c.geom2)

        if og not in (a, b):
            continue

        g = b if a == og else a

        gn = gname(g)
        bn = bname(g)

        if gn.startswith("fixed_jaw"):
            side = "FIXED"
        elif "moving_jaw" in gn or "moving_jaw" in bn:
            side = "MOVING"
        else:
            continue

        world = np.asarray(c.pos).copy()
        local = R.T @ (world - xyz) * 1000

        # MuJoCo contact normal is oriented from geom1
        # toward geom2. Reorient it from object toward jaw.
        normal = np.asarray(c.frame[:3]).copy()

        if a == og:
            object_to_jaw = normal
        else:
            object_to_jaw = -normal

        local_normal = R.T @ object_to_jaw

        rows.append({
            "side": side,
            "geom": gn,
            "distance_mm": float(c.dist * 1000),
            "local_position_mm": local.tolist(),
            "local_normal": local_normal.tolist()
        })

    return rows

selected = [
    (10, 10),
    (10, -10)
]

results = []

print("=" * 72)
print("B392.61 CONTACT SEQUENCE")
print("=" * 72)

for dp, dr in selected:

    matches = [
        x for x in p60["results"]
        if x["dp"] == dp and x["dr"] == dr
    ]

    assert len(matches) == 1

    q = np.asarray(
        matches[0]["q_open_deg"],
        dtype=float
    )

    print(
        f"\n========== DP={dp:+} DR={dr:+} =========="
    )

    previous_signature = None
    first_fixed = None
    first_moving = None
    first_dual = None
    first_blocker = None

    events = []

    for angle in np.arange(45, -0.001, -0.25):

        qc = q.copy()
        qc[5] = float(angle)

        rows = contacts(qc)

        fixed = [
            r for r in rows
            if r["side"] == "FIXED"
        ]

        moving = [
            r for r in rows
            if r["side"] == "MOVING"
        ]

        max_pen = max(
            [0.0] + [
                max(0.0, -r["distance_mm"])
                for r in rows
            ]
        )

        if fixed and first_fixed is None:
            first_fixed = float(angle)

        if moving and first_moving is None:
            first_moving = float(angle)

        if fixed and moving and first_dual is None:
            first_dual = float(angle)

        if max_pen > 0.5 and first_blocker is None:
            first_blocker = float(angle)

        signature = (
            bool(fixed),
            bool(moving),
            max_pen > 0.5
        )

        if signature != previous_signature:

            worst = min(
                rows,
                key=lambda r: r["distance_mm"],
                default=None
            )

            event = {
                "angle_deg": float(angle),
                "fixed_count": len(fixed),
                "moving_count": len(moving),
                "max_pen_mm": max_pen,
                "worst_contact": worst,
                "fixed_contacts": fixed,
                "moving_contacts": moving
            }

            events.append(event)

            print(
                "ANGLE=", angle,
                "FIXED=", len(fixed),
                "MOVING=", len(moving),
                "PEN=", round(max_pen, 4),
                "WORST=",
                worst["geom"] if worst else None
            )

            if worst:
                print(
                    "  LOCAL_POS=",
                    np.round(
                        worst["local_position_mm"], 3
                    ).tolist()
                )
                print(
                    "  LOCAL_NORMAL=",
                    np.round(
                        worst["local_normal"], 4
                    ).tolist()
                )

            previous_signature = signature

    print("FIRST_FIXED:", first_fixed)
    print("FIRST_MOVING:", first_moving)
    print("FIRST_DUAL:", first_dual)
    print("FIRST_BLOCKER:", first_blocker)

    results.append({
        "dp": dp,
        "dr": dr,
        "first_fixed": first_fixed,
        "first_moving": first_moving,
        "first_dual": first_dual,
        "first_blocker": first_blocker,
        "events": events
    })

output = OUT / "B392_61_RESULTS.json"

output.write_text(
    json.dumps({
        "stage": "B392.61",
        "results": results,
        "static_only": True,
        "contact_normals_diagnostic_only": True,
        "full_path_verified": False,
        "dynamic_grasp_verified": False,
        "original_xml_modified": False,
        "active_scale": 0.0,
        "hardware_connected": False,
        "torque_enable": False
    }, indent=2)
)

print("\n========== SUMMARY ==========")

for r in results:
    print(
        "DP=", r["dp"],
        "DR=", r["dr"],
        "FIRST_FIXED=", r["first_fixed"],
        "FIRST_MOVING=", r["first_moving"],
        "FIRST_DUAL=", r["first_dual"],
        "FIRST_BLOCKER=", r["first_blocker"]
    )

print("STATIC_ONLY: True")
print("ORIGINAL_XML_MODIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", output)
print("B392.61 COMPLETE")
