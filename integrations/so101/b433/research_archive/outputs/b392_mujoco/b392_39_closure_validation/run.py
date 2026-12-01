import os
import json
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs")
OUT = ROOT / "b392_mujoco/b392_39_closure_validation"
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

P32 = ROOT / (
    "b392_mujoco/b392_32_translation_ik/"
    "B392_32_RESULTS.json"
)

P38 = ROOT / (
    "b392_mujoco/b392_38_wrist_alignment/"
    "B392_38_RESULTS.json"
)

source = json.loads(SOURCE.read_text())
p32 = json.loads(P32.read_text())
p38 = json.loads(P38.read_text())

q = np.asarray(
    p32["summary"]["candidate_q_deg"],
    dtype=float
)

candidates = p38["clear_candidates"]
assert candidates, "NO_CLEAR_WRIST_CANDIDATE"

best = candidates[0]

q[4] = float(best["wrist_roll_deg"])
q[5] = 45.0

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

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
        m, mujoco.mjtObj.mjOBJ_JOINT, name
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

assert og >= 0

ob = int(m.geom_bodyid[og])
oq = int(
    m.jnt_qposadr[
        int(m.body_jntadr[ob])
    ]
)

record = source["records"][45]

xyz = np.asarray(
    record["object_xyz"], dtype=float
)

quat = np.asarray(
    record["object_quaternion"], dtype=float
)
quat /= np.linalg.norm(quat)

for name in ("moving_jaw_box2", "moving_jaw_box3"):
    gid = mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_GEOM, name
    )
    assert gid >= 0
    m.geom_contype[gid] = 1
    m.geom_conaffinity[gid] = 1

def geom_name(gid):
    return (
        mujoco.mj_id2name(
            m, mujoco.mjtObj.mjOBJ_GEOM, gid
        ) or f"GEOM_{gid}"
    )

def body_name(gid):
    bid = int(m.geom_bodyid[gid])
    return (
        mujoco.mj_id2name(
            m, mujoco.mjtObj.mjOBJ_BODY, bid
        ) or f"BODY_{bid}"
    )

def forward(angle):
    qq = q.copy()
    qq[5] = float(angle)

    d.qpos[:] = m.qpos0
    d.qvel[:] = 0

    d.qpos[qids] = np.deg2rad(qq)
    d.qpos[oq:oq+3] = xyz
    d.qpos[oq+3:oq+7] = quat

    mujoco.mj_forward(m, d)

def classify(gid):
    text = (
        geom_name(gid) + " " + body_name(gid)
    ).lower()

    if "fixed" in text and "jaw" in text:
        return "FIXED"

    if "moving" in text and "jaw" in text:
        return "MOVING"

    return "OTHER"

def robot_contacts():
    contacts = []

    for c in d.contact[:d.ncon]:
        a, b = int(c.geom1), int(c.geom2)

        if og not in (a, b):
            continue

        other = b if a == og else a

        if int(m.geom_bodyid[other]) == 0:
            continue

        contacts.append({
            "geom_id": other,
            "geom_name": geom_name(other),
            "body_name": body_name(other),
            "category": classify(other),
            "distance_mm": float(c.dist * 1000)
        })

    return contacts

print("=" * 72)
print("B392.39 WRIST CANDIDATE CLOSURE")
print("=" * 72)

print("WRIST_ROLL_DEG:", q[4])
print("ALIGNMENT_ERROR_DEG:", best["alignment_error_deg"])

records = []

first_fixed = None
first_moving = None
first_both = None
first_blocker = None

for angle in np.arange(45, -0.001, -0.5):

    forward(angle)

    contacts = robot_contacts()

    fixed = [
        c for c in contacts
        if c["category"] == "FIXED"
    ]

    moving = [
        c for c in contacts
        if c["category"] == "MOVING"
    ]

    other = [
        c for c in contacts
        if c["category"] == "OTHER"
    ]

    max_pen = max(
        [0.0] + [
            max(0.0, -c["distance_mm"])
            for c in contacts
        ]
    )

    if fixed and first_fixed is None:
        first_fixed = float(angle)

    if moving and first_moving is None:
        first_moving = float(angle)

    if (
        fixed
        and moving
        and first_both is None
    ):
        first_both = float(angle)

    if (
        max_pen > 0.5
        and first_blocker is None
    ):
        first_blocker = {
            "angle_deg": float(angle),
            "max_penetration_mm": max_pen,
            "contacts": [
                c for c in contacts
                if c["distance_mm"] < -0.5
            ]
        }

    records.append({
        "angle_deg": float(angle),
        "fixed_count": len(fixed),
        "moving_count": len(moving),
        "other_count": len(other),
        "max_penetration_mm": max_pen,
        "contacts": contacts
    })

    if (
        fixed
        or moving
        or other
        or angle in (45, 40, 35, 30, 25, 20, 15, 10, 5, 0)
    ):
        print(
            f"ANGLE={angle:4.1f}",
            f"FIXED={len(fixed)}",
            f"MOVING={len(moving)}",
            f"OTHER={len(other)}",
            f"MAX_PEN={max_pen:.3f}mm"
        )

output = OUT / "B392_39_RESULTS.json"

output.write_text(
    json.dumps(
        {
            "stage": "B392.39",
            "candidate_q_deg": q.tolist(),
            "alignment_error_deg":
                best["alignment_error_deg"],
            "records": records,
            "first_fixed_angle_deg": first_fixed,
            "first_moving_angle_deg": first_moving,
            "first_both_angle_deg": first_both,
            "first_blocker": first_blocker,
            "static_scan_only": True,
            "ik_retarget_verified": False,
            "dynamic_grasp_verified": False,
            "hardware_connected": False,
            "active_scale": 0.0
        },
        indent=2,
        ensure_ascii=False
    )
)

print("\n========== SUMMARY ==========")
print("WRIST_ROLL_DEG:", q[4])
print("FIRST_FIXED_CONTACT:", first_fixed)
print("FIRST_MOVING_CONTACT:", first_moving)
print("FIRST_BOTH_CONTACT:", first_both)
print("FIRST_BLOCKER:", first_blocker)
print("STATIC_SCAN_ONLY: True")
print("IK_RETARGET_VERIFIED: False")
print("DYNAMIC_GRASP_VERIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", output)
print("B392.39 COMPLETE")
