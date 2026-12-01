import os
import json
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

OUT = Path("outputs/b392_mujoco/b392_33_contact_identity")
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

P32 = Path(
    "outputs/b392_mujoco/b392_32_translation_ik/"
    "B392_32_RESULTS.json"
)

source = json.loads(SOURCE.read_text())
p32 = json.loads(P32.read_text())

summary = p32["summary"]

assert summary["ik_acceptable"]
assert summary["path_clear"]

q = np.asarray(
    summary["candidate_q_deg"],
    dtype=float
)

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
    m, mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom"
)

assert og >= 0

ob = int(m.geom_bodyid[og])
oj = int(m.body_jntadr[ob])
oq = int(m.jnt_qposadr[oj])

record = source["records"][45]

xyz = np.asarray(record["object_xyz"], float)
quat = np.asarray(
    record["object_quaternion"],
    float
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
        )
        or f"UNNAMED_GEOM_{gid}"
    )

def body_name(bid):
    return (
        mujoco.mj_id2name(
            m, mujoco.mjtObj.mjOBJ_BODY, bid
        )
        or f"UNNAMED_BODY_{bid}"
    )

def classify(gid):
    name = geom_name(gid)
    bid = int(m.geom_bodyid[gid])
    body = body_name(bid)

    text = (name + " " + body).lower()

    if "fixed" in text and "jaw" in text:
        return "FIXED_JAW"

    if "moving" in text and "jaw" in text:
        return "MOVING_JAW"

    if "gripper" in text:
        return "GRIPPER_OTHER"

    return "OTHER"

def forward(angle):
    qnow = q.copy()
    qnow[5] = angle

    d.qpos[:] = m.qpos0
    d.qvel[:] = 0

    d.qpos[qids] = np.deg2rad(qnow)

    d.qpos[oq:oq+3] = xyz
    d.qpos[oq+3:oq+7] = quat

    mujoco.mj_forward(m, d)

def contact_details():
    center = d.geom_xpos[og].copy()
    R = d.geom_xmat[og].reshape(3, 3).copy()

    contacts = []

    for c in d.contact[:d.ncon]:

        a = int(c.geom1)
        b = int(c.geom2)

        if og not in (a, b):
            continue

        other = b if a == og else a

        position_world = np.asarray(
            c.pos, float
        )

        position_local = (
            R.T @ (position_world - center)
        )

        contacts.append({
            "geom_id": other,
            "geom_name": geom_name(other),
            "body_name": body_name(
                int(m.geom_bodyid[other])
            ),
            "category": classify(other),
            "distance_mm": float(
                c.dist * 1000
            ),
            "position_local_mm": (
                position_local * 1000
            ).tolist(),
            "normal_world": np.asarray(
                c.frame[:3], float
            ).tolist(),
            "contype": int(
                m.geom_contype[other]
            ),
            "conaffinity": int(
                m.geom_conaffinity[other]
            )
        })

    return contacts

print("=" * 72)
print("B392.33 FIRST CONTACT IDENTITY")
print("=" * 72)

print("CANDIDATE_Q_DEG:", q.tolist())

print("\n========== GEOM 53 ==========")

gid = 53

assert gid < m.ngeom

print("GEOM_ID:", gid)
print("GEOM_NAME:", geom_name(gid))
print(
    "BODY_NAME:",
    body_name(int(m.geom_bodyid[gid]))
)
print("CATEGORY:", classify(gid))
print("GEOM_TYPE:", int(m.geom_type[gid]))
print("GEOM_SIZE:", m.geom_size[gid].tolist())
print("CONTYPE:", int(m.geom_contype[gid]))
print("CONAFFINITY:", int(m.geom_conaffinity[gid]))

records = []

first_touch = None
first_penetration = None

for angle in np.linspace(45, 40, 51):

    forward(float(angle))

    contacts = contact_details()

    touching = [
        c for c in contacts
        if c["distance_mm"] <= 0.1
    ]

    penetrating = [
        c for c in contacts
        if c["distance_mm"] < -0.05
    ]

    if touching and first_touch is None:
        first_touch = {
            "angle_deg": float(angle),
            "contacts": touching
        }

    if penetrating and first_penetration is None:
        first_penetration = {
            "angle_deg": float(angle),
            "contacts": penetrating
        }

    if touching:
        print(
            f"\nANGLE={angle:.1f}",
            "CONTACT_COUNT=", len(touching)
        )

        for c in touching:
            print(
                "CONTACT:",
                c["category"],
                c["geom_name"],
                f"DIST={c['distance_mm']:.4f}mm",
                "LOCAL_POS=",
                np.round(
                    c["position_local_mm"], 3
                ).tolist()
            )

    records.append({
        "angle_deg": float(angle),
        "contacts": contacts
    })

result = {
    "stage": "B392.33",
    "geom53": {
        "name": geom_name(53),
        "body": body_name(
            int(m.geom_bodyid[53])
        ),
        "category": classify(53)
    },
    "first_touch": first_touch,
    "first_penetration": first_penetration,
    "static_diagnostic_only": True,
    "dynamic_grasp_verified": False,
    "hardware_connected": False,
    "active_scale": 0.0
}

output = OUT / "B392_33_RESULTS.json"

output.write_text(
    json.dumps(
        {
            "summary": result,
            "records": records
        },
        ensure_ascii=False,
        indent=2
    )
)

print("\n========== SUMMARY ==========")

print("GEOM53:", result["geom53"])
print("FIRST_TOUCH:", first_touch)
print("FIRST_PENETRATION:", first_penetration)
print("DYNAMIC_GRASP_VERIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", output)
print("B392.33 COMPLETE")
