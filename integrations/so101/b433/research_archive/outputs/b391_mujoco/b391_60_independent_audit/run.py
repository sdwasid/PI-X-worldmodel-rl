import os
import json
import hashlib
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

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

RESULTS = Path(
    "outputs/b391_mujoco/"
    "b391_59_multi_contact/"
    "B391_59_RESULTS.json"
)

OUT = Path(
    "outputs/b391_mujoco/"
    "b391_60_independent_audit/"
    "B391_60_RESULTS.json"
)

source = json.loads(SOURCE.read_text())
previous = json.loads(RESULTS.read_text())["results"]

assert hashlib.sha256(
    SCENE.read_bytes()
).hexdigest() == source["scene_hash"]

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

def getid(kind, name):
    idx = mujoco.mj_name2id(m, kind, name)
    assert idx >= 0, name
    return int(idx)

def geom_name(idx):
    return (
        mujoco.mj_id2name(
            m,
            mujoco.mjtObj.mjOBJ_GEOM,
            idx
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
    getid(mujoco.mjtObj.mjOBJ_JOINT, n)
    for n in joint_names
]

qids = [
    int(m.jnt_qposadr[j])
    for j in jids
]

og = getid(
    mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom"
)

body = int(m.geom_bodyid[og])
oj = int(m.body_jntadr[body])
oq = int(m.jnt_qposadr[oj])

tip_ids = {}

for side in ("fixed", "moving"):
    for i in (1, 2, 3):
        name = f"{side}_jaw_sph_tip{i}"
        tip_ids[getid(
            mujoco.mjtObj.mjOBJ_GEOM,
            name
        )] = side

half = np.asarray(m.geom_size[og][:3]) * 1000

original_contype = m.geom_contype.copy()
original_affinity = m.geom_conaffinity.copy()

output = []

print("=" * 78)
print("B391.60 INDEPENDENT STATIC CONTACT AUDIT")
print("=" * 78)

for row in previous:

    frame = int(row["frame"])
    height = int(row["seed_height_mm"])

    record = source["records"][frame - 1]

    q = np.deg2rad(
        np.asarray(row["after"]["q_deg"], dtype=float)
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

    assert np.array_equal(
        m.geom_contype,
        original_contype
    )

    assert np.array_equal(
        m.geom_conaffinity,
        original_affinity
    )

    R = d.geom_xmat[og].reshape(3, 3)
    center = d.geom_xpos[og]

    tip_gaps = {
        "fixed": [],
        "moving": []
    }

    for idx, side in tip_ids.items():

        p = (
            R.T @ (d.geom_xpos[idx] - center)
        ) * 1000

        radius = m.geom_size[idx, 0] * 1000

        if side == "fixed":
            gap = -half[1] - p[1] - radius
        else:
            gap = p[1] - half[1] - radius

        tip_gaps[side].append(float(gap))

    object_contacts = []
    other_contacts = []

    for k in range(d.ncon):

        c = d.contact[k]

        a = int(c.geom1)
        b = int(c.geom2)

        entry = {
            "geom1": geom_name(a),
            "geom2": geom_name(b),
            "distance_mm": float(c.dist) * 1000
        }

        if a == og or b == og:
            other = b if a == og else a

            entry["other_geom"] = geom_name(other)
            entry["is_tip"] = other in tip_ids
            entry["is_table"] = (
                geom_name(other) == "b386_table"
            )

            object_contacts.append(entry)
        else:
            other_contacts.append(entry)

    object_contacts.sort(
        key=lambda x: x["distance_mm"]
    )

    other_contacts.sort(
        key=lambda x: x["distance_mm"]
    )

    tip_contacts = [
        c for c in object_contacts
        if c["is_tip"]
    ]

    nonpad = [
        c for c in object_contacts
        if not c["is_tip"]
        and not c["is_table"]
    ]

    table_contacts = [
        c for c in object_contacts
        if c["is_table"]
    ]

    worst_tip = min(
        [c["distance_mm"] for c in tip_contacts],
        default=0.0
    )

    worst_nonpad = min(
        [c["distance_mm"] for c in nonpad],
        default=0.0
    )

    worst_table = min(
        [c["distance_mm"] for c in table_contacts],
        default=0.0
    )

    worst_other = min(
        [c["distance_mm"] for c in other_contacts],
        default=0.0
    )

    contact_sides = set()

    for c in tip_contacts:
        idx = getid(
            mujoco.mjtObj.mjOBJ_GEOM,
            c["other_geom"]
        )
        contact_sides.add(tip_ids[idx])

    bilateral_actual = (
        "fixed" in contact_sides
        and "moving" in contact_sides
    )

    local_pass = (
        worst_nonpad >= -0.25
        and min(tip_gaps["fixed"]) >= -0.25
        and min(tip_gaps["moving"]) >= -0.25
        and min(abs(x) for x in tip_gaps["fixed"]) <= 0.75
        and min(abs(x) for x in tip_gaps["moving"]) <= 0.75
    )

    entry = {
        "frame": frame,
        "seed_height_mm": height,
        "q_deg": row["after"]["q_deg"],
        "fixed_gaps_mm": tip_gaps["fixed"],
        "moving_gaps_mm": tip_gaps["moving"],
        "actual_bilateral_tip_contact": bilateral_actual,
        "worst_tip_contact_mm": worst_tip,
        "worst_nonpad_mm": worst_nonpad,
        "worst_table_mm": worst_table,
        "worst_other_contact_mm": worst_other,
        "local_static_pass": bool(local_pass),
        "object_contacts": object_contacts,
        "other_contacts": other_contacts,
    }

    output.append(entry)

    print(
        f"FRAME={frame} "
        f"HEIGHT={height:3d} "
        f"LOCAL_PASS={local_pass} "
        f"BILATERAL_ACTUAL={bilateral_actual} "
        f"TIP={worst_tip:.4f}mm "
        f"NONPAD={worst_nonpad:.4f}mm "
        f"TABLE={worst_table:.4f}mm "
        f"OTHER={worst_other:.4f}mm"
    )

    print(
        "  FIXED_GAPS:",
        np.round(tip_gaps["fixed"], 4).tolist()
    )

    print(
        "  MOVING_GAPS:",
        np.round(tip_gaps["moving"], 4).tolist()
    )

    print(
        "  WORST_OBJECT_CONTACTS:",
        [
            (c["other_geom"], round(c["distance_mm"], 4))
            for c in object_contacts[:5]
        ]
    )

    print(
        "  WORST_OTHER_CONTACTS:",
        [
            (
                c["geom1"],
                c["geom2"],
                round(c["distance_mm"], 4)
            )
            for c in other_contacts[:5]
        ]
    )

OUT.write_text(
    json.dumps({
        "stage": "B391.60",
        "results": output,
        "static_only": True,
        "path_verified": False,
        "grasp_dynamics_verified": False,
        "note": (
            "OTHER contacts include all non-object contacts; "
            "some may be expected support or robot self-contacts. "
            "No global collision pass is inferred."
        ),
        "hardware_connected": False,
        "torque_enabled": False,
        "active_scale": 0.0
    }, indent=2, ensure_ascii=False)
)

print("\n========== SUMMARY ==========")

print(
    "LOCAL_STATIC_PASS:",
    sum(r["local_static_pass"] for r in output),
    "/",
    len(output)
)

print(
    "ACTUAL_BILATERAL_CONTACT:",
    sum(
        r["actual_bilateral_tip_contact"]
        for r in output
    ),
    "/",
    len(output)
)

print("RESULT_FILE:", OUT)

print("\n========== SAFETY ==========")
print("SOURCE_XML_MODIFIED=NO")
print("HARDWARE_CONNECTED=NO")
print("TORQUE_ENABLE=NO")
print("ACTIVE_SCALE=0.0")

print("\nB391.60 COMPLETE")
