import os
import json
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs")
OUT = ROOT / "b392_mujoco/b392_42_contact_audit"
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

P39 = ROOT / (
    "b392_mujoco/b392_39_closure_validation/"
    "B392_39_RESULTS.json"
)

source = json.loads(SOURCE.read_text())
p39 = json.loads(P39.read_text())

q = np.asarray(
    p39["candidate_q_deg"], dtype=float
)

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

names = [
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
    for n in names
]

assert all(j >= 0 for j in jids)

qids = [int(m.jnt_qposadr[j]) for j in jids]

og = mujoco.mj_name2id(
    m, mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom"
)

assert og >= 0

ob = int(m.geom_bodyid[og])
oq = int(
    m.jnt_qposadr[int(m.body_jntadr[ob])]
)

record = source["records"][45]

xyz = np.asarray(record["object_xyz"], dtype=float)
quat = np.asarray(
    record["object_quaternion"], dtype=float
)
quat /= np.linalg.norm(quat)

R = np.zeros(9)
mujoco.mju_quat2Mat(R, quat)
R = R.reshape(3, 3)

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
        or f"GEOM_{gid}"
    )

def body_name(gid):
    bid = int(m.geom_bodyid[gid])
    return (
        mujoco.mj_id2name(
            m, mujoco.mjtObj.mjOBJ_BODY, bid
        )
        or f"BODY_{bid}"
    )

def classify(gid):
    gn = geom_name(gid).lower()
    bn = body_name(gid).lower()

    if "moving_jaw" in gn or "moving_jaw" in bn:
        return "MOVING"

    if gn.startswith("fixed_jaw"):
        return "FIXED"

    return "OTHER"

def forward(angle, shift):
    qq = q.copy()
    qq[5] = float(angle)

    shift_world = R @ (
        np.asarray(shift, dtype=float) / 1000
    )

    d.qpos[:] = m.qpos0
    d.qvel[:] = 0

    d.qpos[qids] = np.deg2rad(qq)
    d.qpos[oq:oq+3] = xyz + shift_world
    d.qpos[oq+3:oq+7] = quat

    mujoco.mj_forward(m, d)

def get_contacts():
    rows = []

    center = d.geom_xpos[og].copy()
    obj_R = d.geom_xmat[og].reshape(3, 3).copy()

    for c in d.contact[:d.ncon]:
        a, b = int(c.geom1), int(c.geom2)

        if og not in (a, b):
            continue

        other = b if a == og else a

        pos_world = np.asarray(c.pos).copy()
        pos_local = (
            obj_R.T @ (pos_world - center)
        ) * 1000

        # MuJoCo contact-frame normal; orient
        # consistently from object toward other geom.
        normal = np.asarray(
            c.frame
        ).reshape(3, 3)[0].copy()

        if a == og:
            normal = -normal

        normal_local = obj_R.T @ normal

        rows.append({
            "category": classify(other),
            "geom_id": other,
            "geom_name": geom_name(other),
            "body_name": body_name(other),
            "distance_mm": float(c.dist * 1000),
            "position_local_mm":
                pos_local.tolist(),
            "normal_local":
                normal_local.tolist(),
        })

    return rows

candidates = {
    "A_SMALL_SHIFT": [0, -4, 0],
    "B_B39241_BEST": [-10, -4, -2],
}

angles = [
    45, 30, 25, 22, 20,
    19.5, 19, 18, 17.5, 17,
    16.5, 16, 15.5, 15, 14
]

all_results = {}

print("=" * 72)
print("B392.42 CONTACT VALIDITY AUDIT")
print("=" * 72)

for label, shift in candidates.items():

    print("\n" + "=" * 72)
    print("CANDIDATE:", label)
    print("SHIFT_LOCAL_MM:", shift)

    candidate_rows = []

    for angle in angles:

        forward(angle, shift)
        cs = get_contacts()

        fixed = [
            c for c in cs
            if c["category"] == "FIXED"
        ]
        moving = [
            c for c in cs
            if c["category"] == "MOVING"
        ]
        other = [
            c for c in cs
            if c["category"] == "OTHER"
        ]

        robot_cs = fixed + moving + [
            c for c in other
            if c["body_name"].lower()
            not in ("world",)
        ]

        max_pen = max(
            [0.0] + [
                max(0, -c["distance_mm"])
                for c in robot_cs
            ]
        )

        # Compare contact normals only if
        # both jaw sides are in contact.
        normal_dot = None

        if fixed and moving:
            f = np.asarray(
                fixed[0]["normal_local"]
            )
            v = np.asarray(
                moving[0]["normal_local"]
            )

            normal_dot = float(np.dot(f, v))

        row = {
            "angle_deg": angle,
            "fixed": fixed,
            "moving": moving,
            "other": other,
            "max_robot_penetration_mm": max_pen,
            "first_pair_normal_dot": normal_dot,
        }

        candidate_rows.append(row)

        print(
            f"ANGLE={angle:4.1f}",
            f"FIXED={len(fixed)}",
            f"MOVING={len(moving)}",
            f"OTHER={len(other)}",
            f"MAX_PEN={max_pen:.3f}mm",
            f"NORMAL_DOT={normal_dot}"
        )

        if angle in (45, 20, 17, 15):
            for c in fixed + moving:
                print(
                    " CONTACT",
                    c["category"],
                    c["geom_name"],
                    f"DIST={c['distance_mm']:.3f}mm",
                    "POS=",
                    np.round(
                        c["position_local_mm"], 2
                    ).tolist(),
                    "NORMAL=",
                    np.round(
                        c["normal_local"], 3
                    ).tolist()
                )

    all_results[label] = {
        "shift_local_mm": shift,
        "records": candidate_rows,
    }

    dual = [
        r for r in candidate_rows
        if r["fixed"] and r["moving"]
    ]

    print("DUAL_CONTACT_ANGLES:", [
        r["angle_deg"] for r in dual
    ])

    print(
        "DUAL_CONTACT_WITH_PEN_LE_0_5:",
        [
            r["angle_deg"]
            for r in dual
            if r["max_robot_penetration_mm"] <= 0.5
        ]
    )

output = OUT / "B392_42_RESULTS.json"

output.write_text(
    json.dumps(
        {
            "stage": "B392.42",
            "candidates": all_results,
            "static_contact_audit_only": True,
            "ik_verified": False,
            "dynamic_grasp_verified": False,
            "hardware_connected": False,
            "active_scale": 0.0
        },
        indent=2,
        ensure_ascii=False
    )
)

print("\n========== SUMMARY ==========")
print("CANDIDATES_AUDITED:", len(candidates))
print("CONTACT_NORMALS_RECORDED: True")
print("CONTACT_POSITIONS_RECORDED: True")
print("STATIC_CONTACT_AUDIT_ONLY: True")
print("IK_VERIFIED: False")
print("DYNAMIC_GRASP_VERIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", output)
print("B392.42 COMPLETE")
