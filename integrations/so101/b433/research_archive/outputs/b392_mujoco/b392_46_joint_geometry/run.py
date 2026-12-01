import os
import json
import itertools
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs")
OUT = ROOT / "b392_mujoco/b392_46_joint_geometry"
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

qids = [
    int(m.jnt_qposadr[j])
    for j in jids
]

base_q = np.asarray(
    p39["candidate_q_deg"],
    dtype=float
)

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
    record["object_xyz"],
    dtype=float
)

quat = np.asarray(
    record["object_quaternion"],
    dtype=float
)

quat /= np.linalg.norm(quat)

R = np.zeros(9)
mujoco.mju_quat2Mat(R, quat)
R = R.reshape(3, 3)

for name in (
    "moving_jaw_box2",
    "moving_jaw_box3"
):
    gid = mujoco.mj_name2id(
        m,
        mujoco.mjtObj.mjOBJ_GEOM,
        name
    )

    assert gid >= 0

    m.geom_contype[gid] = 1
    m.geom_conaffinity[gid] = 1

def geom_name(gid):
    return (
        mujoco.mj_id2name(
            m,
            mujoco.mjtObj.mjOBJ_GEOM,
            gid
        )
        or f"GEOM_{gid}"
    )

def body_name(gid):
    return (
        mujoco.mj_id2name(
            m,
            mujoco.mjtObj.mjOBJ_BODY,
            int(m.geom_bodyid[gid])
        )
        or ""
    )

def classify(gid):
    gn = geom_name(gid).lower()
    bn = body_name(gid).lower()

    if (
        "moving_jaw" in gn
        or "moving_jaw" in bn
    ):
        return "MOVING"

    if gn.startswith("fixed_jaw"):
        return "FIXED"

    return "OTHER"

def forward(q, shift):
    d.qpos[:] = m.qpos0
    d.qvel[:] = 0

    d.qpos[qids] = np.deg2rad(q)

    shift_world = (
        R @ np.asarray(shift, dtype=float)
    ) / 1000.0

    d.qpos[oq:oq+3] = xyz + shift_world
    d.qpos[oq+3:oq+7] = quat

    mujoco.mj_forward(m, d)

def contacts():
    rows = []

    center = d.geom_xpos[og].copy()
    obj_R = d.geom_xmat[og].reshape(3, 3).copy()

    for c in d.contact[:d.ncon]:
        a = int(c.geom1)
        b = int(c.geom2)

        if og not in (a, b):
            continue

        other = b if a == og else a

        category = classify(other)

        if category == "OTHER":
            continue

        pos = (
            obj_R.T
            @ (np.asarray(c.pos) - center)
        ) * 1000

        normal = np.asarray(
            c.frame
        ).reshape(3, 3)[0].copy()

        if a == og:
            normal = -normal

        normal = obj_R.T @ normal

        rows.append({
            "category": category,
            "geom": geom_name(other),
            "distance_mm": float(
                c.dist * 1000
            ),
            "position_local_mm": pos.tolist(),
            "normal_local": normal.tolist()
        })

    return rows

def penetration(cs):
    return max(
        [0.0] + [
            max(0.0, -c["distance_mm"])
            for c in cs
        ]
    )

def evaluate(shift, wrist_offset):
    q = base_q.copy()
    q[4] += wrist_offset
    q[5] = 45.0

    wrist_jid = jids[4]

    if m.jnt_limited[wrist_jid]:
        lo, hi = np.rad2deg(
            m.jnt_range[wrist_jid]
        )

        if not lo <= q[4] <= hi:
            return None

    forward(q, shift)

    open_cs = contacts()
    open_pen = penetration(open_cs)

    if open_pen > 0.05:
        return None

    first_both = None
    normal_dot = None
    max_pen = open_pen
    pair = None

    for angle in np.arange(
        45.0, -0.001, -0.25
    ):
        q[5] = float(angle)

        forward(q, shift)

        cs = contacts()

        pen = penetration(cs)
        max_pen = max(max_pen, pen)

        if pen > 0.5:
            break

        fixed = [
            c for c in cs
            if c["category"] == "FIXED"
        ]

        moving = [
            c for c in cs
            if c["category"] == "MOVING"
        ]

        for f, v in itertools.product(
            fixed, moving
        ):
            fn = np.asarray(
                f["normal_local"]
            )
            vn = np.asarray(
                v["normal_local"]
            )

            dot = float(np.dot(fn, vn))

            fp = np.asarray(
                f["position_local_mm"]
            )
            vp = np.asarray(
                v["position_local_mm"]
            )

            # Require contacts on opposite
            # Y faces, not an X-edge pair.
            face_ok = (
                abs(fp[1] + 17.5) <= 1.0
                and abs(vp[1] - 17.5) <= 1.0
                and fp[0] < 29.5
                and vp[0] < 29.5
                and fp[0] > -29.5
                and vp[0] > -29.5
            )

            if dot <= -0.8 and face_ok:
                first_both = float(angle)
                normal_dot = dot
                pair = {
                    "fixed": f,
                    "moving": v
                }
                break

        if first_both is not None:
            break

    if first_both is None:
        return None

    fp = np.asarray(
        pair["fixed"]["position_local_mm"]
    )
    vp = np.asarray(
        pair["moving"]["position_local_mm"]
    )

    return {
        "shift_local_mm": list(shift),
        "wrist_offset_deg": float(wrist_offset),
        "wrist_roll_deg": float(q[4]),
        "first_both_deg": first_both,
        "open_penetration_mm": open_pen,
        "max_penetration_mm": max_pen,
        "normal_dot": normal_dot,
        "contact_height_difference_mm":
            float(abs(fp[2] - vp[2])),
        "contact_x_difference_mm":
            float(abs(fp[0] - vp[0])),
        "contact_pair": pair
    }

xs = [-4, -2, 0, 2, 4]
ys = [-5, -4.5, -4, -3.5, -3]
zs = [-6, -3, 0, 3, 6]
ws = [-4, -2, 0, 2, 4]

valid = []
checked = 0

print("=" * 72)
print("B392.46 JOINT GEOMETRY SEARCH")
print("=" * 72)

for x, y, z, w in itertools.product(
    xs, ys, zs, ws
):
    checked += 1

    result = evaluate(
        [x, y, z],
        w
    )

    if result is not None:
        valid.append(result)

valid.sort(
    key=lambda r: (
        r["contact_height_difference_mm"],
        r["max_penetration_mm"],
        np.linalg.norm(
            r["shift_local_mm"]
        ),
        abs(r["wrist_offset_deg"])
    )
)

print("\n========== TOP CANDIDATES ==========")

for i, r in enumerate(valid[:10], 1):
    print(
        f"CANDIDATE_{i}",
        "SHIFT=", r["shift_local_mm"],
        "WRIST=", round(
            r["wrist_roll_deg"], 4
        ),
        "BOTH=", r["first_both_deg"],
        "OPEN_PEN=", round(
            r["open_penetration_mm"], 4
        ),
        "MAX_PEN=", round(
            r["max_penetration_mm"], 4
        ),
        "Z_DIFF=", round(
            r["contact_height_difference_mm"], 4
        ),
        "NORMAL_DOT=", round(
            r["normal_dot"], 4
        )
    )

output = OUT / "B392_46_RESULTS.json"

output.write_text(
    json.dumps(
        {
            "stage": "B392.46",
            "checked": checked,
            "valid_candidates": valid,
            "static_geometry_only": True,
            "ik_verified": False,
            "full_path_verified": False,
            "dynamic_grasp_verified": False,
            "active_scale": 0.0,
            "hardware_connected": False,
            "torque_enable": False
        },
        indent=2,
        ensure_ascii=False
    )
)

print("\n========== SUMMARY ==========")
print("CANDIDATES_CHECKED:", checked)
print("VALID_COUNT:", len(valid))
print(
    "BEST_CANDIDATE:",
    valid[0] if valid else None
)
print("STATIC_GEOMETRY_ONLY: True")
print("IK_VERIFIED: False")
print("FULL_PATH_VERIFIED: False")
print("DYNAMIC_GRASP_VERIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", output)
print("B392.46 COMPLETE")
