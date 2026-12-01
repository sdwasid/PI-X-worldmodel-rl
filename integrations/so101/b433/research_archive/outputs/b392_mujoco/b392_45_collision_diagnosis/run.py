import os
import json
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs")
OUT = ROOT / "b392_mujoco/b392_45_collision_diagnosis"
OUT.mkdir(parents=True, exist_ok=True)

scene = ROOT / (
    "b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/"
    "scene_b388_1_gap50.xml"
)

source_path = ROOT / (
    "b391_mujoco/"
    "b391_21_3_camera_collision_ablation/"
    "EP56_CONTACT_EXCLUDED/"
    "B391_21_3_EP56_CONTACT_EXCLUDED.json"
)

p44_path = ROOT / (
    "b392_mujoco/b392_44_clearance_search/"
    "B392_44_RESULTS.json"
)

source = json.loads(source_path.read_text())
p44 = json.loads(p44_path.read_text())

m = mujoco.MjModel.from_xml_path(str(scene))
d = mujoco.MjData(m)

joint_names = [
    "shoulder_pan", "shoulder_lift",
    "elbow_flex", "wrist_flex",
    "wrist_roll", "gripper"
]

jids = [
    mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_JOINT, name
    )
    for name in joint_names
]

assert all(j >= 0 for j in jids)

qids = [int(m.jnt_qposadr[j]) for j in jids]

og = mujoco.mj_name2id(
    m, mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom"
)
assert og >= 0

ob = int(m.geom_bodyid[og])
oq = int(m.jnt_qposadr[int(m.body_jntadr[ob])])

record = source["records"][45]
xyz = np.asarray(record["object_xyz"], dtype=float)
quat = np.asarray(record["object_quaternion"], dtype=float)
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

def is_robot_geom(gid):
    bid = int(m.geom_bodyid[gid])

    while bid > 0:
        name = (
            mujoco.mj_id2name(
                m, mujoco.mjtObj.mjOBJ_BODY, bid
            ) or ""
        ).lower()

        if (
            "gripper" in name
            or "jaw" in name
            or "wrist" in name
            or "shoulder" in name
            or "elbow" in name
        ):
            return True

        bid = int(m.body_parentid[bid])

    return False

def category(gid):
    name = geom_name(gid).lower()
    body = body_name(gid).lower()

    if "moving_jaw" in name or "moving_jaw" in body:
        return "MOVING"

    if name.startswith("fixed_jaw"):
        return "FIXED"

    return "OTHER_ROBOT"

def forward(q):
    d.qpos[:] = m.qpos0
    d.qvel[:] = 0
    d.qpos[qids] = np.deg2rad(q)
    d.qpos[oq:oq+3] = xyz
    d.qpos[oq+3:oq+7] = quat
    mujoco.mj_forward(m, d)

def get_contacts():
    rows = []
    center = d.geom_xpos[og].copy()
    R = d.geom_xmat[og].reshape(3, 3).copy()

    for c in d.contact[:d.ncon]:
        a = int(c.geom1)
        b = int(c.geom2)

        if og not in (a, b):
            continue

        other = b if a == og else a

        if not is_robot_geom(other):
            continue

        pos = (
            R.T @ (np.asarray(c.pos) - center)
        ) * 1000

        normal = np.asarray(c.frame).reshape(3, 3)[0].copy()
        if a == og:
            normal = -normal

        normal = R.T @ normal

        rows.append({
            "category": category(other),
            "geom": geom_name(other),
            "body": body_name(other),
            "distance_mm": round(float(c.dist * 1000), 4),
            "position_local_mm": np.round(pos, 3).tolist(),
            "normal_local": np.round(normal, 4).tolist()
        })

    return rows

offsets = [-0.50, -0.25, 0.00]
angles = [45.0, 20.0, 18.0, 17.5, 17.0, 16.75, 16.5, 16.0]

results = []

print("=" * 72)
print("B392.45 COLLISION GEOMETRY DIAGNOSIS")
print("=" * 72)

for offset in offsets:
    matching = [
        r for r in p44["results"]
        if abs(r["offset_local_y_mm"] - offset) < 1e-8
    ]
    assert len(matching) == 1, f"OFFSET_NOT_FOUND: {offset}"

    base_q = np.asarray(matching[0]["q_deg"], dtype=float)

    print(f"\n========== OFFSET={offset:+.2f}mm ==========")

    for angle in angles:
        q = base_q.copy()
        q[5] = angle

        forward(q)
        cs = get_contacts()

        fixed = [c for c in cs if c["category"] == "FIXED"]
        moving = [c for c in cs if c["category"] == "MOVING"]
        other = [c for c in cs if c["category"] == "OTHER_ROBOT"]

        max_pen = max(
            [0.0] + [
                max(0.0, -c["distance_mm"])
                for c in cs
            ]
        )

        print(
            f"ANGLE={angle:5.2f}",
            f"FIXED={len(fixed)}",
            f"MOVING={len(moving)}",
            f"OTHER_ROBOT={len(other)}",
            f"MAX_PEN={max_pen:.4f}mm"
        )

        for c in cs:
            if c["distance_mm"] < 0:
                print(
                    " CONTACT",
                    c["category"],
                    c["geom"],
                    f"DIST={c['distance_mm']:.4f}mm",
                    "POS=", c["position_local_mm"],
                    "NORMAL=", c["normal_local"]
                )

        results.append({
            "offset_local_y_mm": offset,
            "angle_deg": angle,
            "max_penetration_mm": max_pen,
            "contacts": cs
        })

output = OUT / "B392_45_RESULTS.json"

output.write_text(
    json.dumps({
        "stage": "B392.45",
        "records": results,
        "static_diagnosis_only": True,
        "full_path_verified": False,
        "dynamic_grasp_verified": False,
        "active_scale": 0.0,
        "hardware_connected": False,
        "torque_enable": False
    }, indent=2, ensure_ascii=False)
)

print("\n========== SUMMARY ==========")
print("OFFSETS_CHECKED:", len(offsets))
print("ANGLES_PER_OFFSET:", len(angles))
print("TOTAL_POSES:", len(results))
print("STATIC_DIAGNOSIS_ONLY: True")
print("FULL_PATH_VERIFIED: False")
print("DYNAMIC_GRASP_VERIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", output)
print("B392.45 COMPLETE")
