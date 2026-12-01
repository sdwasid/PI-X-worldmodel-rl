import os
import json
import hashlib
import numpy as np
import mujoco

from pathlib import Path

ROOT = Path("outputs/b386_mujoco")

SCENE = ROOT / (
    "b386_9_84/scene_v15_shifted_wall/"
    "scene_b386_act70_visual_v15_shifted_wall.xml"
)

SOURCE = ROOT / (
    "b386_9_181_60_4/constrained_pose_search_report.json"
)

OUT = ROOT / (
    "b386_9_181_60_7/contact_geometry_report.json"
)

EXPECTED = (
    "903ed4f6790f89b13e3f127903adfe311"
    "fd0a3c33e78c03794eea28c797df772"
)

assert os.environ.get("ACTIVE_SCALE") == "0.0"
assert mujoco.__version__ == "3.12.0"

for key in (
    "SO101_HARDWARE_CONNECT_APPROVED",
    "SO101_HARDWARE_SETUP_APPROVED",
    "SO101_HARDWARE_TORQUE_APPROVED",
    "SO101_HARDWARE_APPROVED",
):
    assert not os.environ.get(key), key

assert hashlib.sha256(
    SCENE.read_bytes()
).hexdigest() == EXPECTED

report = json.loads(SOURCE.read_text())
candidate = report["top_near_misses"][0]
q = np.asarray(candidate["q"], dtype=float)

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

def ident(kind, name):
    idx = mujoco.mj_name2id(m, kind, name)
    assert idx >= 0, name
    return int(idx)

J = mujoco.mjtObj.mjOBJ_JOINT
B = mujoco.mjtObj.mjOBJ_BODY
G = mujoco.mjtObj.mjOBJ_GEOM

joint_names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

jids = [ident(J, n) for n in joint_names]
qids = [int(m.jnt_qposadr[j]) for j in jids]

object_body = ident(B, "b386_object")
object_geom = ident(G, "b386_object_geom")

object_joint = int(m.body_jntadr[object_body])
object_qid = int(m.jnt_qposadr[object_joint])

def geom_name(i):
    return mujoco.mj_id2name(m, G, i) or f"UNNAMED_{i}"

def body_name(i):
    return mujoco.mj_id2name(
        m, B, int(m.geom_bodyid[i])
    ) or "UNNAMED_BODY"

def enabled(a, b):
    return bool(
        (int(m.geom_contype[a]) &
         int(m.geom_conaffinity[b]))
        or
        (int(m.geom_contype[b]) &
         int(m.geom_conaffinity[a]))
    )

robot_geoms = [
    i for i in range(m.ngeom)
    if i != object_geom
    and int(m.geom_bodyid[i]) != object_body
    and int(m.geom_group[i]) in (2, 3, 4)
    and enabled(i, object_geom)
]

angles = [14.0, 14.25, 14.5, 14.75, 15.0, 15.25, 15.5, 16.0]

results = []

for angle in angles:

    mujoco.mj_resetData(m, d)

    d.qpos[object_qid:object_qid+3] = [
        0.32, 0.0, 0.053
    ]

    d.qpos[object_qid+3:object_qid+7] = [
        1, 0, 0, 0
    ]

    d.qpos[qids] = q
    d.qpos[qids[-1]] = np.deg2rad(angle)

    mujoco.mj_forward(m, d)

    records = []

    for g in robot_geoms:

        points = np.zeros(6)

        dist = mujoco.mj_geomDistance(
            m, d, g, object_geom,
            2.0, points
        )

        records.append({
            "geom_id": int(g),
            "geom": geom_name(g),
            "body": body_name(g),
            "group": int(m.geom_group[g]),
            "distance_mm": float(dist * 1000),
            "penetrating": bool(dist < -0.0002),
            "point_robot_mm": (
                points[:3] * 1000
            ).tolist(),
            "point_object_mm": (
                points[3:] * 1000
            ).tolist(),
        })

    records.sort(
        key=lambda x: abs(x["distance_mm"])
    )

    penetrating = [
        x for x in records
        if x["penetrating"]
    ]

    results.append({
        "gripper_deg": angle,
        "nearest_pairs": records[:15],
        "penetrations": penetrating,
        "penetration_count": len(penetrating),
    })

    print(f"\n========== GRIPPER {angle:.2f} DEG ==========")

    print("NEAREST 10:")

    for r in records[:10]:
        print(
            f"ID={r['geom_id']} "
            f"GEOM={r['geom']} "
            f"BODY={r['body']} "
            f"GROUP={r['group']} "
            f"DIST={r['distance_mm']:+.4f}mm"
        )

    print("PENETRATIONS:", len(penetrating))

    for r in penetrating:
        print(
            f"  {r['geom']} "
            f"BODY={r['body']} "
            f"DIST={r['distance_mm']:+.4f}mm"
        )

OUT.write_text(
    json.dumps(results, indent=2, ensure_ascii=False)
)

print("\n========== FINAL VERDICT ==========")
print("ANGLES_CHECKED:", len(angles))
print("GEOMETRY_PAIRS_PER_ANGLE:", len(robot_geoms))
print("CONTACT_GEOMETRY_AUDIT: COMPLETE")
print("COLLISION_FREE_POSE_VERIFIED: NO")
print("MJ_STEP_EXECUTED: NO")
print("XML_MODIFIED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("PPO_TRAINING: NO")
print("ACTIVE_SCALE: 0.0")
print("REPORT:", OUT)
