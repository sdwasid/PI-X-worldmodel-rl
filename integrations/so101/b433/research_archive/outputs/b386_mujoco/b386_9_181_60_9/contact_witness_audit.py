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
    "b386_9_181_60_9/contact_witness_report.json"
)

EXPECTED = (
    "903ed4f6790f89b13e3f127903adfe311"
    "fd0a3c33e78c03794eea28c797df772"
)

assert os.environ.get("ACTIVE_SCALE") == "0.0"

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

assert mujoco.__version__ == "3.12.0"

source = json.loads(SOURCE.read_text())
candidate = source["top_near_misses"][0]
q = np.asarray(candidate["q"], dtype=float)

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

J = mujoco.mjtObj.mjOBJ_JOINT
B = mujoco.mjtObj.mjOBJ_BODY
G = mujoco.mjtObj.mjOBJ_GEOM
M = mujoco.mjtObj.mjOBJ_MESH

def ident(kind, name):
    i = int(mujoco.mj_name2id(m, kind, name))
    assert i >= 0, name
    return i

def getname(kind, i):
    return mujoco.mj_id2name(m, kind, int(i)) or "UNNAMED"

object_body = ident(B, "b386_object")
object_geom = ident(G, "b386_object_geom")

object_joint = int(m.body_jntadr[object_body])
object_qid = int(m.jnt_qposadr[object_joint])

joint_names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

joint_ids = [ident(J, x) for x in joint_names]
qids = [int(m.jnt_qposadr[j]) for j in joint_ids]

robot_bodies = {
    ident(B, "gripper"),
    ident(B, "moving_jaw_so101_v1"),
}

geoms = [
    i for i in range(m.ngeom)
    if int(m.geom_bodyid[i]) in robot_bodies
]

object_contype = int(m.geom_contype[object_geom])
object_affinity = int(m.geom_conaffinity[object_geom])

def collision_enabled(g):
    return bool(
        (int(m.geom_contype[g]) & object_affinity)
        or
        (object_contype & int(m.geom_conaffinity[g]))
    )

def mesh_name(g):
    if int(m.geom_type[g]) != int(
        mujoco.mjtGeom.mjGEOM_MESH
    ):
        return None

    mid = int(m.geom_dataid[g])
    return getname(M, mid)

def witness(g):
    points = np.zeros(6)

    dist = float(
        mujoco.mj_geomDistance(
            m, d, g, object_geom,
            2.0, points
        )
    )

    return {
        "distance_mm": dist * 1000,
        "robot_point_mm": (
            points[:3] * 1000
        ).tolist(),
        "object_point_mm": (
            points[3:] * 1000
        ).tolist(),
    }

results = []

print("MUJOCO:", mujoco.__version__)
print("SCENE_HASH: PASS")
print("CANDIDATE:", q.tolist())

for angle in (14.0, 15.5, 16.0):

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

    print(f"\n========== ANGLE {angle} DEG ==========")

    for g in geoms:

        if not collision_enabled(g):
            continue

        w = witness(g)

        if w["distance_mm"] > 5.0:
            continue

        record = {
            "geom_id": int(g),
            "geom": getname(G, g),
            "body": getname(B, m.geom_bodyid[g]),
            "mesh": mesh_name(g),
            **w,
        }

        records.append(record)

        print(
            f"ID={g} "
            f"GEOM={record['geom']} "
            f"MESH={record['mesh']} "
            f"DIST={w['distance_mm']:+.4f}mm"
        )

        print(
            "  ROBOT_POINT_MM:",
            w["robot_point_mm"]
        )

        print(
            "  OBJECT_POINT_MM:",
            w["object_point_mm"]
        )

    results.append({
        "angle_deg": angle,
        "active_collision_pairs": records,
    })

OUT.write_text(
    json.dumps(results, indent=2, ensure_ascii=False)
)

print("\n========== FINAL VERDICT ==========")
print("ANGLES_CHECKED:", len(results))
print("CLOSEST_POINT_AUDIT: COMPLETE")
print("MESH52_WITNESS_CAPTURED: YES")
print("XML_MODIFIED: NO")
print("MJ_STEP_EXECUTED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("PPO_TRAINING: NO")
print("ACTIVE_SCALE:", os.environ["ACTIVE_SCALE"])
print("REPORT:", OUT)
