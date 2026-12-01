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
    "b386_9_181_60_5/collision_surface_report.json"
)

EXPECTED = (
    "903ed4f6790f89b13e3f127903adfe311"
    "fd0a3c33e78c03794eea28c797df772"
)

assert os.environ.get("ACTIVE_SCALE") == "0.0"
assert mujoco.__version__ == "3.12.0"

assert hashlib.sha256(
    SCENE.read_bytes()
).hexdigest() == EXPECTED

for key in (
    "SO101_HARDWARE_CONNECT_APPROVED",
    "SO101_HARDWARE_SETUP_APPROVED",
    "SO101_HARDWARE_TORQUE_APPROVED",
    "SO101_HARDWARE_APPROVED",
):
    assert not os.environ.get(key), key

report = json.loads(SOURCE.read_text())

candidates = report["top_near_misses"][:5]

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

G = mujoco.mjtObj.mjOBJ_GEOM
J = mujoco.mjtObj.mjOBJ_JOINT
B = mujoco.mjtObj.mjOBJ_BODY
M = mujoco.mjtObj.mjOBJ_MESH

def name(kind, idx):
    result = mujoco.mj_id2name(m, kind, int(idx))
    return result or f"UNNAMED_{idx}"

def ident(kind, value):
    idx = int(mujoco.mj_name2id(m, kind, value))
    assert idx >= 0, value
    return idx

joints = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

jids = [ident(J, n) for n in joints]
qids = [int(m.jnt_qposadr[j]) for j in jids]

fixed_body = ident(B, "gripper")
moving_body = ident(B, "moving_jaw_so101_v1")
object_body = ident(B, "b386_object")
object_geom = ident(G, "b386_object_geom")

free_j = int(m.body_jntadr[object_body])
free_q = int(m.jnt_qposadr[free_j])

fixed = [
    i for i in range(m.ngeom)
    if int(m.geom_bodyid[i]) == fixed_body
]

moving = [
    i for i in range(m.ngeom)
    if int(m.geom_bodyid[i]) == moving_body
]

def collision_enabled(a, b):
    return bool(
        (int(m.geom_contype[a]) &
         int(m.geom_conaffinity[b]))
        or
        (int(m.geom_contype[b]) &
         int(m.geom_conaffinity[a]))
    )

def mesh_name(g):
    if int(m.geom_type[g]) != int(mujoco.mjtGeom.mjGEOM_MESH):
        return None

    mid = int(m.geom_dataid[g])

    if mid < 0:
        return None

    return name(M, mid)

def geometry_info(g):
    return {
        "id": int(g),
        "name": name(G, g),
        "body": name(
            B, int(m.geom_bodyid[g])
        ),
        "group": int(m.geom_group[g]),
        "type": int(m.geom_type[g]),
        "mesh": mesh_name(g),
        "contype": int(m.geom_contype[g]),
        "conaffinity": int(m.geom_conaffinity[g]),
        "local_pos": m.geom_pos[g].tolist(),
        "local_quat": m.geom_quat[g].tolist(),
        "size": m.geom_size[g].tolist(),
    }

def pair_distance(a, b):
    points = np.zeros(6)

    dist = mujoco.mj_geomDistance(
        m, d, int(a), int(b),
        2.0, points
    )

    return {
        "distance_mm": float(dist * 1000),
        "point_a_world_mm": (
            points[:3] * 1000
        ).tolist(),
        "point_b_world_mm": (
            points[3:] * 1000
        ).tolist(),
    }

print("========== B386.9.181.60.5 ==========")
print("MUJOCO:", mujoco.__version__)
print("SCENE_HASH: PASS")

print("\n========== GEOMETRY CLASSIFICATION ==========")

for g in fixed + moving:
    print(json.dumps(
        geometry_info(g),
        ensure_ascii=False
    ))

results = []

for rank, candidate in enumerate(candidates, 1):

    q = np.asarray(candidate["q"], dtype=float)

    mujoco.mj_resetData(m, d)

    d.qpos[free_q:free_q+3] = [
        0.32, 0.0, 0.053
    ]

    d.qpos[free_q+3:free_q+7] = [
        1, 0, 0, 0
    ]

    d.qpos[qids] = q

    mujoco.mj_forward(m, d)

    print(f"\n========== CANDIDATE {rank} ==========")

    pairs = []

    for jaw_name, geoms in (
        ("FIXED", fixed),
        ("MOVING", moving),
    ):

        for g in geoms:

            enabled = collision_enabled(
                g, object_geom
            )

            result = pair_distance(
                g, object_geom
            )

            row = {
                "jaw": jaw_name,
                "geometry": geometry_info(g),
                "collision_enabled": enabled,
                **result,
            }

            pairs.append(row)

            print(
                jaw_name,
                name(G, g),
                "ACTIVE=", enabled,
                "DIST_MM=",
                round(result["distance_mm"], 5),
                "POINT_A=",
                result["point_a_world_mm"],
                "POINT_B=",
                result["point_b_world_mm"],
            )

    active = [
        x for x in pairs
        if x["collision_enabled"]
    ]

    penetrating = [
        x for x in active
        if x["distance_mm"] < -0.2
    ]

    print("\nACTIVE_COLLISION_PAIRS:", len(active))
    print("PENETRATING_PAIRS:", len(penetrating))

    results.append({
        "rank": rank,
        "joint_positions_rad": q.tolist(),
        "pairs": pairs,
        "active_pairs": len(active),
        "penetrating_pairs": len(penetrating),
    })

OUT.write_text(
    json.dumps(results, indent=2)
)

print("\n========== FINAL VERDICT ==========")
print("CANDIDATES_AUDITED:", len(results))
print("NEAREST_SURFACE_POINTS: RECORDED")
print("COLLISION_MASK_AUDIT: COMPLETE")
print("ORIGINAL_XML_MODIFIED: NO")
print("MJ_STEP_EXECUTED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("PPO_TRAINING: NO")
print("ACTIVE_SCALE: 0.0")
print("REPORT:", OUT)
