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
    "b386_9_181_60_8/mesh_proxy_report.json"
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

def name(kind, i):
    return mujoco.mj_id2name(m, kind, int(i)) or "UNNAMED"

def collision_enabled(a, b):
    return bool(
        (int(m.geom_contype[a]) &
         int(m.geom_conaffinity[b]))
        or
        (int(m.geom_contype[b]) &
         int(m.geom_conaffinity[a]))
    )

object_body = ident(B, "b386_object")
object_geom = ident(G, "b386_object_geom")

object_joint = int(m.body_jntadr[object_body])
object_qid = int(m.jnt_qposadr[object_joint])

joints = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

jids = [ident(J, x) for x in joints]
qids = [int(m.jnt_qposadr[j]) for j in jids]

gripper_bodies = {
    ident(B, "gripper"),
    ident(B, "moving_jaw_so101_v1"),
}

geoms = [
    i for i in range(m.ngeom)
    if int(m.geom_bodyid[i]) in gripper_bodies
]

def mesh_info(g, angle):
    mesh_id = int(m.geom_dataid[g])

    if int(m.geom_type[g]) != int(
        mujoco.mjtGeom.mjGEOM_MESH
    ):
        return None

    start = int(m.mesh_vertadr[mesh_id])
    count = int(m.mesh_vertnum[mesh_id])

    vertices = np.asarray(
        m.mesh_vert[start:start+count]
    )

    local_min = vertices.min(axis=0)
    local_max = vertices.max(axis=0)

    rotation = d.geom_xmat[g].reshape(3, 3)
    position = d.geom_xpos[g]

    world_vertices = (
        vertices @ rotation.T + position
    )

    return {
        "mesh_id": mesh_id,
        "mesh_name": name(M, mesh_id),
        "vertex_count": count,
        "local_min_mm": (local_min * 1000).tolist(),
        "local_max_mm": (local_max * 1000).tolist(),
        "world_min_mm": (
            world_vertices.min(axis=0) * 1000
        ).tolist(),
        "world_max_mm": (
            world_vertices.max(axis=0) * 1000
        ).tolist(),
    }

def geometry_info(g):
    return {
        "id": int(g),
        "name": name(G, g),
        "body": name(B, m.geom_bodyid[g]),
        "type": int(m.geom_type[g]),
        "group": int(m.geom_group[g]),
        "contype": int(m.geom_contype[g]),
        "conaffinity": int(m.geom_conaffinity[g]),
        "size_m": m.geom_size[g].tolist(),
        "local_pos_m": m.geom_pos[g].tolist(),
        "local_quat": m.geom_quat[g].tolist(),
        "mesh_data": int(m.geom_dataid[g]),
    }

print("MUJOCO:", mujoco.__version__)
print("SCENE_HASH: PASS")
print("CANDIDATE_Q:", q.tolist())

print("\n========== COMPILED GEOMETRY ==========")

for g in geoms:
    print(json.dumps(
        geometry_info(g),
        ensure_ascii=False
    ))

results = []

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

    print(f"\n========== ANGLE {angle} DEG ==========")

    records = []

    for g in geoms:

        dist = float(
            mujoco.mj_geomDistance(
                m, d, g, object_geom,
                2.0, np.zeros(6)
            )
        )

        record = {
            "geom_id": int(g),
            "geom": name(G, g),
            "body": name(B, m.geom_bodyid[g]),
            "group": int(m.geom_group[g]),
            "collision_enabled": collision_enabled(
                g, object_geom
            ),
            "distance_mm": dist * 1000,
            "mesh": mesh_info(g, angle),
        }

        records.append(record)

        print(
            f"ID={g} "
            f"GEOM={record['geom']} "
            f"BODY={record['body']} "
            f"DIST={dist*1000:+.4f}mm"
        )

        if record["mesh"]:
            print(
                "  MESH:",
                json.dumps(
                    record["mesh"],
                    ensure_ascii=False
                )
            )

    results.append({
        "gripper_deg": angle,
        "geometries": records,
    })

OUT.write_text(
    json.dumps(results, indent=2, ensure_ascii=False)
)

print("\n========== FINAL VERDICT ==========")
print("GEOMETRY_COUNT:", len(geoms))
print("ANGLES_CHECKED:", 3)
print("MESH_PROXY_AUDIT: COMPLETE")
print("MESH_PROXY_CONSISTENCY_VERIFIED: NO")
print("XML_MODIFIED: NO")
print("MJ_STEP_EXECUTED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("PPO_TRAINING: NO")
print("ACTIVE_SCALE: 0.0")
print("REPORT:", OUT)
