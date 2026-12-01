import json
import hashlib
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import mujoco

SCENE = Path(
    "outputs/b386_mujoco/b386_9_84/scene_v15_shifted_wall/"
    "scene_b386_act70_visual_v15_shifted_wall.xml"
)

EXPECTED_HASH = (
    "903ed4f6790f89b13e3f127903adfe311"
    "fd0a3c33e78c03794eea28c797df772"
)

EXPECTED_MESH = "moving_jaw_so101_gripper_part0_v1"

assert Path(SCENE).exists()
assert __import__("os").environ["ACTIVE_SCALE"] == "0.0"

for key in (
    "SO101_HARDWARE_CONNECT_APPROVED",
    "SO101_HARDWARE_SETUP_APPROVED",
    "SO101_HARDWARE_TORQUE_APPROVED",
    "SO101_HARDWARE_APPROVED",
):
    assert not __import__("os").environ.get(key), key

digest = hashlib.sha256(SCENE.read_bytes()).hexdigest()
assert digest == EXPECTED_HASH

print("MUJOCO:", mujoco.__version__)
print("SCENE_HASH: PASS")

# 1. XML 原始定义
root = ET.parse(SCENE).getroot()

compiler = root.find("compiler")
meshdir = (
    compiler.attrib.get("meshdir", ".")
    if compiler is not None else "."
)

print("\n========== XML MESH ASSET ==========")

assets = root.findall(".//asset/mesh")

for item in assets:
    if EXPECTED_MESH in item.attrib.get("name", ""):
        print("MESH_ASSET:", item.attrib)

        filename = item.attrib.get("file")

        if filename:
            path = Path(meshdir) / filename
            if not path.is_absolute():
                path = SCENE.parent / path

            print("ASSET_PATH:", path)
            print("ASSET_EXISTS:", path.exists())

            if path.exists():
                print(
                    "ASSET_SHA256:",
                    hashlib.sha256(path.read_bytes()).hexdigest()
                )

# 2. XML 中活动夹爪定义
print("\n========== XML BODY GEOMETRY ==========")

for body in root.iter("body"):
    if body.attrib.get("name") in (
        "moving_jaw_so101_v1",
        "gripper",
    ):
        print("\nBODY:", body.attrib)

        for geom in body.findall("geom"):
            print("GEOM:", geom.attrib)

# 3. 编译模型
m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

def name(kind, idx):
    return mujoco.mj_id2name(m, kind, int(idx)) or "UNNAMED"

mesh_id = next(
    i for i in range(m.nmesh)
    if name(mujoco.mjtObj.mjOBJ_MESH, i) == EXPECTED_MESH
)

mesh_geom = next(
    g for g in range(m.ngeom)
    if int(m.geom_dataid[g]) == mesh_id
    and name(
        mujoco.mjtObj.mjOBJ_BODY,
        m.geom_bodyid[g]
    ) == "moving_jaw_so101_v1"
)

object_geom = mujoco.mj_name2id(
    m, mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom"
)

assert object_geom >= 0

print("\n========== COMPILED MESH52 ==========")

adr = int(m.mesh_vertadr[mesh_id])
num = int(m.mesh_vertnum[mesh_id])

vertices = m.mesh_vert[adr:adr+num]

print("MESH_ID:", mesh_id)
print("GEOM_ID:", mesh_geom)
print("VERTICES:", num)
print("FACES:", int(m.mesh_facenum[mesh_id]))
print("LOCAL_MIN_MM:", (vertices.min(axis=0)*1000).tolist())
print("LOCAL_MAX_MM:", (vertices.max(axis=0)*1000).tolist())

print("GEOM_POS_MM:", (m.geom_pos[mesh_geom]*1000).tolist())
print("GEOM_SIZE:", m.geom_size[mesh_geom].tolist())
print("GEOM_QUAT:", m.geom_quat[mesh_geom].tolist())
print("CONTYPE:", int(m.geom_contype[mesh_geom]))
print("CONAFFINITY:", int(m.geom_conaffinity[mesh_geom]))
print("GROUP:", int(m.geom_group[mesh_geom]))

# 4. 最近点复核
joint_names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

q = np.array([
    -0.03194618838250628,
    0.7213680458675001,
    -0.9530293953039884,
    1.6411848804002835,
    -1.6204094175652177,
    0.40584625038670613,
])

for i, jname in enumerate(joint_names):
    jid = mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_JOINT, jname
    )
    d.qpos[m.jnt_qposadr[jid]] = q[i]

body = mujoco.mj_name2id(
    m, mujoco.mjtObj.mjOBJ_BODY, "b386_object"
)

jadr = int(m.body_jntadr[body])
qadr = int(m.jnt_qposadr[jadr])

d.qpos[qadr:qadr+3] = [0.32, 0.0, 0.053]
d.qpos[qadr+3:qadr+7] = [1, 0, 0, 0]

records = []

for angle in (14.0, 15.5, 16.0):
    d.qpos[m.jnt_qposadr[
        mujoco.mj_name2id(
            m, mujoco.mjtObj.mjOBJ_JOINT, "gripper"
        )
    ]] = np.deg2rad(angle)

    mujoco.mj_forward(m, d)

    points = np.zeros(6)

    dist = mujoco.mj_geomDistance(
        m, d, mesh_geom, object_geom, 2.0, points
    )

    R = d.geom_xmat[mesh_geom].reshape(3, 3)
    local = R.T @ (points[:3] - d.geom_xpos[mesh_geom])

    record = {
        "angle_deg": angle,
        "distance_mm": float(dist*1000),
        "witness_world_mm": (points[:3]*1000).tolist(),
        "object_world_mm": (points[3:]*1000).tolist(),
        "witness_geom_local_mm": (local*1000).tolist(),
    }

    records.append(record)

    print("\nANGLE:", angle)
    print(json.dumps(record, indent=2))

out = Path(
    "outputs/b386_mujoco/b386_9_181_60_10/"
    "mesh52_source_report.json"
)

out.write_text(
    json.dumps(records, indent=2, ensure_ascii=False)
)

print("\n========== FINAL VERDICT ==========")
print("XML_MODIFIED: NO")
print("MJ_STEP_EXECUTED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("PPO_TRAINING: NO")
print("ACTIVE_SCALE: 0.0")
print("REPORT:", out)
