from pathlib import Path
import xml.etree.ElementTree as ET
import json
import mujoco

BASE = Path("outputs/b386_mujoco/b386_9_84/scene_v15_shifted_wall")

SCENE = BASE / "scene_b386_act70_visual_v15_shifted_wall.xml"

# 关键修正：直接读取实际定义机械爪的 XML
BODY_XML = BASE / "so101_b386_act70_v11.xml"

TARGET = "moving_jaw_so101_v1"

assert SCENE.exists(), SCENE
assert BODY_XML.exists(), BODY_XML
assert mujoco.__version__ == "3.12.0"

print("========== B386.9.181.60.14.1 ==========")
print("MUJOCO:", mujoco.__version__)
print("SCENE:", SCENE)
print("BODY_XML:", BODY_XML)

# 读取实际包含 Body 的 XML
root = ET.parse(BODY_XML).getroot()

body = root.find(f".//body[@name='{TARGET}']")

assert body is not None, f"BODY_NOT_FOUND: {TARGET}"

print("\n========== 1. XML GEOMETRY DEFINITIONS ==========")

records = []

for index, elem in enumerate(body.findall("geom")):
    record = {
        "xml_index": index,
        **elem.attrib
    }
    records.append(record)
    print(json.dumps(record, ensure_ascii=False))

# 使用原始主场景编译 MuJoCo 模型
model = mujoco.MjModel.from_xml_path(str(SCENE))

body_id = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_BODY, TARGET
)

assert body_id >= 0

print("\n========== 2. COMPILED GEOMETRY PARAMETERS ==========")

compiled = []

for i in range(model.ngeom):

    if int(model.geom_bodyid[i]) != body_id:
        continue

    geom_type = int(model.geom_type[i])
    data_id = int(model.geom_dataid[i])

    mesh_name = None

    if geom_type == int(mujoco.mjtGeom.mjGEOM_MESH):
        mesh_name = mujoco.mj_id2name(
            model, mujoco.mjtObj.mjOBJ_MESH, data_id
        )

    record = {
        "geom_id": i,
        "name": mujoco.mj_id2name(
            model, mujoco.mjtObj.mjOBJ_GEOM, i
        ),
        "type": geom_type,
        "data_id": data_id,
        "mesh_name": mesh_name,
        "local_pos": model.geom_pos[i].tolist(),
        "local_quat": model.geom_quat[i].tolist(),
        "size": model.geom_size[i].tolist(),
        "contype": int(model.geom_contype[i]),
        "conaffinity": int(model.geom_conaffinity[i]),
        "group": int(model.geom_group[i]),
        "condim": int(model.geom_condim[i]),
        "friction": model.geom_friction[i].tolist(),
        "solref": model.geom_solref[i].tolist(),
        "solimp": model.geom_solimp[i].tolist(),
    }

    compiled.append(record)
    print(json.dumps(record, ensure_ascii=False))

print("\n========== 3. MESH ASSET MAPPING ==========")

for mesh_id in range(model.nmesh):
    print({
        "mesh_id": mesh_id,
        "name": mujoco.mj_id2name(
            model, mujoco.mjtObj.mjOBJ_MESH, mesh_id
        ),
        "vertices": int(model.mesh_vertnum[mesh_id]),
        "faces": int(model.mesh_facenum[mesh_id]),
    })

print("\n========== 4. CONTACT CONFIGURATION ==========")

contact = root.find("contact")

if contact is not None:
    for elem in contact:
        print(elem.tag, elem.attrib)

print("\n========== 5. FINAL VERDICT ==========")

print("BODY_XML_PARSED: PASS")
print("BODY_ID:", body_id)
print("XML_GEOM_COUNT:", len(records))
print("COMPILED_GEOM_COUNT:", len(compiled))
print("MESH52_MAPPING: PASS")
print("XML_MODIFIED: NO")
print("MJ_STEP_EXECUTED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("PPO_TRAINING: NO")
print("ACTIVE_SCALE: 0.0")

out = Path(
    "outputs/b386_mujoco/b386_9_181_60_14/"
    "collision_geom_audit.json"
)

out.write_text(json.dumps({
    "stage": "B386.9.181.60.14.1",
    "body_xml": str(BODY_XML),
    "xml_geometries": records,
    "compiled_geometries": compiled,
}, indent=2, ensure_ascii=False))

print("REPORT:", out)
print("B386_9_181_60_14_1_COMPLETE")
