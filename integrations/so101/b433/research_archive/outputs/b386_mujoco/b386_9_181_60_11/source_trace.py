import xml.etree.ElementTree as ET
from pathlib import Path
import hashlib
import json
import mujoco

SCENE = Path(
    "outputs/b386_mujoco/b386_9_84/scene_v15_shifted_wall/"
    "scene_b386_act70_visual_v15_shifted_wall.xml"
)

TARGET_MESH = "moving_jaw_so101_gripper_part0_v1"
TARGET_BODY = "moving_jaw_so101_v1"

EXPECTED_HASH = (
    "903ed4f6790f89b13e3f127903adfe311"
    "fd0a3c33e78c03794eea28c797df772"
)

assert __import__("os").environ["ACTIVE_SCALE"] == "0.0"
assert hashlib.sha256(SCENE.read_bytes()).hexdigest() == EXPECTED_HASH

for key in (
    "SO101_HARDWARE_CONNECT_APPROVED",
    "SO101_HARDWARE_SETUP_APPROVED",
    "SO101_HARDWARE_TORQUE_APPROVED",
    "SO101_HARDWARE_APPROVED",
):
    assert not __import__("os").environ.get(key), key

visited = set()
assets = []
definitions = []
include_errors = []

def scan(path, depth=0):
    path = path.resolve()

    if path in visited:
        return

    visited.add(path)

    if not path.exists():
        include_errors.append(str(path))
        return

    print("\n" + "=" * 65)
    print("XML:", path)
    print("DEPTH:", depth)

    root = ET.parse(path).getroot()

    for compiler in root.iter("compiler"):
        print("COMPILER:", compiler.attrib)

    for node in root.iter("mesh"):
        if node.attrib.get("name") == TARGET_MESH:
            record = {
                "xml": str(path),
                "attributes": node.attrib.copy()
            }
            assets.append(record)
            print("FOUND MESH ASSET:", record)

            filename = node.attrib.get("file")

            if filename:
                candidates = [
                    path.parent / filename,
                    SCENE.parent / filename,
                    Path.cwd() / filename,
                ]

                for candidate in candidates:
                    candidate = candidate.resolve()
                    print(
                        "ASSET CANDIDATE:",
                        candidate,
                        "EXISTS:",
                        candidate.exists()
                    )

    for body in root.iter("body"):
        if body.attrib.get("name") == TARGET_BODY:
            record = {
                "xml": str(path),
                "body": body.attrib.copy(),
                "geoms": [g.attrib.copy() for g in body.findall("geom")]
            }

            definitions.append(record)
            print("FOUND BODY:", json.dumps(
                record, indent=2, ensure_ascii=False
            ))

    for geom in root.iter("geom"):
        if geom.attrib.get("mesh") == TARGET_MESH:
            print("FOUND MESH GEOM:", geom.attrib)

    for include in root.iter("include"):
        filename = include.attrib.get("file")

        if not filename:
            continue

        child = (path.parent / filename).resolve()

        print("INCLUDE:", filename)
        print("RESOLVED:", child)

        scan(child, depth + 1)


print("========== RECURSIVE XML TRACE ==========")
scan(SCENE)

print("\n========== COMPILED MODEL ==========")

m = mujoco.MjModel.from_xml_path(str(SCENE))

G = mujoco.mjtObj.mjOBJ_GEOM
M = mujoco.mjtObj.mjOBJ_MESH
B = mujoco.mjtObj.mjOBJ_BODY

for i in range(m.ngeom):
    if int(m.geom_dataid[i]) < 0:
        continue

    mid = int(m.geom_dataid[i])
    mesh_name = mujoco.mj_id2name(m, M, mid)

    if mesh_name == TARGET_MESH:
        print("GEOM_ID:", i)
        print("MESH_ID:", mid)
        print("MESH_NAME:", mesh_name)
        print("BODY:", mujoco.mj_id2name(
            m, B, int(m.geom_bodyid[i])
        ))
        print("GEOM_POS:", m.geom_pos[i].tolist())
        print("GEOM_QUAT:", m.geom_quat[i].tolist())
        print("GEOM_SIZE:", m.geom_size[i].tolist())
        print("CONTYPE:", int(m.geom_contype[i]))
        print("CONAFFINITY:", int(m.geom_conaffinity[i]))
        print("GROUP:", int(m.geom_group[i]))

        for attr in ("mesh_pos", "mesh_quat", "mesh_scale"):
            value = getattr(m, attr, None)
            if value is not None:
                print(attr.upper(), value[mid].tolist())

print("\n========== FINAL VERDICT ==========")
print("XML_FILES_SCANNED:", len(visited))
print("MESH_ASSET_DEFINITIONS:", len(assets))
print("BODY_DEFINITIONS:", len(definitions))
print("INCLUDE_ERRORS:", include_errors)

print("SCENE_HASH: PASS")
print("XML_MODIFIED: NO")
print("MJ_STEP_EXECUTED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("PPO_TRAINING: NO")
print("ACTIVE_SCALE: 0.0")

report = {
    "stage": "B386.9.181.60.11",
    "xml_files": [str(p) for p in sorted(visited)],
    "mesh_assets": assets,
    "body_definitions": definitions,
    "include_errors": include_errors,
}

out = Path(
    "outputs/b386_mujoco/b386_9_181_60_11/"
    "source_trace_report.json"
)

out.write_text(json.dumps(
    report, indent=2, ensure_ascii=False
))

print("REPORT:", out)
