import xml.etree.ElementTree as ET
from pathlib import Path
import json
import hashlib

ROOT = Path("outputs/b386_mujoco/b386_9_84/scene_v15_shifted_wall")
SCENE = ROOT / "scene_b386_act70_visual_v15_shifted_wall.xml"

TARGET = "moving_jaw_so101_gripper_part0_v1"

EXPECTED = (
    "903ed4f6790f89b13e3f127903adfe311"
    "fd0a3c33e78c03794eea28c797df772"
)

assert hashlib.sha256(SCENE.read_bytes()).hexdigest() == EXPECTED

print("========== 1. ALL XML MESH ASSETS ==========")

xml_files = list(ROOT.rglob("*.xml"))
asset_records = []

for xml in xml_files:
    root = ET.parse(xml).getroot()

    compiler = root.find("compiler")
    meshdir = compiler.get("meshdir", "") if compiler is not None else ""

    mesh_root = (xml.parent / meshdir).resolve()

    for node in root.iter("mesh"):
        record = {
            "xml": str(xml),
            "parent": node.tag,
            "attributes": node.attrib.copy(),
            "meshdir": str(mesh_root),
        }

        asset_records.append(record)

        print("\nXML:", xml)
        print("ATTRIBUTES:", node.attrib)
        print("MESHDIR:", mesh_root)

        filename = node.get("file")

        if filename:
            candidates = [
                mesh_root / filename,
                xml.parent / filename,
            ]

            for candidate in candidates:
                print(
                    "FILE:", candidate,
                    "EXISTS:", candidate.exists()
                )

print("\n========== 2. ASSET DIRECTORY ==========")

asset_dir = ROOT / "assets"

if asset_dir.exists():
    for p in sorted(asset_dir.rglob("*")):
        if p.is_file() and p.suffix.lower() in (
            ".stl", ".obj", ".msh", ".ply"
        ):
            print(
                "ASSET:",
                p,
                "SIZE:",
                p.stat().st_size
            )
else:
    print("ASSET DIRECTORY NOT FOUND:", asset_dir)

print("\n========== 3. SEARCH PROJECT MESH FILES ==========")

project = Path.cwd()

for p in project.rglob("*"):
    if not p.is_file():
        continue

    if any(x in p.parts for x in (
        ".git", ".venv", "__pycache__", "site-packages"
    )):
        continue

    if p.suffix.lower() not in (".stl", ".obj", ".msh", ".ply"):
        continue

    if "moving_jaw" in p.name.lower() or "part0" in p.name.lower():
        print("MATCH:", p, "SIZE:", p.stat().st_size)

print("\n========== 4. COLLISION CLASS ==========")

for xml in xml_files:
    root = ET.parse(xml).getroot()

    for default in root.iter("default"):
        for child in default:
            if child.tag == "geom":
                if child.get("class") == "collision_gripper_mesh":
                    print("XML:", xml)
                    print("CLASS:", child.attrib)

print("\n========== 5. FINAL ==========")

print("XML_FILES:", len(xml_files))
print("MESH_ASSET_DECLARATIONS:", len(asset_records))
print("TARGET:", TARGET)
print("SCENE_HASH: PASS")
print("XML_MODIFIED: NO")
print("MJ_STEP_EXECUTED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE:", __import__("os").environ.get("ACTIVE_SCALE"))

out = Path(
    "outputs/b386_mujoco/b386_9_181_60_12/"
    "mesh_asset_trace.json"
)

out.write_text(json.dumps(
    asset_records, indent=2, ensure_ascii=False
))

print("REPORT:", out)
