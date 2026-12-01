from pathlib import Path
import xml.etree.ElementTree as ET
import json
import hashlib
import mujoco
import numpy as np

ROOT = Path.home() / "Projects/SO101-ACT-Residual-PPO"

SCENE = ROOT / (
    "outputs/b407_mujoco/b407_12/b407_12_53/"
    "scene_b407_12_53_2_bin2_left_candidate.xml"
)

OUT = ROOT / "outputs/b407_mujoco/b407_12/b407_12_53_7"

visited = set()
camera_defs = []
include_errors = []

def scan_xml(path):
    path = path.resolve()

    if path in visited:
        return

    visited.add(path)

    if not path.is_file():
        include_errors.append(str(path))
        return

    try:
        tree = ET.parse(path)
    except Exception as e:
        include_errors.append(f"{path}: {e}")
        return

    root = tree.getroot()

    def walk(node, body_chain):
        current = body_chain

        if node.tag == "body":
            current = body_chain + [
                node.get("name", "UNNAMED")
            ]

        if node.tag == "camera":
            camera_defs.append({
                "file": str(path),
                "name": node.get("name"),
                "body_chain": current,
                "pos": node.get("pos"),
                "quat": node.get("quat"),
                "fovy": node.get("fovy"),
                "mode": node.get("mode"),
                "target": node.get("target"),
                "resolution": node.get("resolution")
            })

        for child in node:
            walk(child, current)

    walk(root, [])

    for inc in root.iter("include"):
        filename = inc.get("file")

        if filename:
            scan_xml(path.parent / filename)

print("========== B407.12.53.7.1 START ==========")

assert SCENE.is_file()

scan_xml(SCENE)

print("\n===== XML CAMERA DEFINITIONS =====")

for item in camera_defs:
    print(json.dumps(item, indent=2))

print("\n===== MUJOCO ACTUAL CAMERA MODEL =====")

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

mujoco.mj_forward(model, data)

actual = {}

for name in ["front_cam", "wrist_cam"]:
    cid = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_CAMERA, name
    )

    assert cid >= 0, f"CAMERA_MISSING:{name}"

    bid = int(model.cam_bodyid[cid])

    body_name = mujoco.mj_id2name(
        model, mujoco.mjtObj.mjOBJ_BODY, bid
    )

    item = {
        "camera_id": cid,
        "parent_body_id": bid,
        "parent_body": body_name,
        "local_position": model.cam_pos[cid].tolist(),
        "local_quaternion": model.cam_quat[cid].tolist(),
        "world_position": data.cam_xpos[cid].tolist(),
        "world_rotation": data.cam_xmat[cid].reshape(3,3).tolist(),
        "fovy": float(model.cam_fovy[cid])
    }

    actual[name] = item

    print("\n", name)
    print(json.dumps(item, indent=2))

report = {
    "stage": "B407.12.53.7.1",
    "scene_sha256": hashlib.sha256(
        SCENE.read_bytes()
    ).hexdigest(),
    "xml_files_scanned": [str(x) for x in sorted(visited)],
    "camera_definitions": camera_defs,
    "include_errors": include_errors,
    "mujoco_cameras": actual,
    "safety": {
        "xml_modified": False,
        "simulation_stepped": False,
        "hardware_connected": False,
        "torque_enabled": False,
        "action_executed": False,
        "active_scale": 0.0
    }
}

path = OUT / "B407_12_53_7_1_REPORT.json"

path.write_text(json.dumps(report, indent=2))

print("\n========== FINAL ==========")
print("XML_FILES_SCANNED:", len(visited))
print("CAMERA_DEFINITIONS:", len(camera_defs))
print("MUJOCO_CAMERAS:", len(actual))
print("INCLUDE_ERRORS:", len(include_errors))
print("REPORT:", path)
print("XML_MODIFIED: FALSE")
print("SIMULATION_STEPPED: FALSE")
print("HARDWARE_CONNECTED: FALSE")
print("TORQUE_ENABLE: FALSE")
print("ACTIVE_SCALE: 0.0")
print("========== COMPLETE ==========")
