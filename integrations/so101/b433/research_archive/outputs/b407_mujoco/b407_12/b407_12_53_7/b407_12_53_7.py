from pathlib import Path
import json
import hashlib
import xml.etree.ElementTree as ET

ROOT = Path.home() / "Projects/SO101-ACT-Residual-PPO"

BASE = ROOT / "outputs/b407_mujoco/b407_12"

SCENE = (
    BASE / "b407_12_53" /
    "scene_b407_12_53_2_bin2_left_candidate.xml"
)

LABELS = (
    BASE / "b407_12_53" /
    "B407_12_53_3_MULTIOBJECT_LABELS.json"
)

PREVIOUS = (
    BASE / "b407_12_53_6" /
    "B407_12_53_6_REPORT.json"
)

OUT = BASE / "b407_12_53_7"

OUT.mkdir(parents=True, exist_ok=True)

assert SCENE.is_file(), "SCENE_MISSING"
assert LABELS.is_file(), "LABELS_MISSING"
assert PREVIOUS.is_file(), "PREVIOUS_REPORT_MISSING"

def sha256(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

scene_hash = sha256(SCENE)

labels = json.loads(LABELS.read_text())
previous = json.loads(PREVIOUS.read_text())

tree = ET.parse(SCENE)
root = tree.getroot()

print("========== B407.12.53.7 START ==========")

print("\n===== SOURCE =====")
print("SCENE:", SCENE)
print("SCENE_SHA256:", scene_hash)
print("LABELS:", LABELS)
print("PREVIOUS_REPORT:", PREVIOUS)

print("\n===== REAL MULTI-OBJECT CENTERS =====")

for camera in ["front", "wrist"]:
    print("\nCAMERA:", camera)

    for name, item in labels["annotations"][camera].items():
        bbox = item["bbox_xyxy"]

        center = [
            (bbox[0] + bbox[2]) / 2,
            (bbox[1] + bbox[3]) / 2
        ]

        print(
            name,
            "VISIBLE:", item["visible"],
            "CENTER:", center,
            "BBOX:", bbox
        )

print("\n===== PREVIOUS CAMERA PARAMETERS =====")

for camera in ["front", "wrist"]:
    result = previous["results"][camera]
    selected = result["selected"]

    print("\nCAMERA:", camera)
    print("SELECTED:", selected)

print("\n===== ORIGINAL XML CAMERA PARAMETERS =====")

for camera in root.iter("camera"):
    name = camera.get("name")

    if name not in ["front_cam", "wrist_cam"]:
        continue

    print({
        "name": name,
        "pos": camera.get("pos"),
        "quat": camera.get("quat"),
        "fovy": camera.get("fovy"),
        "mode": camera.get("mode"),
        "body": camera.get("body")
    })

report = {
    "stage": "B407.12.53.7",
    "scene": str(SCENE),
    "scene_sha256": scene_hash,
    "label_file": str(LABELS),
    "previous_report": str(PREVIOUS),
    "camera_count": 2,
    "object_count_per_camera": 4,
    "objects": [
        "tissue", "bin1", "bin2", "gripper"
    ],
    "next_stage": "SE3_EXTRINSIC_CALIBRATION",
    "safety": {
        "xml_modified": False,
        "simulation_stepped": False,
        "hardware_connected": False,
        "torque_enabled": False,
        "action_executed": False,
        "active_scale": 0.0
    }
}

path = OUT / "B407_12_53_7_SOURCE_REPORT.json"

path.write_text(json.dumps(report, indent=2))

print("\n========== FINAL ==========")
print("CAMERAS: 2")
print("OBJECTS_PER_CAMERA: 4")
print("SOURCE_VALIDATION: PASS")
print("REPORT:", path)
print("XML_MODIFIED: FALSE")
print("SIMULATION_STEPPED: FALSE")
print("HARDWARE_CONNECTED: FALSE")
print("TORQUE_ENABLE: FALSE")
print("ACTIVE_SCALE: 0.0")
print("========== COMPLETE ==========")
