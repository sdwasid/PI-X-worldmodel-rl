import os
import json
from pathlib import Path

import mujoco
import numpy as np

assert os.environ.get("ACTIVE_SCALE") == "0.0"

for key in (
    "SO101_HARDWARE_CONNECT_APPROVED",
    "SO101_HARDWARE_SETUP_APPROVED",
    "SO101_HARDWARE_TORQUE_APPROVED",
    "SO101_HARDWARE_APPROVED",
):
    assert not os.environ.get(key), key

ROOT = Path("outputs/b386_mujoco").resolve()
OUT = ROOT / "b386_9_109"
OUT.mkdir(parents=True, exist_ok=True)

SCENE = ROOT / (
    "b386_9_84/scene_v15_shifted_wall/"
    "scene_b386_act70_visual_v15_shifted_wall.xml"
)

assert SCENE.is_file()

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

mujoco.mj_forward(model, data)

print("========== B386.9.109 CAMERA AUDIT ==========")

print("SCENE:", SCENE)
print("CAMERA_COUNT:", model.ncam)
print("MODEL_OFFWIDTH:", model.vis.global_.offwidth)
print("MODEL_OFFHEIGHT:", model.vis.global_.offheight)

cameras = []

for i in range(model.ncam):
    name = mujoco.mj_id2name(
        model,
        mujoco.mjtObj.mjOBJ_CAMERA,
        i,
    ) or f"unnamed_camera_{i}"

    body_id = int(model.cam_bodyid[i])

    body_name = mujoco.mj_id2name(
        model,
        mujoco.mjtObj.mjOBJ_BODY,
        body_id,
    ) or f"body_{body_id}"

    position = data.cam_xpos[i].copy()
    rotation = data.cam_xmat[i].reshape(3, 3).copy()

    camera = {
        "id": i,
        "name": name,
        "body": body_name,
        "position_world_m": position.tolist(),
        "rotation_world": rotation.tolist(),
        "fovy_deg": float(model.cam_fovy[i]),
    }

    cameras.append(camera)

    print(f"\n===== CAMERA {i} =====")
    print("NAME:", name)
    print("PARENT_BODY:", body_name)
    print(
        "POSITION_WORLD_M:",
        np.round(position, 5).tolist(),
    )
    print(
        "FOVY_DEG:",
        round(float(model.cam_fovy[i]), 5),
    )

# 仅按明确的名称识别，不擅自将其他相机
# 当成真实 front/wrist 相机。
front = [
    c for c in cameras
    if "front" in c["name"].lower()
]

wrist = [
    c for c in cameras
    if "wrist" in c["name"].lower()
]

front_ready = len(front) == 1
wrist_ready = len(wrist) == 1

mapping_ready = (
    front_ready
    and wrist_ready
    and front[0]["id"] != wrist[0]["id"]
)

print("\n========== CAMERA MAPPING ==========")

print(
    "FRONT_CANDIDATES:",
    [c["name"] for c in front],
)

print(
    "WRIST_CANDIDATES:",
    [c["name"] for c in wrist],
)

print("FRONT_CAMERA_IDENTIFIED:", front_ready)
print("WRIST_CAMERA_IDENTIFIED:", wrist_ready)

print("DUAL_CAMERA_MAPPING_READY:", mapping_ready)

report = {
    "stage": "B386.9.109",
    "scene": str(SCENE),
    "camera_count": model.ncam,
    "cameras": cameras,
    "front_candidates": [
        c["name"] for c in front
    ],
    "wrist_candidates": [
        c["name"] for c in wrist
    ],
    "dual_camera_mapping_ready": mapping_ready,
    "expected_image_size": [640, 480],
    "render_executed": False,
    "act_visual_closed_loop": False,
    "original_xml_modified": False,
    "ppo_training": False,
    "real_robot_connection": False,
    "active_scale": 0.0,
}

path = OUT / "camera_audit.json"

path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8",
)

print("\n========== FINAL VERDICT ==========")
print("CAMERA_INVENTORY: COMPLETE")
print(
    "DUAL_CAMERA_MAPPING_READY:",
    mapping_ready,
)
print("ORIGINAL_XML_MODIFIED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("PPO_TRAINING: NO")
print("ACTIVE_SCALE: 0.0")
print("REPORT:", path)
print("B386_9_109_CAMERA_AUDIT_COMPLETE")
