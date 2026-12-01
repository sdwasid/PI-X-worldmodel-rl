import json
from pathlib import Path

import numpy as np
import mujoco

ROOT = Path.cwd()

SCENE = ROOT / (
    "outputs/b407_mujoco/b407_12/b407_12_53/"
    "scene_b407_12_53_2_bin2_left_candidate.xml"
)

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

cid = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_CAMERA,
    "wrist_cam"
)

assert cid >= 0

print("========== CAMERA MODEL DIAGNOSTIC ==========")

print("MUJOCO VERSION:", mujoco.__version__)
print("CAMERA ID:", cid)
print("CAMERA BODY:", model.cam_bodyid[cid])
print("CAMERA MODE:", model.cam_mode[cid])
print("CAMERA POSITION:", model.cam_pos[cid])
print("CAMERA QUAT:", model.cam_quat[cid])
print("CAMERA FOVY:", model.cam_fovy[cid])

for name in [
    "cam_intrinsic",
    "cam_sensorsize",
    "cam_resolution",
    "cam_focal",
    "cam_ipd",
]:
    if hasattr(model, name):
        print(name.upper(), getattr(model, name)[cid])

renderer = mujoco.Renderer(
    model,
    height=480,
    width=640
)

renderer.enable_segmentation_rendering()

print("\n========== PROJECTION TEST ==========")

for fovy in [34.455493, 40, 46, 52, 60]:

    model.cam_fovy[cid] = fovy

    mujoco.mj_forward(model, data)

    renderer.update_scene(
        data,
        camera="wrist_cam"
    )

    scene_cam = renderer.scene.camera[0]

    print("\nFOVY:", fovy)
    print("MODEL FOVY:", model.cam_fovy[cid])
    print("SCENE CAMERA FOV:", scene_cam.frustum_bottom,
          scene_cam.frustum_top)
    print("SCENE CAMERA POS:", scene_cam.pos)
    print("SCENE CAMERA MAT:", scene_cam.mat)

    seg = renderer.render().copy()

    print("SEGMENTATION HASH:",
          __import__("hashlib").sha256(
              seg.tobytes()
          ).hexdigest())

renderer.close()

print("\nDIAGNOSTIC COMPLETE")
print("SIMULATION_STEPPED: FALSE")
print("HARDWARE_CONNECTED: FALSE")
print("TORQUE_ENABLE: FALSE")
print("ACTIVE_SCALE: 0.0")
