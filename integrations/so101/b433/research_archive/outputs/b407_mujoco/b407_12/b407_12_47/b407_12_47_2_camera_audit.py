import json
import numpy as np
import mujoco
from pathlib import Path

ROOT = Path.home() / "Projects/SO101-ACT-Residual-PPO"

SCENE = ROOT / (
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/scene_b388_1_gap50.xml"
)

OUT = ROOT / "outputs/b407_mujoco/b407_12/b407_12_47"

STATE = np.array([
    -14.505494,
    -59.868134,
    32.395603,
    97.978020,
    16.351648,
    50.212994
])

OBJECT = np.array([0.2728, 0.1656, 0.053])

JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper"
]

CAMERAS = ["front_cam", "wrist_cam"]

print("========== B407.12.47.2 START ==========")

assert SCENE.is_file(), "SCENE_MISSING"

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

joint_ids = [
    mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, name
    )
    for name in JOINTS
]

assert all(x >= 0 for x in joint_ids), "JOINT_MISSING"

qpos_ids = [
    int(model.jnt_qposadr[x])
    for x in joint_ids
]

data.qpos[qpos_ids[:5]] = np.deg2rad(STATE[:5])
data.qpos[qpos_ids[5]] = 0.7894891866084001

object_joint = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_JOINT,
    "b386_object_freejoint"
)

assert object_joint >= 0

object_addr = int(model.jnt_qposadr[object_joint])

data.qpos[object_addr:object_addr+7] = np.array([
    *OBJECT, 1.0, 0.0, 0.0, 0.0
])

mujoco.mj_forward(model, data)

print("\n===== CAMERA PARAMETERS =====")

result = {
    "stage": "B407.12.47.2",
    "scene": str(SCENE),
    "cameras": {},
    "joints": {},
    "bodies": {},
    "simulation_stepped": False,
    "hardware_connected": False,
    "torque_enabled": False
}

for name in CAMERAS:

    cid = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_CAMERA, name
    )

    if cid < 0:
        print(name, "MISSING")
        continue

    camera = {
        "id": int(cid),
        "position": model.cam_pos[cid].tolist(),
        "quaternion": model.cam_quat[cid].tolist(),
        "fovy": float(model.cam_fovy[cid]),
        "resolution": [640, 480],
        "world_position": data.cam_xpos[cid].tolist(),
        "world_rotation": data.cam_xmat[cid].reshape(3,3).tolist()
    }

    result["cameras"][name] = camera

    print("\n", name)
    print(json.dumps(camera, indent=2))

print("\n===== JOINT WORLD POSITIONS =====")

for name in JOINTS:

    bid = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_BODY, name
    )

    if bid < 0:
        print(name, "BODY_NOT_FOUND")
        continue

    body = {
        "id": int(bid),
        "position": data.xpos[bid].tolist(),
        "rotation": data.xmat[bid].reshape(3,3).tolist()
    }

    result["bodies"][name] = body

    print(name, body["position"])

print("\n===== TARGET OBJECT =====")

object_body = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_BODY, "b386_object"
)

if object_body >= 0:
    result["object_world_position"] = (
        data.xpos[object_body].tolist()
    )
    print(result["object_world_position"])

print("\n===== MODEL INTRINSIC SETTINGS =====")

result["model"] = {
    "ncam": int(model.ncam),
    "nbody": int(model.nbody),
    "njnt": int(model.njnt),
    "timestep": float(model.opt.timestep)
}

print(json.dumps(result["model"], indent=2))

path = OUT / "B407_12_47_2_REPORT.json"

path.write_text(
    json.dumps(result, indent=2),
    encoding="utf-8"
)

print("\nREPORT:", path)
print("XML_MODIFIED: FALSE")
print("SIMULATION_STEPPED: FALSE")
print("HARDWARE_CONNECTED: FALSE")
print("TORQUE_ENABLE: FALSE")
print("========== B407.12.47.2 COMPLETE ==========")
