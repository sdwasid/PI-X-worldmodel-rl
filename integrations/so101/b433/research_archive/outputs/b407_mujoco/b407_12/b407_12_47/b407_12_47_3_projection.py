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

JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper"
]

CAMERAS = ["front_cam", "wrist_cam"]

WIDTH = 640
HEIGHT = 480

print("========== B407.12.47.3 START ==========")

assert SCENE.is_file(), "SCENE_MISSING"

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

# 1. Restore joint state
joint_results = {}

for name, value in zip(JOINTS, STATE):

    jid = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, name
    )

    assert jid >= 0, f"JOINT_MISSING:{name}"

    body_id = int(model.jnt_bodyid[jid])
    qpos_id = int(model.jnt_qposadr[jid])

    if name == "gripper":
        data.qpos[qpos_id] = 0.7894891866084001
    else:
        data.qpos[qpos_id] = np.deg2rad(value)

    joint_results[name] = {
        "joint_id": int(jid),
        "body_id": body_id,
        "body_name": mujoco.mj_id2name(
            model, mujoco.mjtObj.mjOBJ_BODY, body_id
        ),
        "qpos_address": qpos_id
    }

# 2. Restore object
object_jid = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_JOINT,
    "b386_object_freejoint"
)

assert object_jid >= 0, "OBJECT_JOINT_MISSING"

object_addr = int(model.jnt_qposadr[object_jid])

OBJECT = np.array([0.2728, 0.1656, 0.053])

data.qpos[object_addr:object_addr+7] = [
    *OBJECT, 1.0, 0.0, 0.0, 0.0
]

# Forward kinematics only
mujoco.mj_forward(model, data)

print("\n===== COMPLETE BODY LIST =====")

bodies = {}

for bid in range(model.nbody):

    name = mujoco.mj_id2name(
        model, mujoco.mjtObj.mjOBJ_BODY, bid
    )

    pos = data.xpos[bid].tolist()

    bodies[name or f"body_{bid}"] = {
        "id": bid,
        "position": pos
    }

    print(bid, name, np.round(pos, 6))

print("\n===== JOINT TO BODY MAPPING =====")

for name, info in joint_results.items():

    bid = info["body_id"]

    info["world_position"] = data.xpos[bid].tolist()

    print(
        name,
        "->",
        info["body_name"],
        "->",
        np.round(data.xpos[bid], 6)
    )

# 3. Camera projection
def project(camera_name, world_point):

    cid = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_CAMERA,
        camera_name
    )

    assert cid >= 0, f"CAMERA_MISSING:{camera_name}"

    R = data.cam_xmat[cid].reshape(3, 3)
    C = data.cam_xpos[cid]

    # World -> camera coordinates
    p_cam = R.T @ (world_point - C)

    depth = -float(p_cam[2])

    if depth <= 0:
        return {
            "camera_xyz": p_cam.tolist(),
            "depth": depth,
            "visible": False,
            "reason": "BEHIND_CAMERA"
        }

    fovy = np.deg2rad(model.cam_fovy[cid])

    fy = HEIGHT / (2.0 * np.tan(fovy / 2.0))
    fx = fy

    cx = WIDTH / 2.0
    cy = HEIGHT / 2.0

    u = fx * p_cam[0] / depth + cx
    v = cy - fy * p_cam[1] / depth

    visible = (
        0 <= u < WIDTH and
        0 <= v < HEIGHT
    )

    return {
        "camera_xyz": p_cam.tolist(),
        "depth": depth,
        "pixel": [float(u), float(v)],
        "inside_image": bool(visible),
        "focal_length_pixels": [float(fx), float(fy)]
    }

print("\n===== OBJECT CAMERA PROJECTION =====")

projection_results = {}

for camera in CAMERAS:

    result = project(camera, OBJECT)

    projection_results[camera] = result

    print("\n", camera)
    print(json.dumps(result, indent=2))

print("\n===== JOINT CAMERA PROJECTION =====")

joint_projection = {}

for joint_name, info in joint_results.items():

    pos = np.asarray(info["world_position"])

    joint_projection[joint_name] = {}

    for camera in CAMERAS:

        result = project(camera, pos)

        joint_projection[joint_name][camera] = result

        print(
            joint_name,
            camera,
            result.get("pixel"),
            "VISIBLE:",
            result.get("inside_image", False)
        )

# 4. Save report
report = {
    "stage": "B407.12.47.3",
    "scene": str(SCENE),
    "joints": joint_results,
    "bodies": bodies,
    "object_world_position": OBJECT.tolist(),
    "object_projection": projection_results,
    "joint_projection": joint_projection,
    "simulation_stepped": False,
    "action_executed": False,
    "hardware_connected": False,
    "torque_enabled": False,
    "status": "PASS"
}

path = OUT / "B407_12_47_3_REPORT.json"

path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nREPORT:", path)
print("SIMULATION_STEPPED: FALSE")
print("HARDWARE_CONNECTED: FALSE")
print("TORQUE_ENABLE: FALSE")
print("ACTION_EXECUTED: FALSE")
print("========== B407.12.47.3 COMPLETE ==========")
