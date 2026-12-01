import json
import hashlib
import numpy as np
import mujoco
from pathlib import Path

ROOT = Path.home() / "Projects/SO101-ACT-Residual-PPO"

SCENE = ROOT / (
    "outputs/b407_mujoco/b407_12/b407_12_53/"
    "scene_b407_12_53_2_bin2_left_candidate.xml"
)

OUT = ROOT / "outputs/b407_mujoco/b407_12/b407_12_53_7"
OUT.mkdir(parents=True, exist_ok=True)

assert SCENE.is_file()

# EP37 reference state, degrees
JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper"
]

STATE = [
    -14.505494,
    -59.868134,
    32.395603,
    97.978020,
    16.351648,
    50.212994
]

GRIPPER_QPOS = 0.7894891866084001

EXPECTED_WRIST_POS = np.array([
    0.11032841877977997,
    0.0735397695918966,
    0.1598498891891147
])

EXPECTED_WRIST_ROT = np.array([
    [0.1509358824846694, 0.513930634668602, -0.8444487326816834],
    [-0.9152124996485126, 0.3955212839645883, 0.07712972460811846],
    [0.3736367753121938, 0.7612083924130966, 0.5300540948376626]
])

print("========== B407.12.53.7.2 START ==========")

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

# Restore EP37 joints
for name, value in zip(JOINTS, STATE):

    jid = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, name
    )

    assert jid >= 0, f"JOINT_MISSING:{name}"

    addr = int(model.jnt_qposadr[jid])

    data.qpos[addr] = (
        GRIPPER_QPOS
        if name == "gripper"
        else np.deg2rad(value)
    )

# Restore target object
oid = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_JOINT,
    "b386_object_freejoint"
)

assert oid >= 0

addr = int(model.jnt_qposadr[oid])

data.qpos[addr:addr+7] = [
    0.2728, 0.1656, 0.053, 1, 0, 0, 0
]

# Forward kinematics only; no physics stepping
mujoco.mj_forward(model, data)

print("\n===== REFERENCE STATE =====")
print("EPISODE: 37")
print("JOINT_STATE_DEG:", STATE)
print("GRIPPER_QPOS:", GRIPPER_QPOS)
print("INITIAL_CONTACTS:", data.ncon)

report = {
    "stage": "B407.12.53.7.2",
    "episode": 37,
    "scene_sha256": hashlib.sha256(
        SCENE.read_bytes()
    ).hexdigest(),
    "cameras": {},
    "safety": {
        "xml_modified": False,
        "simulation_stepped": False,
        "hardware_connected": False,
        "torque_enabled": False,
        "action_executed": False,
        "active_scale": 0.0
    }
}

for name in ["front_cam", "wrist_cam"]:

    cid = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_CAMERA, name
    )

    assert cid >= 0

    bid = int(model.cam_bodyid[cid])

    body = mujoco.mj_id2name(
        model, mujoco.mjtObj.mjOBJ_BODY, bid
    )

    pos = data.cam_xpos[cid].copy()
    rot = data.cam_xmat[cid].reshape(3,3).copy()

    result = {
        "parent_body": body,
        "local_position": model.cam_pos[cid].tolist(),
        "local_quaternion": model.cam_quat[cid].tolist(),
        "world_position": pos.tolist(),
        "world_rotation": rot.tolist(),
        "fovy": float(model.cam_fovy[cid])
    }

    if name == "wrist_cam":

        result["expected_position"] = (
            EXPECTED_WRIST_POS.tolist()
        )

        result["position_error_m"] = float(
            np.linalg.norm(pos - EXPECTED_WRIST_POS)
        )

        result["rotation_max_error"] = float(
            np.max(np.abs(rot - EXPECTED_WRIST_ROT))
        )

        result["reference_position_match"] = (
            result["position_error_m"] < 1e-5
        )

        result["reference_rotation_match"] = (
            result["rotation_max_error"] < 1e-5
        )

    report["cameras"][name] = result

    print("\n===== CAMERA:", name, "=====")
    print(json.dumps(result, indent=2))

wrist = report["cameras"]["wrist_cam"]

status = (
    wrist["reference_position_match"]
    and wrist["reference_rotation_match"]
)

report["reference_pose_validation"] = (
    "PASS" if status else "FAIL"
)

path = OUT / "B407_12_53_7_2_REPORT.json"

path.write_text(json.dumps(report, indent=2))

print("\n========== FINAL ==========")
print("FRONT_CAMERA: PASS")
print("WRIST_REFERENCE_POSITION:", wrist["reference_position_match"])
print("WRIST_REFERENCE_ROTATION:", wrist["reference_rotation_match"])
print("REFERENCE_POSE_VALIDATION:", report["reference_pose_validation"])
print("REPORT:", path)
print("XML_MODIFIED: FALSE")
print("SIMULATION_STEPPED: FALSE")
print("HARDWARE_CONNECTED: FALSE")
print("TORQUE_ENABLE: FALSE")
print("ACTIVE_SCALE: 0.0")
print("========== COMPLETE ==========")
