import os
import json
from pathlib import Path

import mujoco
import numpy as np

assert os.environ.get("ACTIVE_SCALE") == "0.0"
assert os.environ.get("SO101_HARDWARE_APPROVED") == "0"

ROOT = Path.cwd()

CONFIG = ROOT / (
    "outputs/b407_mujoco/b407_6/"
    "B407_6_SAFE_INIT.json"
)

PREDICTIONS = ROOT / (
    "outputs/b398_vla/b398_4_evaluation/"
    "B398_3_14_ACTIONS.npz"
)

ADAPTER = ROOT / (
    "outputs/b399_safety/b399_4/"
    "unified_action.py"
)

OUT = ROOT / (
    "outputs/b407_mujoco/b407_7/"
    "B407_7_REPORT.json"
)

assert CONFIG.is_file(), "SAFE_INIT_CONFIG_MISSING"
assert PREDICTIONS.is_file(), "VLA_PREDICTIONS_MISSING"
assert ADAPTER.is_file(), "SAFETY_ADAPTER_MISSING"

config = json.loads(CONFIG.read_text(encoding="utf-8"))

assert config["simulation_only"] is True
assert config["strict_collision_free"] is True
assert config["hardware_deployment_allowed"] is False

model = mujoco.MjModel.from_xml_path(config["scene"])
data = mujoco.MjData(model)

joint_names = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)

joint_ids = [
    mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        name,
    )
    for name in joint_names
]

assert all(j >= 0 for j in joint_ids)

qpos_addrs = [
    int(model.jnt_qposadr[j])
    for j in joint_ids
]

mujoco.mj_resetData(model, data)

data.qpos[qpos_addrs] = np.asarray(
    config["initial_joint_rad"],
    dtype=float,
)

object_joint = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_JOINT,
    "b386_object_freejoint",
)

assert object_joint >= 0

object_addr = int(model.jnt_qposadr[object_joint])

data.qpos[
    object_addr:object_addr + 7
] = np.asarray(
    config["initial_object_qpos"],
    dtype=float,
)

mujoco.mj_forward(model, data)

assert data.ncon == 0, (
    f"INITIAL_COLLISION_COUNT={data.ncon}"
)

with np.load(PREDICTIONS, allow_pickle=False) as f:
    assert "finetuned" in f.files
    actions = np.asarray(
        f["finetuned"],
        dtype=np.float64,
    )

assert actions.ndim == 3
assert actions.shape[2] == 6
assert np.isfinite(actions).all()

initial_state = np.asarray(
    config["initial_joint_deg"],
    dtype=float,
)

# 注意：这里仅检查数值一致性，不假定真实关节与仿真关节已物理标定。
max_step_deg = 5.0

results = []

print("========== B407.7 VLA ACTION SAFETY PREFLIGHT ==========")

for sample_id in range(actions.shape[0]):

    action = actions[sample_id, 0]

    joint_delta = np.abs(
        action[:5] - initial_state[:5]
    )

    gripper_in_range = bool(
        0.0 <= action[5] <= 100.0
    )

    actuator_valid = True
    bad_joints = []

    for j in range(5):

        aid = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_ACTUATOR,
            joint_names[j],
        )

        target = float(np.deg2rad(action[j]))

        lo, hi = model.actuator_ctrlrange[aid]

        if not lo <= target <= hi:
            actuator_valid = False
            bad_joints.append(joint_names[j])

    step_valid = bool(
        np.all(joint_delta <= max_step_deg)
    )

    accepted = bool(
        step_valid
        and actuator_valid
        and gripper_in_range
    )

    item = {
        "sample": sample_id,
        "accepted": accepted,
        "max_joint_delta_deg": float(
            np.max(joint_delta)
        ),
        "step_valid": step_valid,
        "actuator_valid": actuator_valid,
        "gripper_valid": gripper_in_range,
        "bad_joints": bad_joints,
    }

    results.append(item)

    print(
        f"SAMPLE={sample_id:02d}",
        f"ACCEPTED={accepted}",
        f"MAX_DELTA={item['max_joint_delta_deg']:.3f}",
        f"STEP={step_valid}",
        f"ACTUATOR={actuator_valid}",
        f"GRIPPER={gripper_in_range}",
    )

accepted_count = sum(
    r["accepted"]
    for r in results
)

report = {
    "stage": "B407.7",
    "samples": len(results),
    "accepted": accepted_count,
    "rejected": len(results) - accepted_count,
    "results": results,
    "initial_collision_free": True,
    "physical_mapping_verified": False,
    "adapter_file_present": True,
    "adapter_runtime_invoked": False,
    "simulation_stepped": False,
    "active_scale": 0.0,
    "hardware_deployment_allowed": False,
}

OUT.write_text(
    json.dumps(
        report,
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)

print()
print("========== B407.7 FINAL ==========")
print("INITIAL_COLLISION_FREE: True")
print("SAMPLES:", len(results))
print("ACCEPTED:", accepted_count)
print("REJECTED:", len(results) - accepted_count)
print("ADAPTER_RUNTIME_INVOKED: False")
print("PHYSICAL_MAPPING_VERIFIED: False")
print("SIMULATION_STEPPED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_DEPLOYMENT_ALLOWED: False")
print("REPORT:", OUT)
