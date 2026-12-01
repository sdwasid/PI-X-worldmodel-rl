import os
import json
import sys
import numpy as np
import mujoco

from pathlib import Path

assert os.environ.get("ACTIVE_SCALE") == "0.0"

for key in (
    "SO101_HARDWARE_CONNECT_APPROVED",
    "SO101_HARDWARE_SETUP_APPROVED",
    "SO101_HARDWARE_TORQUE_APPROVED",
    "SO101_HARDWARE_APPROVED",
):
    assert not os.environ.get(key), key

ROOT = Path("outputs/b386_mujoco")
OUT = ROOT / "b386_9_116"
OUT.mkdir(parents=True, exist_ok=True)

SCENE = ROOT / (
    "b386_9_84/scene_v15_shifted_wall/"
    "scene_b386_act70_visual_v15_shifted_wall.xml"
)

SOURCE = ROOT / "b386_9_107/act_dispatch_gate_report.json"

sys.path.insert(0, str(ROOT / "b386_9_100"))

from action_converter import SO101ACTActionConverter, NAMES

model = mujoco.MjModel.from_xml_path(str(SCENE))
original = mujoco.MjData(model)
shadow = mujoco.MjData(model)

converter = SO101ACTActionConverter(model)

source = json.loads(SOURCE.read_text())
record = next(
    r for r in source["records"]
    if r["sample_index"] == 0
)
assert record["status"] == "ACCEPTED"

action = np.asarray(record["predicted_action"], dtype=float)
target = converter.convert_strict(action)

spec = mujoco.mjtState.mjSTATE_INTEGRATION
size = mujoco.mj_stateSize(model, spec)

mujoco.mj_resetData(model, original)
mujoco.mj_forward(model, original)

state = np.empty(size)
mujoco.mj_getState(model, original, state, spec)
mujoco.mj_setState(model, shadow, state, spec)
mujoco.mj_forward(model, shadow)

joint_ids = [
    mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, name
    )
    for name in NAMES
]

qids = np.array([
    model.jnt_qposadr[j] for j in joint_ids
])

dids = np.array([
    model.jnt_dofadr[j] for j in joint_ids[:5]
])

arm_aids = converter.actuator_ids[:5]
gripper_aid = converter.actuator_ids[5]

MAX_MOVEMENT_DEG = 2.0
MAX_VELOCITY_RAD_S = 3.0
PREDICTION_STEPS = 7

initial_q = shadow.qpos[qids].copy()
initial_arm = shadow.qpos[qids[:5]].copy()

held_gripper = float(shadow.ctrl[gripper_aid])

delta = np.clip(
    target[:5] - initial_arm,
    -np.deg2rad(MAX_MOVEMENT_DEG),
    np.deg2rad(MAX_MOVEMENT_DEG),
)

limited_target = initial_arm + delta

full_target = np.concatenate([
    limited_target,
    [held_gripper],
])

assert converter.check_limits(full_target).all()

shadow.ctrl[arm_aids] = limited_target
shadow.ctrl[gripper_aid] = held_gripper

records = []
stop_reason = None

print("========== B386.9.116 SHADOW PREDICTION ==========")
print("PREDICTION_STEPS:", PREDICTION_STEPS)
print("MAX_MOVEMENT_DEG:", MAX_MOVEMENT_DEG)
print("MAX_VELOCITY_RAD_S:", MAX_VELOCITY_RAD_S)

for step in range(PREDICTION_STEPS):

    mujoco.mj_step(model, shadow)

    displacement = np.rad2deg(
        shadow.qpos[qids[:5]] - initial_arm
    )
    velocity = shadow.qvel[dids].copy()

    if not np.isfinite(displacement).all():
        stop_reason = "NONFINITE_DISPLACEMENT"
    elif not np.isfinite(velocity).all():
        stop_reason = "NONFINITE_VELOCITY"
    elif np.any(np.abs(displacement) > MAX_MOVEMENT_DEG):
        stop_reason = "MOVEMENT_LIMIT"
    elif np.any(np.abs(velocity) > MAX_VELOCITY_RAD_S):
        stop_reason = "VELOCITY_LIMIT"

    item = {
        "step": step + 1,
        "time": float(shadow.time),
        "displacement_deg": displacement.tolist(),
        "velocity_rad_s": velocity.tolist(),
        "guard": stop_reason,
    }

    records.append(item)

    print(
        f"STEP={step+1}",
        "MAX_DELTA_DEG=",
        round(float(np.max(np.abs(displacement))), 6),
        "MAX_VELOCITY=",
        round(float(np.max(np.abs(velocity))), 6),
        "GUARD=",
        stop_reason or "PASS",
    )

    if stop_reason:
        break

# 原始状态完整性检查
# 比较完整的 MuJoCo integration state。
# 不假定初始执行器控制值一定为零。
original_state_after = np.empty(
    size, dtype=np.float64
)

mujoco.mj_getState(
    model,
    original,
    original_state_after,
    spec,
)

original_unchanged = bool(
    np.array_equal(
        original_state_after,
        state,
    )
)

print(
    "ORIGINAL_INITIAL_CTRL:",
    original.ctrl.tolist(),
)
print(
    "ORIGINAL_INTEGRATION_STATE_UNCHANGED:",
    original_unchanged,
)


# 最终结果
accepted = stop_reason is None

report = {
    "stage": "B386.9.116",
    "prediction_steps": len(records),
    "stop_reason": stop_reason,
    "shadow_prediction_accepted": accepted,
    "original_state_unchanged": bool(original_unchanged),
    "movement_limit_deg": MAX_MOVEMENT_DEG,
    "velocity_limit_rad_s": MAX_VELOCITY_RAD_S,
    "records": records,
    "physical_execution_authorized": False,
    "ppo_training": False,
    "real_robot_connection": False,
    "torque_enable": False,
    "active_scale": 0.0,
}

(OUT / "shadow_predictive_gate.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8",
)

assert original_unchanged

print("\n========== FINAL VERDICT ==========")
print("SHADOW_PREDICTION:", "PASS" if accepted else "REJECTED")
print("ORIGINAL_STATE_UNCHANGED: PASS")
print("PHYSICAL_EXECUTION_AUTHORIZED: NO")
print("PPO_TRAINING: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")
print("REPORT:", OUT / "shadow_predictive_gate.json")
print("B386_9_116_COMPLETE")
