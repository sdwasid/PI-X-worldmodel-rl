import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path("outputs/b386_mujoco").resolve()
OUT = ROOT / "b386_9_98"

sys.path.insert(0, str(OUT))

from six_dim_adapter import SO101SixDimAdapter

assert os.environ.get("ACTIVE_SCALE") == "0.0"

SCENE = ROOT / (
    "b386_9_84/scene_v15_shifted_wall/"
    "scene_b386_act70_visual_v15_shifted_wall.xml"
)

assert SCENE.is_file()

print("========== B386.9.98 SIX-DIM ADAPTER ==========")

env = SO101SixDimAdapter(
    scene=SCENE,
    frame_skip=7,
    max_steps=10,
)

print("ACTION_DIM:", env.action_dim)
print("OBSERVATION_DIM:", env.observation_dim)
print("GRIPPER_ACTUATOR:", env.gripper_name)
print(
    "GRIPPER_CTRL_RANGE:",
    env.gripper_limits.tolist()
)

assert env.action_dim == 6
assert env.observation_dim == 8

print("SIX_DIM_INTERFACE: PASS")

obs, _ = env.reset()

assert obs.shape == (8,)
assert np.isfinite(obs).all()

print("RESET_INTERFACE: PASS")

# 非法输入必须在修改控制量之前被拒绝。
bad_actions = [
    np.zeros(5),
    np.zeros(7),
    np.array([np.nan, 0, 0, 0, 0, 0]),
    np.array([np.inf, 0, 0, 0, 0, 0]),
    np.ones(6) * 2,
]

for bad in bad_actions:
    try:
        env.step(bad, np.zeros(6))
    except ValueError:
        pass
    else:
        raise AssertionError("INVALID_BASE_ACCEPTED")

for bad in bad_actions:
    try:
        env.step(np.zeros(6), bad)
    except ValueError:
        pass
    else:
        raise AssertionError("INVALID_RESIDUAL_ACCEPTED")

assert env.env.steps == 0

print("INVALID_ACTION_REJECTION: PASS")

# 使用安全的归一化测试动作，并非 ACT 输出。
initial_gripper = float(
    env.env.data.ctrl[env.gripper_aid]
)

midpoint = float(np.mean(env.gripper_limits))

# 确保第六维动作朝控制范围内部移动。
direction = (
    1.0 if initial_gripper <= midpoint else -1.0
)

base = np.array(
    [0.2, -0.2, 0.1, 0.0, 0.0, direction],
    dtype=float,
)

residual_zero = np.zeros(6)
residual_candidate = np.array(
    [-0.6, 0.4, 0.2, 0.5, -0.3, -direction],
    dtype=float,
)

# 第一组：基础动作+零残差
obs_a, _ = env.reset()

next_a, reward_a, term_a, trunc_a, info_a = (
    env.step(base, residual_zero)
)

ctrl_a = env.env.data.ctrl.copy()

# 第二组：相同基础动作+非零候选残差
# ACTIVE_SCALE=0，输出必须完全一致。
obs_b, _ = env.reset()

next_b, reward_b, term_b, trunc_b, info_b = (
    env.step(base, residual_candidate)
)

ctrl_b = env.env.data.ctrl.copy()

assert np.array_equal(obs_a, obs_b)
assert np.array_equal(next_a, next_b)
assert np.array_equal(ctrl_a, ctrl_b)

assert reward_a == reward_b
assert term_a == term_b
assert trunc_a == trunc_b

assert np.allclose(
    info_b["action_adapter"]["final_action"],
    base,
)

print("ZERO_RESIDUAL_ACTIVATION: PASS")
print("NONZERO_CANDIDATE_IGNORED: PASS")
print("DETERMINISTIC_ACTION_DISPATCH: PASS")

# 检查夹爪执行器目标确实随第六维改变。
actual_gripper = float(
    ctrl_b[env.gripper_aid]
)

assert not np.isclose(
    actual_gripper,
    initial_gripper,
    atol=1e-9,
    rtol=0,
)

assert (
    env.gripper_limits[0]
    <= actual_gripper
    <= env.gripper_limits[1]
)

print("GRIPPER_CONTROL_CHANNEL: PASS")

# 测试多步MuJoCo动作
env.reset()

trace = []

for step in range(10):
    obs, reward, terminated, truncated, info = (
        env.step(
            np.zeros(6),
            residual_candidate,
        )
    )

    assert obs.shape == (8,)
    assert np.isfinite(obs).all()
    assert np.isfinite(reward)
    assert not terminated

    trace.append({
        "step": step + 1,
        "reward": reward,
        "truncated": truncated,
        "gripper_target": info[
            "action_adapter"
        ]["gripper_target"],
    })

assert trace[-1]["truncated"] is True

print("MULTISTEP_PHYSICS: PASS")
print("EPISODE_TRUNCATION: PASS")

# 不允许结束后继续写入控制量
before = env.env.data.ctrl.copy()

try:
    env.step(base, residual_zero)
except RuntimeError:
    pass
else:
    raise AssertionError("EPISODE_GUARD_FAILED")

assert np.array_equal(
    before,
    env.env.data.ctrl,
)

print("POST_EPISODE_ACTION_GUARD: PASS")

report = {
    "stage": "B386.9.98",
    "scene": str(SCENE),
    "action_dim": 6,
    "observation_dim": 8,
    "gripper_actuator": env.gripper_name,
    "gripper_ctrl_range": env.gripper_limits.tolist(),
    "active_scale": 0.0,
    "zero_residual_activation_pass": True,
    "nonzero_candidate_ignored": True,
    "gripper_control_channel_pass": True,
    "trace": trace,
    "act_model_inference_connected": False,
    "true_act_action_space_validated": False,
    "observation_contract_2054_ready": False,
    "physical_success_verified": False,
    "ppo_training_ready": False,
    "ppo_training": False,
    "real_robot_connection": False,
}

path = OUT / "six_dim_adapter_report.json"

path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8",
)

print("\n========== FINAL VERDICT ==========")
print("SIX_DIM_ACTION_INTERFACE: PASS")
print("GRIPPER_CONTROL_CHANNEL: PASS")
print("ZERO_RESIDUAL_ACTIVATION: PASS")
print("ACT_MODEL_INFERENCE_CONNECTED: NO")
print("TRUE_ACT_ACTION_SPACE_VALIDATED: NO")
print("OBSERVATION_2054_READY: NO")
print("PHYSICAL_SUCCESS_VERIFIED: NO")
print("PPO_TRAINING_READY: NO")
print("PPO_TRAINING: NO")

print("\n========== SAFETY ==========")
print("ORIGINAL_XML_MODIFIED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")
print("REPORT:", path)
print("B386_9_98_COMPLETE")
