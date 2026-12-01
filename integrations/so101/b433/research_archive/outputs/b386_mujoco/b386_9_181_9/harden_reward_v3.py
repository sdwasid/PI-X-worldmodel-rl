import os
import ast
import json
import hashlib
import importlib.util
import sys
from pathlib import Path

import numpy as np
import mujoco

ROOT = Path("outputs/b386_mujoco")
OUT = ROOT / "b386_9_181_9"

SOURCE = ROOT / "b386_9_181_3/reward_v3.py"
SAFE = OUT / "reward_v3_safe.py"

SCENE = (
    ROOT / "b386_9_84/scene_v15_shifted_wall"
    / "scene_b386_act70_visual_v15_shifted_wall.xml"
)

EXPECTED_HASH = (
    "903ed4f6790f89b13e3f127903adfe311"
    "fd0a3c33e78c03794eea28c797df772"
)

assert os.environ.get("ACTIVE_SCALE") == "0.0"
assert mujoco.__version__ == "3.12.0"
assert hashlib.sha256(SCENE.read_bytes()).hexdigest() == EXPECTED_HASH

for key in (
    "SO101_HARDWARE_CONNECT_APPROVED",
    "SO101_HARDWARE_SETUP_APPROVED",
    "SO101_HARDWARE_TORQUE_APPROVED",
    "SO101_HARDWARE_APPROVED",
):
    assert not os.environ.get(key), key

original = SOURCE.read_text(encoding="utf-8")

old = (
    "            and object_supported\n"
    "            and gripper_released\n"
    "            and not dual_contact\n"
)

new = (
    "            and object_supported\n"
    "            and gripper_released\n"
    "            and not dual_contact\n"
    "            and collision is False\n"
)

assert original.count(old) == 1, "UNEXPECTED_REWARD_V3_SOURCE"

patched = original.replace(old, new, 1)
ast.parse(patched)

SAFE.write_text(patched, encoding="utf-8")

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

Reward = load("reward_v3_safe_181_9", SAFE).SO101RewardV3

INITIAL = np.array([0.2728, 0.1656, 0.0525])
TARGET = np.array([0.32, 0.15, 0.0525])
GRIPPER = np.array([0.32, 0.15, 0.15])
ZERO = np.zeros(6)

def run_step(
    reward,
    xyz,
    dual,
    support,
    collision,
    released,
):
    return reward.step(
        object_xyz=xyz,
        gripper_xyz=GRIPPER,
        dual_contact=dual,
        object_supported=support,
        object_speed_mps=0.0,
        collision=collision,
        residual_action=ZERO,
        gripper_released=released,
    )

def prepare():
    reward = Reward(INITIAL, TARGET)

    # 模拟：夹持事件。
    r = run_step(
        reward, INITIAL,
        True, False, False, False
    )
    assert not r["success"]

    # 模拟：物体被抬升 30 mm。
    lifted = INITIAL.copy()
    lifted[2] += 0.03

    r = run_step(
        reward, lifted,
        True, False, False, False
    )

    assert reward.had_grasp
    assert reward.had_lift
    assert not r["success"]

    # 模拟：夹持状态下移动至目标上方。
    transported = TARGET.copy()
    transported[2] += 0.03

    r = run_step(
        reward, transported,
        True, False, False, False
    )
    assert not r["success"]

    return reward

print("========== B386.9.181.9 ==========")
print("MUJOCO:", mujoco.__version__)
print("SCENE_HASH: PASS")
print("SOURCE_UNCHANGED:", SOURCE)
print("SAFE_COPY:", SAFE)

# 测试 1：持续无碰撞，才能完成稳定放置。
reward = prepare()
stable_frames = reward.cfg.stable_frames

for i in range(stable_frames):
    result = run_step(
        reward, TARGET,
        False, True, False, True
    )

assert result["success"]
assert result["done"]
print("TEST_1_ALL_SAFE_STABLE_FRAMES: PASS")

# 测试 2：稳定窗口第一帧发生碰撞，
# 剩余帧即使无碰撞，也不能提前成功。
reward = prepare()

for i in range(stable_frames):
    collision = (i == 0)

    result = run_step(
        reward, TARGET,
        False, True, collision, True
    )

assert not result["success"]
assert not result["done"]
assert result["stable_count"] == stable_frames - 1

print("TEST_2_COLLISION_RESETS_STABILITY: PASS")

# 随后再获得一帧安全观测，才达到完整稳定窗口。
result = run_step(
    reward, TARGET,
    False, True, False, True
)

assert result["success"]
print("TEST_3_RECOVERY_AFTER_SAFE_WINDOW: PASS")

# 测试 4：未知碰撞状态不能累计安全稳定帧。
reward = prepare()

for i in range(stable_frames + 2):
    result = run_step(
        reward, TARGET,
        False, True, None, True
    )

assert not result["success"]
assert result["stable_count"] == 0
assert not result["complete_reward_available"]

print("TEST_4_UNKNOWN_COLLISION_FAIL_CLOSED: PASS")

# 测试 5：仅有支撑而没有夹持和抬升历史，
# 不能将初始静止状态误判为成功。
reward = Reward(INITIAL, TARGET)

for i in range(stable_frames + 2):
    result = run_step(
        reward, TARGET,
        False, True, False, True
    )

assert not result["success"]
assert not reward.had_grasp
assert not reward.had_lift

print("TEST_5_NO_GRASP_NO_SUCCESS: PASS")

assert SOURCE.read_text(encoding="utf-8") == original
assert hashlib.sha256(SCENE.read_bytes()).hexdigest() == EXPECTED_HASH

report = {
    "stage": "B386.9.181.9",
    "mujoco_version": mujoco.__version__,
    "scene_sha256": EXPECTED_HASH,
    "stable_frames": stable_frames,
    "tests_passed": 5,
    "tests_total": 5,
    "safe_reward_source": str(SAFE),
    "original_reward_modified": False,
    "original_scene_modified": False,
    "tests_use_synthetic_state_sequences": True,
    "dynamic_success_verified": False,
    "full_collision_safety_verified": False,
    "ppo_training_ready": False,
    "active_scale": 0.0,
}

path = OUT / "reward_v3_safety_regression.json"

path.write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("\n========== FINAL VERDICT ==========")
print("REWARD_V3_SAFETY_TESTS: 5/5 PASS")
print("ORIGINAL_REWARD_MODIFIED: NO")
print("ORIGINAL_SCENE_MODIFIED: NO")
print("DYNAMIC_TASK_SUCCESS_VERIFIED: NO")
print("PPO_TRAINING_READY: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")
print("REPORT:", path)
print("B386_9_181_9_COMPLETE")
