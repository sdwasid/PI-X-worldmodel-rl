import os
import sys
import json
import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import mujoco

ROOT = Path("outputs/b386_mujoco")
OUT = ROOT / "b386_9_181_13"

SCENE = (
    ROOT / "b386_9_84/scene_v15_shifted_wall"
    / "scene_b386_act70_visual_v15_shifted_wall.xml"
)

REWARD_FILE = ROOT / "b386_9_181_9/reward_v3_safe.py"

BASELINE_FILE = (
    ROOT / "b386_9_181_12/task_initialization_report.json"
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
    assert not os.getenv(key), key

assert BASELINE_FILE.is_file()
baseline = json.loads(BASELINE_FILE.read_text())

assert baseline["scene_sha256"] == EXPECTED_HASH
assert baseline["initial_support"]["bin1"] is True
assert baseline["initial_support"]["bin2"] is False

source = np.asarray(
    baseline["settled_initial_object_xyz"],
    dtype=float
)

target = np.asarray(
    baseline["target_xyz"],
    dtype=float
)

assert np.isfinite(source).all()
assert np.isfinite(target).all()
assert abs(np.linalg.norm(source[:2] - target[:2]) - 0.15) < 1e-6

spec = importlib.util.spec_from_file_location(
    "reward_v3_safe_stage_18113",
    REWARD_FILE
)

module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)

RewardV3 = module.SO101RewardV3

zero = np.zeros(6)

def evaluate(
    reward,
    xyz,
    *,
    dual=False,
    supported=False,
    released=False,
    collision=False,
    speed=0.0,
):
    result = reward.step(
        object_xyz=np.asarray(xyz, dtype=float),
        gripper_xyz=np.asarray(xyz, dtype=float)
        + np.array([0.0, 0.0, 0.08]),
        dual_contact=bool(dual),
        object_supported=bool(supported),
        object_speed_mps=float(speed),
        collision=collision,
        residual_action=zero,
        gripper_released=bool(released),
    )

    assert np.isfinite(result["known_reward"])
    return result

def has_bonus(result, component):
    return result["components"][component] > 0

def prepare_lifted():
    reward = RewardV3(source, target)

    # 合成抓取状态。
    grasp = evaluate(
        reward, source,
        dual=True,
        supported=False,
    )
    assert has_bonus(grasp, "grasp")

    # 合成抬升状态：增加 30 mm。
    lifted = source.copy()
    lifted[2] += 0.03

    lift = evaluate(
        reward, lifted,
        dual=True,
        supported=False,
    )
    assert has_bonus(lift, "lift")

    return reward, grasp, lift, lifted

print("========== B386.9.181.13 ==========")
print("MUJOCO:", mujoco.__version__)
print("SCENE_HASH: PASS")
print("TASK: Bin1_to_Bin2")
print("SOURCE:", source.tolist())
print("TARGET:", target.tolist())
print(
    "DISTANCE_MM:",
    round(np.linalg.norm(source[:2] - target[:2]) * 1000, 3)
)

results = {}

# TEST 1：抓取奖励仅出现一次。
reward = RewardV3(source, target)

grasp1 = evaluate(reward, source, dual=True)
grasp2 = evaluate(reward, source, dual=True)

assert has_bonus(grasp1, "grasp")
assert not has_bonus(grasp2, "grasp")

results["grasp_once"] = "PASS"
print("TEST_01_GRASP_ONCE: PASS")

# TEST 2：低于阈值不触发抬升。
reward = RewardV3(source, target)
evaluate(reward, source, dual=True)

low_lift = source.copy()
low_lift[2] += 0.01

r = evaluate(reward, low_lift, dual=True)

assert not has_bonus(r, "lift")
assert not reward.had_lift

results["lift_below_threshold"] = "PASS"
print("TEST_02_LIFT_BELOW_THRESHOLD: PASS")

# TEST 3：抬升30mm只奖励一次。
reward, grasp, lift, lifted = prepare_lifted()

again = evaluate(reward, lifted, dual=True)

assert not has_bonus(again, "lift")

results["lift_once"] = "PASS"
print("TEST_03_LIFT_ONCE: PASS")

# TEST 4：真实150mm任务距离下，
# 合成逐步移动状态应提供正向搬运奖励。
reward, _, _, _ = prepare_lifted()

transport_rewards = []

for fraction in (0.25, 0.50, 0.75, 1.0):
    xyz = source.copy()
    xyz[:2] = (
        source[:2]
        + fraction * (target[:2] - source[:2])
    )
    xyz[2] += 0.03

    r = evaluate(
        reward, xyz,
        dual=True,
        supported=False,
    )

    transport_rewards.append(
        r["components"]["transport"]
    )

assert all(x > 0 for x in transport_rewards)

results["transport_progress"] = "PASS"
print("TEST_04_TRANSPORT_PROGRESS: PASS")
print("TRANSPORT_REWARDS:", transport_rewards)

# TEST 5：物体放在Bin2但没有抓取历史，
# 不得判定任务成功。
reward = RewardV3(source, target)

for _ in range(reward.cfg.stable_frames + 2):
    r = evaluate(
        reward, target,
        supported=True,
        released=True,
        collision=False,
    )

assert not r["success"]
assert not reward.had_grasp
assert not reward.had_lift

results["no_grasp_no_success"] = "PASS"
print("TEST_05_NO_GRASP_NO_SUCCESS: PASS")

# TEST 6：已抓取并抬升，
# 但未释放时不能成功。
reward, _, _, _ = prepare_lifted()

for _ in range(reward.cfg.stable_frames + 2):
    r = evaluate(
        reward, target,
        supported=True,
        released=False,
        collision=False,
    )

assert not r["success"]

results["no_release_no_success"] = "PASS"
print("TEST_06_NO_RELEASE_NO_SUCCESS: PASS")

# TEST 7：只有错误支撑（例如Bin1），
# 不允许标记成功。
# 这里 object_supported=False 表示没有Bin2支撑。
reward, _, _, _ = prepare_lifted()

for _ in range(reward.cfg.stable_frames + 2):
    r = evaluate(
        reward, target,
        supported=False,
        released=True,
        collision=False,
    )

assert not r["success"]

results["wrong_support_no_success"] = "PASS"
print("TEST_07_WRONG_SUPPORT_NO_SUCCESS: PASS")

# TEST 8：碰撞状态未知时禁止成功。
reward, _, _, _ = prepare_lifted()

for _ in range(reward.cfg.stable_frames + 2):
    r = evaluate(
        reward, target,
        supported=True,
        released=True,
        collision=None,
    )

assert not r["success"]
assert r["stable_count"] == 0

results["unknown_collision_blocked"] = "PASS"
print("TEST_08_UNKNOWN_COLLISION_BLOCKED: PASS")

# TEST 9：速度过快时禁止放置成功。
reward, _, _, _ = prepare_lifted()

for _ in range(reward.cfg.stable_frames + 2):
    r = evaluate(
        reward, target,
        supported=True,
        released=True,
        collision=False,
        speed=0.10,
    )

assert not r["success"]

results["unstable_speed_blocked"] = "PASS"
print("TEST_09_UNSTABLE_SPEED_BLOCKED: PASS")

# TEST 10：合成完整安全序列。
reward, _, _, _ = prepare_lifted()

stable = []

for _ in range(reward.cfg.stable_frames):
    r = evaluate(
        reward, target,
        supported=True,
        released=True,
        collision=False,
        speed=0.0,
    )
    stable.append(r["stable_count"])

assert r["success"]
assert r["done"]
assert has_bonus(r, "success")

results["synthetic_complete_sequence"] = "PASS"
print("TEST_10_SYNTHETIC_COMPLETE_SEQUENCE: PASS")
print("STABLE_COUNTS:", stable)

assert hashlib.sha256(SCENE.read_bytes()).hexdigest() == EXPECTED_HASH

report = {
    "stage": "B386.9.181.13",
    "scene_sha256": EXPECTED_HASH,
    "mujoco_version": mujoco.__version__,
    "task": "Bin1_to_Bin2",
    "source_xyz": source.tolist(),
    "target_xyz": target.tolist(),
    "source_target_distance_mm": float(
        np.linalg.norm(source[:2] - target[:2]) * 1000
    ),
    "tests": results,
    "tests_passed": len(results),
    "tests_total": 10,
    "transport_rewards": transport_rewards,
    "stable_frames": reward.cfg.stable_frames,
    "synthetic_sequences_only": True,
    "physical_grasp_verified": False,
    "physical_place_verified": False,
    "collision_safety_verified": False,
    "ppo_training_ready": False,
    "original_xml_modified": False,
    "original_reward_modified": False,
    "real_robot_connection": False,
    "torque_enable": False,
    "active_scale": 0.0,
}

path = OUT / "reward_stage_validation.json"

path.write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("\n========== FINAL VERDICT ==========")
print(
    "REWARD_STAGE_TESTS:",
    f"{len(results)}/10 PASS"
)
print("SYNTHETIC_REWARD_LOGIC: VERIFIED")
print("MUJOCO_PHYSICAL_GRASP: NOT_VERIFIED")
print("MUJOCO_PHYSICAL_PLACE: NOT_VERIFIED")
print("FULL_COLLISION_SAFETY: NOT_VERIFIED")
print("PPO_TRAINING_READY: NO")
print("ORIGINAL_XML_MODIFIED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")
print("REPORT:", path)
print("B386_9_181_13_COMPLETE")
