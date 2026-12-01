import os
import csv
import json
from pathlib import Path
from collections import defaultdict

import numpy as np

assert os.environ.get("ACTIVE_SCALE") == "0.0"

for key in (
    "SO101_HARDWARE_CONNECT_APPROVED",
    "SO101_HARDWARE_SETUP_APPROVED",
    "SO101_HARDWARE_TORQUE_APPROVED",
    "SO101_HARDWARE_APPROVED",
):
    assert not os.environ.get(key), key

ROOT = Path("outputs/b386_mujoco")

V2_FILE = ROOT / "b386_9_94/reward_v2_comparison.json"
COLLISION_FILE = ROOT / "b386_9_95/collision_contacts.csv"
COLLISION_REPORT = (
    ROOT / "b386_9_95/collision_observer_report.json"
)

OUT = ROOT / "b386_9_96"
OUT.mkdir(parents=True, exist_ok=True)

assert V2_FILE.is_file()
assert COLLISION_FILE.is_file()
assert COLLISION_REPORT.is_file()

# V3实验权重：
# 物体-侧壁持续碰撞占比的最大扣分为0.4。
# 机器人-容器持续碰撞占比的最大扣分为0.8。
# 不包含物理成功奖励。
WEIGHT_OBJECT_WALL = 0.4
WEIGHT_ROBOT_BIN = 0.8

v2 = json.loads(
    V2_FILE.read_text(encoding="utf-8")
)

collision_summary = json.loads(
    COLLISION_REPORT.read_text(encoding="utf-8")
)

n_steps = int(collision_summary["physics_steps"])

assert n_steps == 2494, n_steps

# 将每个MuJoCo物理步的重复接触点去重。
# 同一类别在同一个物理步只计一次。
step_categories = defaultdict(set)

with COLLISION_FILE.open(
    newline="",
    encoding="utf-8"
) as f:

    for row in csv.DictReader(f):
        step = int(row["physics_step"])
        category = row["category"]
        penetration = float(row["penetration_mm"])

        assert 1 <= step <= n_steps
        assert category in (
            "SUPPORT",
            "OBJECT_WALL",
            "ROBOT_BIN",
        )
        assert np.isfinite(penetration)
        assert penetration >= 0

        step_categories[step].add(category)

def collision_penalty(categories, total_steps):
    """
    离线轨迹级碰撞惩罚。

    通过物理步占比归一化，避免高频物理步
    使惩罚随仿真子步数直接增长。

    注意：这不是最终PPO单步奖励接口。
    """

    if total_steps <= 0:
        raise ValueError("Invalid total_steps")

    object_wall_steps = sum(
        "OBJECT_WALL" in c
        for c in categories.values()
    )

    robot_bin_steps = sum(
        "ROBOT_BIN" in c
        for c in categories.values()
    )

    object_wall_ratio = (
        object_wall_steps / total_steps
    )

    robot_bin_ratio = (
        robot_bin_steps / total_steps
    )

    object_wall_penalty = (
        -WEIGHT_OBJECT_WALL * object_wall_ratio
    )

    robot_bin_penalty = (
        -WEIGHT_ROBOT_BIN * robot_bin_ratio
    )

    return {
        "object_wall_steps": object_wall_steps,
        "robot_bin_steps": robot_bin_steps,
        "object_wall_ratio": object_wall_ratio,
        "robot_bin_ratio": robot_bin_ratio,
        "object_wall_penalty": object_wall_penalty,
        "robot_bin_penalty": robot_bin_penalty,
        "total_collision_penalty": (
            object_wall_penalty
            + robot_bin_penalty
        ),
    }

def run_tests():
    # 1. 无碰撞，惩罚为零。
    r = collision_penalty({}, 10)
    assert r["total_collision_penalty"] == 0

    # 2. 正常支撑接触不惩罚。
    r = collision_penalty(
        {1: {"SUPPORT"}, 2: {"SUPPORT"}},
        10,
    )
    assert r["total_collision_penalty"] == 0

    # 3. 物体侧壁接触产生负奖励。
    r = collision_penalty(
        {1: {"OBJECT_WALL"}},
        10,
    )
    assert np.isclose(
        r["object_wall_penalty"], -0.04
    )

    # 4. 机器人容器接触产生负奖励。
    r = collision_penalty(
        {1: {"ROBOT_BIN"}},
        10,
    )
    assert np.isclose(
        r["robot_bin_penalty"], -0.08
    )

    # 5. 同一物理步两个类别可以分别计入。
    r = collision_penalty(
        {1: {"OBJECT_WALL", "ROBOT_BIN"}},
        10,
    )
    assert np.isclose(
        r["total_collision_penalty"], -0.12
    )

    # 6. 相同接触比例下，物理步数改变，
    # 惩罚总量应当不变。
    a = collision_penalty(
        {1: {"OBJECT_WALL"}},
        10,
    )

    b = collision_penalty(
        {1: {"OBJECT_WALL"}, 2: {"OBJECT_WALL"}},
        20,
    )

    assert np.isclose(
        a["total_collision_penalty"],
        b["total_collision_penalty"],
    )

    # 7. 全程同时接触的惩罚上限。
    all_contacts = {
        i: {"OBJECT_WALL", "ROBOT_BIN"}
        for i in range(1, 101)
    }

    r = collision_penalty(all_contacts, 100)

    assert np.isclose(
        r["total_collision_penalty"], -1.2
    )

    # 8. 非法物理步数必须拒绝。
    try:
        collision_penalty({}, 0)
        raise AssertionError("Invalid step count accepted")
    except ValueError:
        pass

    print("REWARD_V3_UNIT_TESTS: 8/8 PASS")

run_tests()

print("\n========== B386.9.96 COLLISION REWARD ==========")

collision = collision_penalty(
    step_categories,
    n_steps,
)

# 与B386.9.95已生成的汇总数据交叉验证。
expected = collision_summary[
    "category_contact_steps"
]

assert (
    collision["object_wall_steps"]
    == expected["OBJECT_WALL"]
)

assert (
    collision["robot_bin_steps"]
    == expected["ROBOT_BIN"]
)

print("PHYSICS_STEPS:", n_steps)

for key, value in collision.items():
    print(
        key.upper(), ":",
        round(value, 6)
        if isinstance(value, float)
        else value
    )

print("\n========== B386.9.96 REWARD V3 ==========")

# 只对拥有真实碰撞日志的V15计算V3。
# V12/V13没有同等接口的碰撞记录，
# 不做虚假的完整奖励比较。
v15 = v2["results"]["V15"]

grasp_reward = float(v15["grasp_reward"])
lift_reward = float(v15["lift_reward"])
transport_reward = float(v15["transport_reward"])

known_reward = (
    grasp_reward
    + lift_reward
    + transport_reward
)

collision_cost = collision[
    "total_collision_penalty"
]

diagnostic_total = (
    known_reward
    + collision_cost
)

print("MODEL: V15")
print("GRASP_REWARD:", round(grasp_reward, 6))
print("LIFT_REWARD:", round(lift_reward, 6))
print("TRANSPORT_REWARD:", round(transport_reward, 6))
print("KNOWN_POSITIVE_REWARD:", round(known_reward, 6))

print(
    "OBJECT_WALL_PENALTY:",
    round(collision["object_wall_penalty"], 6)
)

print(
    "ROBOT_BIN_PENALTY:",
    round(collision["robot_bin_penalty"], 6)
)

print(
    "TOTAL_COLLISION_PENALTY:",
    round(collision_cost, 6)
)

print(
    "V3_DIAGNOSTIC_TOTAL:",
    round(diagnostic_total, 6)
)

print("PHYSICAL_SUCCESS_REWARD: 0.0")
print("PHYSICAL_SUCCESS_VERIFIED: False")

# 检查碰撞惩罚与已知正奖励的相对尺度。
penalty_ratio = (
    abs(collision_cost)
    / max(known_reward, 1e-9)
)

print(
    "COLLISION_TO_POSITIVE_REWARD_RATIO:",
    round(penalty_ratio, 6)
)

# 不将轨迹级汇总自动解释为训练效果。
report = {
    "stage": "B386.9.96",
    "model": "V15",
    "reward_version": "V3_offline_diagnostic",
    "physics_steps": n_steps,
    "grasp_reward": grasp_reward,
    "lift_reward": lift_reward,
    "transport_reward": transport_reward,
    "collision": collision,
    "collision_to_positive_reward_ratio": penalty_ratio,
    "diagnostic_total": diagnostic_total,
    "physical_success_reward": 0.0,
    "physical_success_verified": False,
    "includes_warmup_physics_steps": True,
    "per_policy_step_reward_verified": False,
    "collision_penalty_calibration_final": False,
    "full_robot_safety_collision_model": False,
    "training_ready": False,
    "ppo_training": False,
    "real_robot_connection": False,
    "active_scale": 0.0,
}

path = OUT / "reward_v3_diagnostic.json"

path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8",
)

print("\n========== FINAL VERDICT ==========")
print("REWARD_V3_OFFLINE_IMPLEMENTED: YES")
print("REWARD_V3_UNIT_TESTS: PASS")
print("REAL_COLLISION_DATA_USED: YES")
print("SUPPORT_CONTACT_PENALIZED: NO")
print("COLLISION_PENALTY_NORMALIZED: YES")
print("FULL_PHYSICAL_SUCCESS_VERIFIED: NO")
print("PER_POLICY_STEP_REWARD_READY: NO")
print("PPO_TRAINING_READY: NO")

print("\n========== SAFETY ==========")
print("XML_MODIFIED: NO")
print("PHYSICS_REPLAY: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("PPO_TRAINING: NO")
print("ACTIVE_SCALE: 0.0")
print("REPORT:", path)
print("B386_9_96_COMPLETE")
