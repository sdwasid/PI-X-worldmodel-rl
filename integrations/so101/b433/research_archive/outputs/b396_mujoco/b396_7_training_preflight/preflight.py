import os
import sys
from pathlib import Path

import numpy as np
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

ROOT = Path.cwd()

assert os.environ.get("ACTIVE_SCALE") == "0.0"

sys.path.insert(
    0,
    str(ROOT / "outputs/b395_mujoco/b395_2_random_reset"),
)

sys.path.insert(
    0,
    str(ROOT / "outputs/b394_mujoco/b394_3_reward_validation"),
)

sys.path.insert(
    0,
    str(ROOT / "outputs/b394_mujoco/b394_4_ppo_training"),
)

sys.path.insert(
    0,
    str(ROOT / "outputs/b396_mujoco/b396_7_training_preflight"),
)

from randomized_env import RandomizedSO101Env
from reward_v3_wrapper import RewardV3Wrapper
from mixed_training_env import MixedTrainingEnv


print("========== B396.7 TRAINING PREFLIGHT ==========")

base = RandomizedSO101Env()
reward = RewardV3Wrapper(base)
mixed = MixedTrainingEnv(reward)

# Monitor包装，匹配PPO训练入口。
monitored = Monitor(mixed)

vec = DummyVecEnv([lambda: monitored])

try:
    vec.seed(10000)

    obs = vec.reset()

    assert obs.shape == (1, 18)
    assert np.isfinite(obs).all()

    # 不调用vec.step()，避免执行任何仿真控制动作。
    # 这里只验证VecEnv的首次初始化和包装器重复reset。

    for i in range(100):
        obs, info = monitored.reset(
            seed=10000 + i,
        )

        assert obs.shape == (18,)
        assert np.isfinite(obs).all()

    original = sum(
        item["group"] == "original"
        for item in mixed.history
    )

    hard = sum(
        item["group"] == "hard"
        for item in mixed.history
    )

    total = len(mixed.history)

    assert total == 101
    assert abs(original - hard) <= 1

    print("TOTAL_RESETS:", total)
    print("ORIGINAL_RESETS:", original)
    print("HARD_RESETS:", hard)
    print("OBSERVATION_FINITE: PASS")
    print("REWARD_V3_WRAPPER: PASS")
    print("DUMMY_VEC_ENV: PASS")

finally:
    vec.close()

print("ACTIVE_SCALE:", os.environ["ACTIVE_SCALE"])
print("TRAINING_STARTED: False")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("B396.7 PREFLIGHT PASS")
