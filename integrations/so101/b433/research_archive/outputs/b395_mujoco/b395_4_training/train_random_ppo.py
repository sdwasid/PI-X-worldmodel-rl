import os
import sys
import json
import hashlib
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path.cwd()
OUT = ROOT / "outputs/b395_mujoco/b395_4_training"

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

from randomized_env import RandomizedSO101Env
from reward_v3_wrapper import RewardV3Wrapper

BASE_MODEL = (
    ROOT
    / "outputs/b394_mujoco/b394_4_ppo_training"
    / "B394_4_1_PPO.zip"
)

EXPECTED_SHA256 = (
    "2ceb3176d93e739e5d993b95780b10"
    "c270b798e202d75aba8fb9d8b7eae38e84"
)

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

assert sha256(BASE_MODEL) == EXPECTED_SHA256

TRAIN_SEEDS = list(range(10000, 11000))
EVAL_SEEDS = set(range(20000, 20200))

assert not (set(TRAIN_SEEDS) & EVAL_SEEDS)

class SeedScheduledEnv(gym.Wrapper):

    def __init__(self, env):
        super().__init__(env)
        self.seed_cursor = 0
        self.seed_history = []

    def reset(self, *, seed=None, options=None):
        # 训练使用预先规定的种子集合。
        # 不允许外部随机种子覆盖训练调度。
        scheduled_seed = TRAIN_SEEDS[
            self.seed_cursor % len(TRAIN_SEEDS)
        ]

        self.seed_cursor += 1

        obs, info = self.env.reset(
            seed=scheduled_seed,
            options=options,
        )

        self.seed_history.append({
            "episode": self.seed_cursor,
            "seed": scheduled_seed,
            "dx_mm": info.get("dx_mm"),
            "dy_mm": info.get("dy_mm"),
            "attempts": info.get("attempts"),
        })

        return obs, info

base_env = RandomizedSO101Env()
reward_env = RewardV3Wrapper(base_env)
scheduled_env = SeedScheduledEnv(reward_env)

env = Monitor(scheduled_env)

model = PPO.load(
    str(BASE_MODEL),
    env=env,
    device="cpu",
)

assert model.observation_space.shape == (18,)
assert model.action_space.shape == (6,)

print("========== B395.4.3 TRAINING START ==========")
print("BASE_MODEL_SHA256:", sha256(BASE_MODEL))
print("TRAIN_SEED_RANGE:", TRAIN_SEEDS[0], TRAIN_SEEDS[-1])
print("EVAL_SEED_RANGE:", min(EVAL_SEEDS), max(EVAL_SEEDS))
print("TRAINING_STEPS:", 8192)
print("ACTIVE_SCALE:", os.environ["ACTIVE_SCALE"])
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")

model.learn(
    total_timesteps=8192,
    reset_num_timesteps=True,
    progress_bar=False,
)

MODEL_OUT = OUT / "B395_4_3_RANDOM_PPO"

model.save(str(MODEL_OUT))

MODEL_ZIP = MODEL_OUT.with_suffix(".zip")

assert MODEL_ZIP.exists()

assert sha256(BASE_MODEL) == EXPECTED_SHA256

seed_file = OUT / "B395_4_3_TRAIN_SEEDS.json"

seed_file.write_text(
    json.dumps(
        scheduled_env.seed_history,
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)

summary = {
    "stage": "B395.4.3",
    "base_model_sha256": EXPECTED_SHA256,
    "trained_model": str(MODEL_ZIP),
    "trained_model_sha256": sha256(MODEL_ZIP),
    "training_steps": 8192,
    "episodes_started": len(scheduled_env.seed_history),
    "train_seed_range": [10000, 10999],
    "eval_seed_range": [20000, 20199],
    "active_scale": 0.0,
    "hardware_connected": False,
}

summary_file = OUT / "B395_4_3_SUMMARY.json"

summary_file.write_text(
    json.dumps(
        summary,
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)

env.close()

print()
print("========== B395.4.3 SUMMARY ==========")
print("TRAINING_STEPS:", 8192)
print("EPISODES_STARTED:", len(scheduled_env.seed_history))
print("BASE_MODEL_INTACT:", sha256(BASE_MODEL) == EXPECTED_SHA256)
print("TRAINED_MODEL:", MODEL_ZIP)
print("TRAINED_MODEL_SHA256:", sha256(MODEL_ZIP))
print("SEED_LOG:", seed_file)
print("TRAINING_COMPLETE: True")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("B395.4.3 COMPLETE")
