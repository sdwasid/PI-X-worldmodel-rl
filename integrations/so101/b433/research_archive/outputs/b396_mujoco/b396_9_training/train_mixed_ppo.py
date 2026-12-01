import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

ROOT = Path.cwd()
OUT = ROOT / "outputs/b396_mujoco/b396_9_training"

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


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


BASE_MODEL = (
    ROOT /
    "outputs/b394_mujoco/b394_4_ppo_training/"
    "B394_4_1_PPO.zip"
)

B395_MODEL = (
    ROOT /
    "outputs/b395_mujoco/b395_4_training/"
    "B395_4_3_RANDOM_PPO.zip"
)

EXPECTED = {
    "B394": "2ceb3176d93e739e5d993b95780b10c270b798e202d75aba8fb9d8b7eae38e84",
    "B395": "4130c7b7d799b98c056711cd835a49077a6b4c53c6a2acf7f354a1bbc17610c7",
}

assert sha256(BASE_MODEL) == EXPECTED["B394"]
assert sha256(B395_MODEL) == EXPECTED["B395"]

OUT.mkdir(parents=True, exist_ok=True)

MODEL_OUT = OUT / "B396_9_MIXED_PPO.zip"
METRICS_OUT = OUT / "B396_9_RESULTS.json"

# 防止覆盖已经完成的训练结果。
assert not MODEL_OUT.exists(), "OUTPUT_MODEL_ALREADY_EXISTS"
assert not METRICS_OUT.exists(), "OUTPUT_METRICS_ALREADY_EXISTS"

print("========== B396.9 MIXED PPO TRAINING ==========", flush=True)

base = RandomizedSO101Env()
reward_env = RewardV3Wrapper(base)
mixed = MixedTrainingEnv(reward_env)
env = Monitor(mixed)

try:
    model = PPO.load(
        str(BASE_MODEL),
        env=env,
        device="cpu",
    )

    assert model.observation_space.shape == (18,)
    assert model.action_space.shape == (6,)

    print("BASE_MODEL: B394", flush=True)
    print("TRAINING_STEPS: 8192", flush=True)
    print("SAMPLING: ORIGINAL/HARD ALTERNATING", flush=True)
    print("ACTIVE_SCALE:", os.environ["ACTIVE_SCALE"], flush=True)
    print("HARDWARE_CONNECTED: False", flush=True)
    print("TORQUE_ENABLE: False", flush=True)

    # 固定训练随机种子，便于复现。
    model.set_random_seed(10000)

    model.learn(
        total_timesteps=8192,
        reset_num_timesteps=True,
        progress_bar=False,
    )

    history = mixed.history

    original = sum(
        item["group"] == "original"
        for item in history
    )
    hard = sum(
        item["group"] == "hard"
        for item in history
    )

    total = len(history)

    assert total > 0
    assert abs(original - hard) <= 1

    assert sha256(BASE_MODEL) == EXPECTED["B394"]
    assert sha256(B395_MODEL) == EXPECTED["B395"]

    # 模型保存前再次确认目标文件不存在。
    assert not MODEL_OUT.exists()

    model.save(str(MODEL_OUT))

    assert MODEL_OUT.exists()

    metrics = {
        "experiment": "B396.9",
        "base_model": "B394",
        "training_steps_requested": 8192,
        "training_steps_actual": int(model.num_timesteps),
        "total_resets": total,
        "original_resets": original,
        "hard_resets": hard,
        "reset_history": history,
        "new_model_sha256": sha256(MODEL_OUT),
        "base_model_intact": (
            sha256(BASE_MODEL) == EXPECTED["B394"]
        ),
        "b395_model_intact": (
            sha256(B395_MODEL) == EXPECTED["B395"]
        ),
        "active_scale": 0.0,
        "hardware_connected": False,
        "torque_enable": False,
    }

    METRICS_OUT.write_text(
        json.dumps(
            metrics,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print()
    print("========== B396.9 SUMMARY ==========")
    print("TRAINING_STEPS:", model.num_timesteps)
    print("TOTAL_RESETS:", total)
    print("ORIGINAL_RESETS:", original)
    print("HARD_RESETS:", hard)
    print("SAMPLING_BALANCE: PASS")
    print("NEW_MODEL_SHA256:", metrics["new_model_sha256"])
    print("BASE_MODEL_INTACT:", metrics["base_model_intact"])
    print("B395_MODEL_INTACT:", metrics["b395_model_intact"])
    print("ACTIVE_SCALE:", os.environ["ACTIVE_SCALE"])
    print("HARDWARE_CONNECTED: False")
    print("TORQUE_ENABLE: False")
    print("B396.9 TRAINING COMPLETE")

finally:
    env.close()
