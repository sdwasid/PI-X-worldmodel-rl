import os
import sys
import json
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path.cwd()

sys.path.insert(
    0,
    str(ROOT / "outputs/b395_mujoco/b395_2_random_reset"),
)

sys.path.insert(
    0,
    str(ROOT / "outputs/b394_mujoco/b394_4_ppo_training"),
)

sys.path.insert(
    0,
    str(ROOT / "outputs/b394_mujoco/b394_3_reward_validation"),
)

from randomized_env import RandomizedSO101Env
from reward_v3_wrapper import RewardV3Wrapper

model_path = (
    ROOT
    / "outputs/b394_mujoco/b394_4_ppo_training"
    / "B394_4_1_PPO.zip"
)

assert model_path.exists()

env = RewardV3Wrapper(
    RandomizedSO101Env()
)

model = PPO.load(
    str(model_path),
    device="cpu",
)

print("========== B395.4.1 MODEL CONTRACT ==========")

print("MODEL_OBS:", model.observation_space.shape)
print("ENV_OBS:", env.observation_space.shape)
print("MODEL_ACTION:", model.action_space.shape)
print("ENV_ACTION:", env.action_space.shape)

assert model.observation_space.shape == (18,)
assert env.observation_space.shape == (18,)

assert model.action_space.shape == (6,)
assert env.action_space.shape == (6,)

print("MODEL_ENV_CONTRACT: PASS")

print()
print("========== B395.4.1 REWARD RESET ==========")

results = []

for seed in (10000, 10001, 10002, 20000):

    obs, info = env.reset(seed=seed)

    assert obs.shape == (18,)
    assert np.isfinite(obs).all()

    action, _ = model.predict(
        obs,
        deterministic=True,
    )

    assert action.shape == (6,)
    assert np.isfinite(action).all()

    next_obs, reward, terminated, truncated, step_info = (
        env.step(np.zeros(6, dtype=np.float32))
    )

    assert next_obs.shape == (18,)
    assert np.isfinite(next_obs).all()
    assert np.isfinite(reward)

    results.append({
        "seed": seed,
        "dx_mm": info.get("dx_mm"),
        "dy_mm": info.get("dy_mm"),
        "reward": float(reward),
        "step_index": step_info.get("step_index"),
    })

    print(
        "SEED:", seed,
        "DX:", info.get("dx_mm"),
        "DY:", info.get("dy_mm"),
        "REWARD:", round(float(reward), 6),
        "PASS",
    )

env.close()

output = (
    ROOT
    / "outputs/b395_mujoco/b395_4_training"
    / "B395_4_1_PREFLIGHT.json"
)

output.write_text(
    json.dumps(
        {
            "model": str(model_path),
            "observation_dim": 18,
            "action_dim": 6,
            "training_seed_range": [10000, 10999],
            "evaluation_seed_range": [20000, 20199],
            "planned_training_steps": 8192,
            "results": results,
        },
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)

print()
print("========== B395.4.1 SUMMARY ==========")
print("MODEL_ENV_CONTRACT: PASS")
print("RANDOM_RESET_REWARD: PASS")
print("TRAINING_STARTED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("B395.4.1 COMPLETE")
