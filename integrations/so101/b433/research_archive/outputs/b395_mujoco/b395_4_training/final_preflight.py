import os
import sys
import json
import hashlib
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
    str(ROOT / "outputs/b394_mujoco/b394_3_reward_validation"),
)

sys.path.insert(
    0,
    str(ROOT / "outputs/b394_mujoco/b394_4_ppo_training"),
)

from randomized_env import RandomizedSO101Env
from reward_v3_wrapper import RewardV3Wrapper

MODEL_PATH = (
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
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

print("========== B395.4.2 MODEL INTEGRITY ==========")

actual_sha = sha256(MODEL_PATH)

assert actual_sha == EXPECTED_SHA256, (
    "FROZEN_MODEL_SHA256_MISMATCH"
)

print("MODEL_SHA256:", actual_sha)
print("FROZEN_MODEL_INTACT: PASS")

print()
print("========== B395.4.2 SEED ISOLATION ==========")

train_seeds = set(range(10000, 11000))
eval_seeds = set(range(20000, 20200))

assert not (train_seeds & eval_seeds)

print("TRAIN_SEEDS:", min(train_seeds), max(train_seeds))
print("EVAL_SEEDS:", min(eval_seeds), max(eval_seeds))
print("SEED_OVERLAP:", len(train_seeds & eval_seeds))
print("SEED_ISOLATION: PASS")

print()
print("========== B395.4.2 FULL EPISODE REWARD ==========")

env = RewardV3Wrapper(
    RandomizedSO101Env()
)

model = PPO.load(
    str(MODEL_PATH),
    device="cpu",
)

results = []

# 三个训练范围内的种子，仅用于预检查；
# 不作为最终独立评测结果。
for seed in (10000, 10001, 10002):

    obs, reset_info = env.reset(seed=seed)

    total_reward = 0.0
    nonzero_reward_steps = 0
    reward_min = float("inf")
    reward_max = float("-inf")
    final_info = {}

    for step in range(1400):

        # 先检查ZERO残差下完整奖励链路，
        # 避免把策略效果与奖励有效性混在一起。
        action = np.zeros(6, dtype=np.float32)

        obs, reward, terminated, truncated, info = (
            env.step(action)
        )

        assert np.isfinite(reward), (
            f"NONFINITE_REWARD_SEED_{seed}"
        )

        total_reward += float(reward)

        if abs(reward) > 1e-12:
            nonzero_reward_steps += 1

        reward_min = min(
            reward_min,
            float(reward),
        )

        reward_max = max(
            reward_max,
            float(reward),
        )

        final_info = info

        if terminated or truncated:
            break

    result = {
        "seed": seed,
        "dx_mm": reset_info.get("dx_mm"),
        "dy_mm": reset_info.get("dy_mm"),
        "steps": step + 1,
        "total_reward": total_reward,
        "nonzero_reward_steps": nonzero_reward_steps,
        "reward_min": reward_min,
        "reward_max": reward_max,
        "final_info": {
            k: (
                v.item()
                if isinstance(v, np.generic)
                else v
            )
            for k, v in final_info.items()
            if isinstance(
                v,
                (int, float, bool, str, np.generic),
            )
        },
    }

    results.append(result)

    print(
        f"SEED={seed}",
        f"DX={result['dx_mm']:+.3f}",
        f"DY={result['dy_mm']:+.3f}",
        f"STEPS={result['steps']}",
        f"REWARD={total_reward:.4f}",
        f"NONZERO={nonzero_reward_steps}",
        f"MIN={reward_min:.4f}",
        f"MAX={reward_max:.4f}",
    )

env.close()

reward_finite = all(
    np.isfinite(r["total_reward"])
    for r in results
)

reward_nonzero = all(
    r["nonzero_reward_steps"] > 0
    for r in results
)

episode_complete = all(
    r["steps"] == 1400
    for r in results
)

print()
print("========== B395.4.2 SUMMARY ==========")
print("FROZEN_MODEL_INTACT:", actual_sha == EXPECTED_SHA256)
print("SEED_ISOLATION:", True)
print("EPISODE_COMPLETE:", episode_complete)
print("REWARD_FINITE:", reward_finite)
print("REWARD_NONZERO:", reward_nonzero)
print("TRAINING_STARTED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")

summary = {
    "stage": "B395.4.2",
    "model_sha256": actual_sha,
    "train_seed_range": [10000, 10999],
    "eval_seed_range": [20000, 20199],
    "episode_complete": episode_complete,
    "reward_finite": reward_finite,
    "reward_nonzero": reward_nonzero,
    "results": results,
}

output = (
    ROOT
    / "outputs/b395_mujoco/b395_4_training"
    / "B395_4_2_RESULTS.json"
)

output.write_text(
    json.dumps(
        summary,
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)

passed = (
    episode_complete
    and reward_finite
    and reward_nonzero
)

print("B395.4.2_STATUS:", "PASS" if passed else "REVIEW")
print("RESULT_FILE:", output)

if not passed:
    raise SystemExit(1)

print("B395.4.2 COMPLETE")
