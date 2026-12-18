import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

ROOT = Path.cwd()
OUT = ROOT / "outputs/b396_mujoco/b396_14_trajectory"

assert os.environ.get("ACTIVE_SCALE") == "0.0"

for p in [
    "outputs/b395_mujoco/b395_2_random_reset",
    "outputs/b394_mujoco/b394_3_reward_validation",
    "outputs/b394_mujoco/b394_4_ppo_training",
]:
    sys.path.insert(0, str(ROOT / p))

from randomized_env import RandomizedSO101Env
from reward_v3_wrapper import RewardV3Wrapper


MODELS = {
    "B394": (
        ROOT / "outputs/b394_mujoco/b394_4_ppo_training/B394_4_1_PPO.zip",
        "2ceb3176d93e739e5d993b95780b10c270b798e202d75aba8fb9d8b7eae38e84",
        1.0,
    ),
    "B396": (
        ROOT / "outputs/b396_mujoco/b396_9_training/B396_9_MIXED_PPO.zip",
        "baacf130576b521b217ee6e43cfe6e318c918cde83ddb6711aadc3b833f5a7f7",
        0.60,
    ),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


for name, (path, expected, _) in MODELS.items():
    assert path.is_file(), f"{name}_MODEL_MISSING"
    assert sha256(path) == expected, f"{name}_HASH_MISMATCH"


def scalar(value):
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float, np.number)):
        return float(value)
    return None


def run_episode(name, model, scale, x, seed):
    env = RewardV3Wrapper(RandomizedSO101Env())

    rows = []
    total_reward = 0.0

    try:
        obs, _ = env.reset(
            seed=seed,
            options={"xy_mm": [float(x), 0.0]},
        )

        for step in range(1400):
            action, _ = model.predict(
                obs,
                deterministic=True,
            )

            action = (
                np.asarray(action, dtype=np.float32)
                * scale
            )

            obs, reward, terminated, truncated, info = env.step(action)

            assert np.isfinite(obs).all()
            assert np.isfinite(reward)

            total_reward += float(reward)

            # 只记录环境实际提供的数据。
            # 不将最终累计最大值误认为每一步瞬时滑移。
            fields = {
                key: scalar(value)
                for key, value in info.items()
                if scalar(value) is not None
            }

            rows.append({
                "step": step + 1,
                "reward": float(reward),
                "info": fields,
            })

            if terminated or truncated:
                break

        final = rows[-1]["info"]

        result = {
            "model": name,
            "x_mm": x,
            "seed": seed,
            "scale": scale,
            "steps": len(rows),
            "total_reward": total_reward,
            "success": final.get("episode_screen_pass"),
            "hold_ratio": final.get("hold_success_ratio"),
            "max_slip_mm": final.get("max_slip_mm"),
            "max_rotation_deg": final.get("max_rotation_deg"),
            "collision_frames": final.get("collision_frames"),
            "rows": rows,
        }

        return result

    finally:
        env.close()


positions = [
    (13.25, 40003),
    (14.25, 40004),
]

results = []

print("========== B396.14 TRAJECTORY DIAGNOSIS ==========", flush=True)

for name, (path, expected, scale) in MODELS.items():

    model = PPO.load(str(path), device="cpu")

    for x, seed in positions:

        result = run_episode(
            name,
            model,
            scale,
            x,
            seed,
        )

        results.append(result)

        print(
            f"MODEL={name} "
            f"X={x:+.2f}mm "
            f"STEPS={result['steps']} "
            f"SUCCESS={result['success']} "
            f"HOLD={result['hold_ratio']} "
            f"MAX_SLIP={result['max_slip_mm']} "
            f"REWARD={result['total_reward']:.4f}",
            flush=True,
        )

# 核验冻结模型未变化。
for name, (path, expected, _) in MODELS.items():
    assert sha256(path) == expected, f"{name}_MODEL_CHANGED"

OUT.mkdir(parents=True, exist_ok=True)

path = OUT / "B396_14_TRAJECTORIES.json"

path.write_text(
    json.dumps(
        {
            "experiment": "B396.14",
            "results": results,
            "model_hashes_verified": True,
            "active_scale": 0.0,
            "training_started": False,
        },
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)

print()
print("========== B396.14 SUMMARY ==========")
print("TRAJECTORIES:", len(results))
print("TOTAL_FRAMES:", sum(r["steps"] for r in results))
print("MODEL_HASHES_VERIFIED: True")
print("RESULT_FILE:", path)
print("ACTIVE_SCALE:", os.environ["ACTIVE_SCALE"])
print("TRAINING_STARTED: False")
print("B396.14 DIAGNOSIS COMPLETE")
