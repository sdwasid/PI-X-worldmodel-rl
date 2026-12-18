import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

ROOT = Path.cwd()
OUT = ROOT / "outputs/b396_mujoco/b396_10_evaluation"

assert os.environ.get("ACTIVE_SCALE") == "0.0"

for relative in [
    "outputs/b395_mujoco/b395_2_random_reset",
    "outputs/b394_mujoco/b394_3_reward_validation",
    "outputs/b394_mujoco/b394_4_ppo_training",
]:
    sys.path.insert(0, str(ROOT / relative))

from randomized_env import RandomizedSO101Env
from reward_v3_wrapper import RewardV3Wrapper


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


paths = {
    "B394": ROOT / (
        "outputs/b394_mujoco/b394_4_ppo_training/"
        "B394_4_1_PPO.zip"
    ),
    "B395": ROOT / (
        "outputs/b395_mujoco/b395_4_training/"
        "B395_4_3_RANDOM_PPO.zip"
    ),
    "B396": ROOT / (
        "outputs/b396_mujoco/b396_9_training/"
        "B396_9_MIXED_PPO.zip"
    ),
}

expected = {
    "B394": "2ceb3176d93e739e5d993b95780b10c270b798e202d75aba8fb9d8b7eae38e84",
    "B395": "4130c7b7d799b98c056711cd835a49077a6b4c53c6a2acf7f354a1bbc17610c7",
    "B396": "baacf130576b521b217ee6e43cfe6e318c918cde83ddb6711aadc3b833f5a7f7",
}

for name, path in paths.items():
    assert path.is_file(), f"{name}_MISSING"
    assert sha256(path) == expected[name], f"{name}_HASH_MISMATCH"

config = json.loads(
    (
        ROOT /
        "outputs/b396_mujoco/b396_5_dataset/B396_5_CONFIG.json"
    ).read_text(encoding="utf-8")
)

positions = config["heldout_positions_mm"]

assert len(positions) == 5

# 本轮只读取预先冻结的位置，不修改评测集。
policies = [
    ("ZERO", None, 0.0),
    ("B394", "B394", 1.0),
    ("B395_S060", "B395", 0.60),
    ("B396_S100", "B396", 1.0),
    ("B396_S060", "B396", 0.60),
]

models = {
    name: PPO.load(str(path), device="cpu")
    for name, path in paths.items()
}

for model in models.values():
    assert model.observation_space.shape == (18,)
    assert model.action_space.shape == (6,)

result_file = OUT / "B396_10_RESULTS.json"
assert not result_file.exists(), "RESULT_ALREADY_EXISTS"

records = []

print("========== B396.10 HELDOUT EVALUATION ==========", flush=True)

for policy_name, model_name, scale in policies:

    for index, (x, y) in enumerate(positions):

        env = RewardV3Wrapper(RandomizedSO101Env())

        try:
            obs, reset_info = env.reset(
                seed=40000 + index,
                options={
                    "xy_mm": [float(x), float(y)]
                },
            )

            total_reward = 0.0
            final_info = {}
            done = False

            for step in range(1400):

                if model_name is None:
                    action = np.zeros(6, dtype=np.float32)
                else:
                    action, _ = models[model_name].predict(
                        obs,
                        deterministic=True,
                    )
                    action = (
                        np.asarray(action, dtype=np.float32)
                        * scale
                    )

                obs, reward, terminated, truncated, info = (
                    env.step(action)
                )

                assert np.isfinite(obs).all()
                assert np.isfinite(reward)

                total_reward += float(reward)
                final_info = dict(info)

                if terminated or truncated:
                    done = True
                    break

            # 不猜测成功标志：只读取环境实际返回的字段。
            success_keys = [
                "episode_screen_pass",
                "screen_pass",
                "success",
                "is_success",
            ]

            success_key = next(
                (
                    key for key in success_keys
                    if key in final_info
                ),
                None,
            )

            success = (
                bool(final_info[success_key])
                if success_key is not None
                else None
            )

            record = {
                "policy": policy_name,
                "x_mm": float(x),
                "y_mm": float(y),
                "scale": scale,
                "seed": 40000 + index,
                "steps": step + 1,
                "done": bool(done),
                "total_reward": total_reward,
                "success_key": success_key,
                "success": success,
                "final_info": {
                    str(k): (
                        v.item()
                        if isinstance(v, np.generic)
                        else v
                    )
                    for k, v in final_info.items()
                    if isinstance(
                        v,
                        (str, bool, int, float, np.generic)
                    )
                },
            }

            records.append(record)

            print(
                f"{policy_name} "
                f"X={x:+.2f}mm "
                f"REWARD={total_reward:.3f} "
                f"SUCCESS={success} "
                f"KEY={success_key}",
                flush=True,
            )

        finally:
            env.close()

# 再次核验模型文件未被修改。
for name, path in paths.items():
    assert sha256(path) == expected[name], (
        f"{name}_MODEL_CHANGED"
    )

summary = {}

for policy_name, _, _ in policies:

    subset = [
        r for r in records
        if r["policy"] == policy_name
    ]

    known = [
        r["success"]
        for r in subset
        if r["success"] is not None
    ]

    summary[policy_name] = {
        "episodes": len(subset),
        "mean_reward": float(np.mean([
            r["total_reward"] for r in subset
        ])),
        "success_count": (
            int(sum(known))
            if len(known) == len(subset)
            else None
        ),
        "success_field_available": (
            len(known) == len(subset)
        ),
    }

output = {
    "experiment": "B396.10",
    "positions": positions,
    "summary": summary,
    "records": records,
    "model_hashes_verified": True,
    "active_scale": 0.0,
}

OUT.mkdir(parents=True, exist_ok=True)

result_file.write_text(
    json.dumps(output, indent=2, ensure_ascii=False),
    encoding="utf-8",
)

print()
print("========== B396.10 SUMMARY ==========")

for name, metrics in summary.items():
    print(
        name,
        "EPISODES:", metrics["episodes"],
        "SUCCESS:", metrics["success_count"],
        "MEAN_REWARD:",
        round(metrics["mean_reward"], 4),
    )

print("MODEL_HASHES_VERIFIED: True")
print("ACTIVE_SCALE:", os.environ["ACTIVE_SCALE"])
print("TRAINING_STARTED: False")
print("RESULT_FILE:", result_file)
print("B396.10 EVALUATION COMPLETE")
