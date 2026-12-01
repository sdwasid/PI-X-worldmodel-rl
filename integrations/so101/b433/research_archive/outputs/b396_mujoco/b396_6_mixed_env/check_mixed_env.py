import json
import os
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np

ROOT = Path.cwd()
OUT = ROOT / "outputs/b396_mujoco/b396_6_mixed_env"

assert os.environ.get("ACTIVE_SCALE") == "0.0"

sys.path.insert(
    0,
    str(ROOT / "outputs/b395_mujoco/b395_2_random_reset"),
)

from randomized_env import RandomizedSO101Env


class MixedPositionEnv(gym.Wrapper):

    def __init__(self, env):
        super().__init__(env)
        self.reset_count = 0
        self.history = []

    def reset(self, *, seed=None, options=None):

        # 训练与测试均使用独立随机数生成器。
        rng = np.random.default_rng(seed)

        group = (
            "original"
            if self.reset_count % 2 == 0
            else "hard"
        )

        self.reset_count += 1

        if group == "original":
            x_range = (-5.0, 5.0)
            y_range = (-5.0, 5.0)
        else:
            x_range = (10.0, 15.0)
            y_range = (0.0, 0.0)

        # 在指定分布内采样；不绕过原环境的安全初始化。
        accepted = False

        for attempt in range(100):

            x = float(rng.uniform(*x_range))
            y = float(rng.uniform(*y_range))

            try:
                obs, info = self.env.reset(
                    seed=seed,
                    options={"xy_mm": [x, y]},
                )

                accepted = True
                break

            except RuntimeError as exc:
                if "NO_SAFE_INITIAL_POSITION" not in str(exc):
                    raise

        if not accepted:
            raise RuntimeError(
                f"MIXED_RESET_FAILED: {group}"
            )

        actual_x = float(info["dx_mm"])
        actual_y = float(info["dy_mm"])

        assert x_range[0] <= actual_x <= x_range[1]
        assert y_range[0] <= actual_y <= y_range[1]

        info = dict(info)
        info["sampling_group"] = group

        self.history.append({
            "index": self.reset_count,
            "group": group,
            "x_mm": actual_x,
            "y_mm": actual_y,
            "attempts": attempt + 1,
        })

        return obs, info


print("========== B396.6 MIXED ENV PREFLIGHT ==========")

config_path = ROOT / (
    "outputs/b396_mujoco/"
    "b396_5_dataset/B396_5_CONFIG.json"
)

config = json.loads(
    config_path.read_text(encoding="utf-8")
)

assert config["training_distribution"]["proposed_sampling_ratio"] == {
    "original": 0.5,
    "hard": 0.5,
}

base_env = RandomizedSO101Env()

env = MixedPositionEnv(base_env)

results = []

try:
    for i in range(100):

        obs, info = env.reset(
            seed=10000 + i,
        )

        assert np.isfinite(obs).all()

        results.append({
            "group": info["sampling_group"],
            "dx_mm": float(info["dx_mm"]),
            "dy_mm": float(info["dy_mm"]),
        })

        if (i + 1) % 20 == 0:
            print(
                f"RESET_PROGRESS: {i + 1}/100"
            )

finally:
    env.close()

original = sum(
    r["group"] == "original"
    for r in results
)

hard = sum(
    r["group"] == "hard"
    for r in results
)

assert original == 50
assert hard == 50

summary = {
    "experiment": "B396.6",
    "total_resets": len(results),
    "original_resets": original,
    "hard_resets": hard,
    "results": results,
    "training_started": False,
    "hardware_connected": False,
    "torque_enable": False,
    "active_scale": 0.0,
}

OUT.mkdir(parents=True, exist_ok=True)

path = OUT / "B396_6_RESULTS.json"

path.write_text(
    json.dumps(
        summary,
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)

print()
print("========== B396.6 SUMMARY ==========")
print("TOTAL_RESETS:", len(results))
print("ORIGINAL_RESETS:", original)
print("HARD_RESETS:", hard)
print("SAMPLING_RATIO: 50/50")
print("OBSERVATION_FINITE: PASS")
print("RESULT_FILE:", path)
print("ACTIVE_SCALE:", os.environ["ACTIVE_SCALE"])
print("TRAINING_STARTED: False")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("B396.6 PREFLIGHT PASS")
