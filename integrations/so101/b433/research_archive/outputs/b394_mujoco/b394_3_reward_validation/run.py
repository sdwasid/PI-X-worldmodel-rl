import os
import sys
import json
from pathlib import Path

import numpy as np

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ENV_DIR = Path(
    "outputs/b394_mujoco/b394_2_rl_env"
).resolve()

sys.path.insert(0, str(ENV_DIR))

from mujoco_residual_env import SO101MuJoCoResidualEnv

OUT = Path(
    "outputs/b394_mujoco/b394_3_reward_validation"
)
OUT.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(39431)

strategies = [
    "ZERO",
    "RANDOM_SMALL",
    "RANDOM_LARGE",
    "CONSTANT_POSITIVE",
    "CONSTANT_NEGATIVE",
]

results = []

for strategy in strategies:

    env = SO101MuJoCoResidualEnv()

    obs, _ = env.reset(seed=42)

    rewards = []
    dual_count = 0
    table_free_count = 0
    unexpected_count = 0
    max_object_dz = -float("inf")
    max_clearance = -float("inf")

    last_info = None

    for step in range(1400):

        if strategy == "ZERO":
            action = np.zeros(6, dtype=np.float32)

        elif strategy == "RANDOM_SMALL":
            action = rng.uniform(
                -0.2, 0.2, size=6
            ).astype(np.float32)

        elif strategy == "RANDOM_LARGE":
            action = rng.uniform(
                -1.0, 1.0, size=6
            ).astype(np.float32)

        elif strategy == "CONSTANT_POSITIVE":
            action = np.ones(6, dtype=np.float32)

        else:
            action = -np.ones(6, dtype=np.float32)

        obs, reward, terminated, truncated, info = (
            env.step(action)
        )

        rewards.append(float(reward))

        dual_count += int(info["dual_contact"])
        table_free_count += int(info["table_free"])
        unexpected_count += int(
            info["unexpected_contacts"] > 0
        )

        max_object_dz = max(
            max_object_dz,
            info["object_dz_mm"]
        )

        max_clearance = max(
            max_clearance,
            info["clearance_mm"]
        )

        last_info = info

        if terminated or truncated:
            break

    assert last_info is not None

    steps = len(rewards)

    result = {
        "strategy": strategy,
        "steps": steps,
        "total_reward": float(sum(rewards)),
        "final_object_dz_mm": float(
            last_info["object_dz_mm"]
        ),
        "max_object_dz_mm": float(max_object_dz),
        "final_clearance_mm": float(
            last_info["clearance_mm"]
        ),
        "max_clearance_mm": float(max_clearance),
        "dual_contact_ratio": dual_count / steps,
        "table_free_ratio": table_free_count / steps,
        "unexpected_contact_frames": unexpected_count,
        "final_dual_contact": bool(
            last_info["dual_contact"]
        ),
        "final_table_free": bool(
            last_info["table_free"]
        ),
    }

    results.append(result)

    env.close()

    print(
        strategy,
        "REWARD=", round(result["total_reward"], 4),
        "FINAL_DZ=", round(result["final_object_dz_mm"], 4),
        "FINAL_CLEARANCE=", round(
            result["final_clearance_mm"], 4
        ),
        "DUAL_RATIO=", round(
            result["dual_contact_ratio"], 4
        ),
        "UNEXPECTED_FRAMES=",
        result["unexpected_contact_frames"],
        flush=True,
    )

zero = next(
    r for r in results
    if r["strategy"] == "ZERO"
)

for r in results:
    r["reward_delta_vs_zero"] = (
        r["total_reward"] - zero["total_reward"]
    )

report = {
    "stage": "B394.3.1",
    "strategies": results,
    "zero_baseline_reward": zero["total_reward"],
    "reward_discrimination_verified": False,
    "ppo_training_started": False,
    "active_scale": 0.0,
    "hardware_connected": False,
    "torque_enable": False,
}

path = OUT / "B394_3_1_RESULTS.json"

path.write_text(
    json.dumps(report, indent=2)
)

print("\n" + "=" * 70)
print("B394.3.1 REWARD VALIDATION SUMMARY")
print("=" * 70)

for r in results:
    print(
        r["strategy"],
        "REWARD_DELTA=",
        round(r["reward_delta_vs_zero"], 4),
        "FINAL_DZ_MM=",
        round(r["final_object_dz_mm"], 4),
        "FINAL_CLEARANCE_MM=",
        round(r["final_clearance_mm"], 4),
    )

print("\nREWARD_DISCRIMINATION_VERIFIED: False")
print("PPO_TRAINING_STARTED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", path)
print("B394.3.1 COMPLETE")
