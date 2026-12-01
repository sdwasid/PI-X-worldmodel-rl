import os
import sys
import json
from pathlib import Path

import numpy as np

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path.cwd()

ENV_DIR = (
    ROOT /
    "outputs/b394_mujoco/b394_2_rl_env"
)

REWARD_DIR = (
    ROOT /
    "outputs/b394_mujoco/b394_3_reward_validation"
)

sys.path.insert(0, str(ENV_DIR))
sys.path.insert(0, str(REWARD_DIR))

from mujoco_residual_env import SO101MuJoCoResidualEnv
from reward_v2 import compute_reward_v2

rng = np.random.default_rng(39432)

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

    reward_v1 = 0.0
    reward_v2 = 0.0

    hold_good = 0
    hold_count = 0
    unexpected_frames = 0

    last_info = None

    for step in range(1400):

        if strategy == "ZERO":
            action = np.zeros(6, dtype=np.float32)

        elif strategy == "RANDOM_SMALL":
            action = rng.uniform(
                -0.2, 0.2, 6
            ).astype(np.float32)

        elif strategy == "RANDOM_LARGE":
            action = rng.uniform(
                -1.0, 1.0, 6
            ).astype(np.float32)

        elif strategy == "CONSTANT_POSITIVE":
            action = np.ones(6, dtype=np.float32)

        else:
            action = -np.ones(6, dtype=np.float32)

        obs, old_reward, terminated, truncated, info = (
            env.step(action)
        )

        new_reward, phase = compute_reward_v2(
            step_index=step + 1,
            total_steps=1400,
            object_dz_mm=info["object_dz_mm"],
            clearance_mm=info["clearance_mm"],
            dual_contact=info["dual_contact"],
            table_free=info["table_free"],
            unexpected_contacts=info["unexpected_contacts"],
            action=action,
        )

        reward_v1 += old_reward
        reward_v2 += new_reward

        unexpected_frames += int(
            info["unexpected_contacts"] > 0
        )

        if phase == "hold":
            hold_count += 1

            if (
                info["dual_contact"]
                and info["table_free"]
                and info["object_dz_mm"] >= 10.0
                and info["clearance_mm"] >= 5.0
                and info["unexpected_contacts"] == 0
            ):
                hold_good += 1

        last_info = info

        if terminated or truncated:
            break

    assert last_info is not None

    hold_success_ratio = (
        hold_good / hold_count
        if hold_count else 0.0
    )

    result = {
        "strategy": strategy,
        "reward_v1": float(reward_v1),
        "reward_v2": float(reward_v2),
        "hold_success_ratio": hold_success_ratio,
        "unexpected_contact_frames": unexpected_frames,
        "final_object_dz_mm": float(
            last_info["object_dz_mm"]
        ),
        "final_clearance_mm": float(
            last_info["clearance_mm"]
        ),
    }

    results.append(result)
    env.close()

    print(
        strategy,
        "V1=", round(reward_v1, 4),
        "V2=", round(reward_v2, 4),
        "HOLD_RATIO=", round(hold_success_ratio, 4),
        "COLLISION_FRAMES=", unexpected_frames,
        flush=True,
    )

zero = next(
    r for r in results
    if r["strategy"] == "ZERO"
)

# Preliminary discrimination screen:
# baseline should have full hold success,
# no unexpected contacts, and higher reward
# than the four tested perturbation strategies.

baseline_hold_pass = (
    zero["hold_success_ratio"] >= 0.99
)

baseline_collision_pass = (
    zero["unexpected_contact_frames"] == 0
)

ranking_pass = all(
    zero["reward_v2"] > r["reward_v2"]
    for r in results
    if r["strategy"] != "ZERO"
)

screen_pass = all([
    baseline_hold_pass,
    baseline_collision_pass,
    ranking_pass,
])

report = {
    "stage": "B394.3.2",
    "results": results,
    "baseline_hold_pass": baseline_hold_pass,
    "baseline_collision_pass": baseline_collision_pass,
    "ranking_pass": ranking_pass,
    "preliminary_reward_screen_pass": screen_pass,
    "reward_discrimination_verified": False,
    "ppo_training_started": False,
    "active_scale": 0.0,
    "hardware_connected": False,
    "torque_enable": False,
}

path = (
    REWARD_DIR /
    "B394_3_2_RESULTS.json"
)

path.write_text(
    json.dumps(report, indent=2)
)

print("\n" + "=" * 70)
print("B394.3.2 REWARD V2 VALIDATION")
print("=" * 70)

for r in results:
    print(
        r["strategy"],
        "V1=", round(r["reward_v1"], 4),
        "V2=", round(r["reward_v2"], 4),
        "HOLD=", round(r["hold_success_ratio"], 4),
        "COLLISION=", r["unexpected_contact_frames"],
    )

print("\nBASELINE_HOLD_PASS:", baseline_hold_pass)
print("BASELINE_COLLISION_PASS:", baseline_collision_pass)
print("RANKING_PASS:", ranking_pass)
print("PRELIMINARY_REWARD_SCREEN_PASS:", screen_pass)

print("REWARD_DISCRIMINATION_VERIFIED: False")
print("PPO_TRAINING_STARTED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", path)
print("B394.3.2 COMPLETE")
