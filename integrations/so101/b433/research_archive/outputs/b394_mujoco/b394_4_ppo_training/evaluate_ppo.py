import os
import sys
import json
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path.cwd()

ENV_DIR = ROOT / "outputs/b394_mujoco/b394_2_rl_env"
TRAIN_DIR = ROOT / "outputs/b394_mujoco/b394_4_ppo_training"

sys.path.insert(0, str(ENV_DIR))
sys.path.insert(0, str(TRAIN_DIR))
sys.path.insert(
    0,
    str(ROOT / "outputs/b394_mujoco/b394_3_reward_validation")
)

from mujoco_residual_env import SO101MuJoCoResidualEnv
from reward_v3_wrapper import RewardV3Wrapper

MODEL_PATH = TRAIN_DIR / "B394_4_1_PPO.zip"

assert MODEL_PATH.exists()

model = PPO.load(
    str(MODEL_PATH),
    device="cpu",
)

results = []

cases = [
    ("ZERO", True),
    ("PPO_DETERMINISTIC", True),
    ("PPO_STOCHASTIC", False),
]

for name, deterministic in cases:

    env = RewardV3Wrapper(
        SO101MuJoCoResidualEnv()
    )

    obs, _ = env.reset(seed=42)

    total_reward = 0.0
    action_abs_sum = 0.0
    action_count = 0
    final_info = None

    for step in range(1400):

        if name == "ZERO":
            action = np.zeros(
                6,
                dtype=np.float32,
            )
        else:
            action, _ = model.predict(
                obs,
                deterministic=deterministic,
            )

        action = np.asarray(
            action,
            dtype=np.float32,
        )

        action_abs_sum += float(
            np.abs(action).sum()
        )
        action_count += action.size

        obs, reward, terminated, truncated, info = (
            env.step(action)
        )

        total_reward += float(reward)
        final_info = info

        if terminated or truncated:
            break

    result = {
        "strategy": name,
        "total_reward_v3": total_reward,
        "mean_abs_action": (
            action_abs_sum / action_count
        ),
        "final_object_dz_mm": float(
            final_info["object_dz_mm"]
        ),
        "final_clearance_mm": float(
            final_info["clearance_mm"]
        ),
        "hold_success_ratio": float(
            final_info["hold_success_ratio"]
        ),
        "collision_frames": int(
            final_info["collision_frames"]
        ),
        "max_slip_mm": float(
            final_info["max_slip_mm"]
        ),
        "max_rotation_deg": float(
            final_info["max_rotation_deg"]
        ),
        "screen_pass": bool(
            final_info["episode_screen_pass"]
        ),
    }

    results.append(result)

    print(
        name,
        "REWARD=", round(total_reward, 4),
        "ACTION=", round(
            result["mean_abs_action"], 6
        ),
        "DZ=", round(
            result["final_object_dz_mm"], 4
        ),
        "COLLISION=", result["collision_frames"],
        "SLIP=", round(
            result["max_slip_mm"], 4
        ),
        "PASS=", result["screen_pass"],
        flush=True,
    )

    env.close()

zero = results[0]
ppo = results[1]

reward_delta = (
    ppo["total_reward_v3"]
    - zero["total_reward_v3"]
)

ppo_improvement = (
    ppo["screen_pass"]
    and reward_delta > 0
    and ppo["collision_frames"]
        <= zero["collision_frames"]
)

report = {
    "stage": "B394.4.2",
    "results": results,
    "deterministic_reward_delta": reward_delta,
    "preliminary_ppo_improvement_screen": bool(
        ppo_improvement
    ),
    "ppo_improvement_verified": False,
    "active_scale": 0.0,
    "hardware_connected": False,
    "torque_enable": False,
}

path = TRAIN_DIR / "B394_4_2_RESULTS.json"

path.write_text(
    json.dumps(report, indent=2)
)

print("\n" + "=" * 70)
print("B394.4.2 PPO INDEPENDENT EVALUATION")
print("=" * 70)

for r in results:
    print(
        r["strategy"],
        "REWARD=", round(r["total_reward_v3"], 4),
        "DZ=", round(r["final_object_dz_mm"], 4),
        "CLEARANCE=", round(
            r["final_clearance_mm"], 4
        ),
        "HOLD=", round(r["hold_success_ratio"], 4),
        "COLLISION=", r["collision_frames"],
        "SLIP=", round(r["max_slip_mm"], 4),
        "ROT=", round(r["max_rotation_deg"], 4),
        "PASS=", r["screen_pass"],
    )

print(
    "\nDETERMINISTIC_REWARD_DELTA:",
    round(reward_delta, 6)
)
print(
    "PRELIMINARY_PPO_IMPROVEMENT_SCREEN:",
    ppo_improvement
)
print("PPO_IMPROVEMENT_VERIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", path)
print("B394.4.2 COMPLETE")
