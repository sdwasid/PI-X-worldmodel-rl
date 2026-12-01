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
REWARD_DIR = ROOT / "outputs/b394_mujoco/b394_3_reward_validation"

sys.path.insert(0, str(ENV_DIR))
sys.path.insert(0, str(TRAIN_DIR))
sys.path.insert(0, str(REWARD_DIR))

from mujoco_residual_env import SO101MuJoCoResidualEnv
from reward_v3_wrapper import RewardV3Wrapper

model_path = TRAIN_DIR / "B394_4_1_PPO.zip"

assert model_path.exists()

model = PPO.load(
    str(model_path),
    device="cpu",
)

scales = [0.0, 0.25, 0.5, 0.75, 1.0]

results = []

for scale in scales:

    env = RewardV3Wrapper(
        SO101MuJoCoResidualEnv()
    )

    obs, _ = env.reset(seed=42)

    total_reward = 0.0
    final_info = None

    for step in range(1400):

        if scale == 0.0:
            action = np.zeros(
                6,
                dtype=np.float32,
            )
        else:
            action, _ = model.predict(
                obs,
                deterministic=True,
            )

            action = np.asarray(
                action,
                dtype=np.float32,
            ) * scale

        obs, reward, terminated, truncated, info = (
            env.step(action)
        )

        total_reward += float(reward)
        final_info = info

        if terminated or truncated:
            break

    result = {
        "scale": scale,
        "reward_v3": total_reward,
        "object_dz_mm": float(
            final_info["object_dz_mm"]
        ),
        "clearance_mm": float(
            final_info["clearance_mm"]
        ),
        "hold_ratio": float(
            final_info["hold_success_ratio"]
        ),
        "collision_frames": int(
            final_info["collision_frames"]
        ),
        "slip_mm": float(
            final_info["max_slip_mm"]
        ),
        "rotation_deg": float(
            final_info["max_rotation_deg"]
        ),
        "screen_pass": bool(
            final_info["episode_screen_pass"]
        ),
    }

    results.append(result)

    print(
        "SCALE=", scale,
        "REWARD=", round(total_reward, 4),
        "DZ=", round(result["object_dz_mm"], 4),
        "SLIP=", round(result["slip_mm"], 4),
        "COLLISION=", result["collision_frames"],
        "PASS=", result["screen_pass"],
        flush=True,
    )

    env.close()

baseline = results[0]

for result in results:
    result["reward_delta_vs_zero"] = (
        result["reward_v3"]
        - baseline["reward_v3"]
    )

report = {
    "stage": "B394.4.3",
    "results": results,
    "ppo_improvement_verified": False,
    "active_scale": 0.0,
    "hardware_connected": False,
    "torque_enable": False,
}

path = TRAIN_DIR / "B394_4_3_RESULTS.json"

path.write_text(
    json.dumps(report, indent=2)
)

print("\n" + "=" * 70)
print("B394.4.3 RESIDUAL SCALE EVALUATION")
print("=" * 70)

for r in results:
    print(
        "SCALE=", r["scale"],
        "REWARD=", round(r["reward_v3"], 4),
        "DELTA=", round(
            r["reward_delta_vs_zero"], 4
        ),
        "DZ=", round(r["object_dz_mm"], 4),
        "CLEARANCE=", round(r["clearance_mm"], 4),
        "SLIP=", round(r["slip_mm"], 4),
        "ROT=", round(r["rotation_deg"], 4),
        "PASS=", r["screen_pass"],
    )

print("\nPPO_IMPROVEMENT_VERIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", path)
print("B394.4.3 COMPLETE")
