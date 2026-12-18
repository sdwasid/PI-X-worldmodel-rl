import os
import sys
import json
import hashlib
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

ROOT = Path.cwd()
OUT = ROOT / "outputs/b396_mujoco/b396_66_boundary_scan"

assert os.environ.get("ACTIVE_SCALE") == "0.0"

for folder in [
    "outputs/b395_mujoco/b395_2_random_reset",
    "outputs/b394_mujoco/b394_4_ppo_training",
    "outputs/b394_mujoco/b394_3_reward_validation",
    "outputs/b394_mujoco/b394_2_rl_env",
]:
    sys.path.insert(0, str(ROOT / folder))

from randomized_env import RandomizedSO101Env
from reward_v3_wrapper import RewardV3Wrapper

MODEL = ROOT / (
    "outputs/b394_mujoco/"
    "b394_4_ppo_training/B394_4_1_PPO.zip"
)

EXPECTED_HASH = (
    "2ceb3176d93e739e5d993b95780b10c270b798e202d75aba8fb9d8b7eae38e84"
)

assert MODEL.is_file()

assert hashlib.sha256(
    MODEL.read_bytes()
).hexdigest() == EXPECTED_HASH

policy = PPO.load(str(MODEL), device="cpu")

POSITIONS = [
    (-15.0, 10.0),
    (15.0, 10.0),
]

DELTAS = [-0.55, -0.60, -0.65, -0.70]


def run_episode(x_mm, y_mm, delta):

    env = RewardV3Wrapper(
        RandomizedSO101Env()
    )

    try:
        obs, _ = env.reset(
            seed=40003,
            options={
                "xy_mm": [x_mm, y_mm]
            },
        )

        torque = []
        clipped = 0

        for step in range(1400):

            action, _ = policy.predict(
                obs,
                deterministic=True,
            )

            action = np.asarray(
                action,
                dtype=np.float64,
            ).copy()

            if step >= 1200:

                original = float(action[5])

                action[5] = np.clip(
                    original + delta,
                    -1.0,
                    1.0,
                )

                if abs(
                    action[5] - (original + delta)
                ) > 1e-12:
                    clipped += 1

            obs, reward, terminated, truncated, info = (
                env.step(action)
            )

            if step >= 1200:
                torque.append(
                    abs(float(
                        env.env.data.actuator_force[5]
                    ))
                )

            if terminated or truncated:
                break

        assert env.hold_count == 200
        assert len(torque) == 200

        torque = np.asarray(torque)

        return {
            "x_mm": x_mm,
            "y_mm": y_mm,
            "delta": delta,
            "success": bool(
                info["episode_screen_pass"]
            ),
            "hold_ratio": float(
                info["hold_success_ratio"]
            ),
            "max_slip_mm": float(
                info["max_slip_mm"]
            ),
            "max_rotation_deg": float(
                info["max_rotation_deg"]
            ),
            "collision_frames": int(
                info["collision_frames"]
            ),
            "torque_saturation_frames": int(
                np.count_nonzero(
                    torque >= 2.94 - 1e-5
                )
            ),
            "peak_torque_Nm": float(
                torque.max()
            ),
            "action_clipped_frames": clipped,
        }

    finally:
        env.close()


results = []

print("========== B396.66 BOUNDARY SCAN ==========")

for x, y in POSITIONS:

    for delta in DELTAS:

        r = run_episode(x, y, delta)
        results.append(r)

        print(
            f"X={x:+.1f} Y={y:+.1f} "
            f"DELTA={delta:+.2f} "
            f"SUCCESS={r['success']} "
            f"SLIP={r['max_slip_mm']:.6f} "
            f"ROT={r['max_rotation_deg']:.6f} "
            f"HOLD={r['hold_ratio']:.3f} "
            f"SAT={r['torque_saturation_frames']}/200 "
            f"CLIPPED={r['action_clipped_frames']}"
        )

OUT.mkdir(parents=True, exist_ok=True)

dst = OUT / "B396_66_RESULTS.json"

dst.write_text(
    json.dumps(
        {
            "experiment": "B396.66",
            "results": results,
            "active_scale": 0.0,
            "training_started": False,
            "hardware_deployment_allowed": False,
        },
        indent=2,
    ),
    encoding="utf-8",
)

print()
print("========== B396.66 SUMMARY ==========")
print("TRAJECTORIES:", len(results))
print("RESULT_FILE:", dst)
print("ACTIVE_SCALE: 0.0")
print("TRAINING_STARTED: False")
print("HARDWARE_DEPLOYMENT_ALLOWED: False")
print("B396.66 COMPLETE")
