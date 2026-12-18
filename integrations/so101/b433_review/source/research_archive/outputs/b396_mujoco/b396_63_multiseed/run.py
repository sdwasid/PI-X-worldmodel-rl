import os
import sys
import json
import hashlib
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

ROOT = Path.cwd()

OUT = ROOT / (
    "outputs/b396_mujoco/b396_63_multiseed"
)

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

POSITIONS = [-20.0, -10.0, 0.0, 15.0, 20.0]
SEEDS = [40003, 40004, 40005]

CONDITIONS = [
    ("BASELINE", 0.0),
    ("DIM5_NEG_055", -0.55),
]


def run_episode(x_mm, seed, condition, delta):

    env = RewardV3Wrapper(
        RandomizedSO101Env()
    )

    try:
        try:
            obs, reset_info = env.reset(
                seed=seed,
                options={
                    "xy_mm": [x_mm, 0.0]
                },
            )

        except RuntimeError as exc:
            if "NO_SAFE_INITIAL_POSITION" not in str(exc):
                raise

            return {
                "x_mm": x_mm,
                "seed": seed,
                "condition": condition,
                "status": "INVALID_INITIAL_POSITION",
                "success": None,
            }

        for step in range(1400):

            action, _ = policy.predict(
                obs,
                deterministic=True,
            )

            action = np.asarray(
                action,
                dtype=np.float64,
            ).copy()

            assert action.shape == (6,)
            assert np.isfinite(action).all()

            if step >= 1200 and delta != 0.0:
                action[5] = np.clip(
                    action[5] + delta,
                    -1.0,
                    1.0,
                )

            obs, reward, terminated, truncated, info = (
                env.step(action)
            )

            if terminated or truncated:
                break

        assert env.hold_count == 200

        return {
            "x_mm": x_mm,
            "seed": seed,
            "condition": condition,
            "status": "VALID",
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
            "reset_info": reset_info,
        }

    finally:
        env.close()


def main():

    print("========== B396.63.3 MULTISEED ==========")
    print("MODEL_HASH_VERIFIED: True")
    print("ACTIVE_SCALE: 0.0")

    results = []

    for seed in SEEDS:

        for x_mm in POSITIONS:

            print()
            print(
                f"SEED={seed} X={x_mm:+.2f}mm"
            )

            for condition, delta in CONDITIONS:

                result = run_episode(
                    x_mm,
                    seed,
                    condition,
                    delta,
                )

                results.append(result)

                if result["status"] != "VALID":
                    print(
                        condition,
                        "INVALID_INITIAL_POSITION",
                    )
                    continue

                print(
                    f"{condition}: "
                    f"SUCCESS={result['success']} "
                    f"HOLD={result['hold_ratio']:.3f} "
                    f"SLIP={result['max_slip_mm']:.6f}mm "
                    f"ROT={result['max_rotation_deg']:.6f}deg"
                )

    print()
    print("========== SUMMARY ==========")

    for condition, _ in CONDITIONS:

        subset = [
            r for r in results
            if (
                r["condition"] == condition
                and r["status"] == "VALID"
            )
        ]

        successes = sum(
            int(r["success"])
            for r in subset
        )

        print(
            condition,
            f"SUCCESS={successes}/{len(subset)}"
        )

    print()
    print("========== SEED VARIABILITY ==========")

    for condition, _ in CONDITIONS:

        for x_mm in POSITIONS:

            subset = [
                r for r in results
                if (
                    r["condition"] == condition
                    and r["x_mm"] == x_mm
                    and r["status"] == "VALID"
                )
            ]

            if len(subset) < 2:
                continue

            slips = np.array([
                r["max_slip_mm"]
                for r in subset
            ])

            print(
                f"{condition} "
                f"X={x_mm:+.2f} "
                f"SLIP_RANGE={np.ptp(slips):.10f}mm"
            )

    OUT.mkdir(parents=True, exist_ok=True)

    dst = OUT / "B396_63_3_RESULTS.json"

    dst.write_text(
        json.dumps(
            {
                "experiment": "B396.63.3",
                "results": results,
                "active_scale": 0.0,
                "training_started": False,
                "hardware_deployment_allowed": False,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print()
    print("TOTAL_TRAJECTORIES:", len(results))
    print("RESULT_FILE:", dst)
    print("TRAINING_STARTED: False")
    print("HARDWARE_DEPLOYMENT_ALLOWED: False")
    print("B396.63.3 COMPLETE")


if __name__ == "__main__":
    main()
