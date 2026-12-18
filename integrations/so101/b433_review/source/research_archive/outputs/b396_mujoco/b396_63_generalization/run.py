import os
import sys
import json
import hashlib
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

ROOT = Path.cwd()
OUT = ROOT / "outputs/b396_mujoco/b396_63_generalization"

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

actual_hash = hashlib.sha256(
    MODEL.read_bytes()
).hexdigest()

assert actual_hash == EXPECTED_HASH

policy = PPO.load(str(MODEL), device="cpu")

POSITIONS = [
    -20.0,
    -15.0,
    -10.0,
    -5.0,
    0.0,
    5.0,
    10.0,
    15.0,
    20.0,
]

CONDITIONS = [
    ("BASELINE", 0.0),
    ("DIM5_NEG_055", -0.55),
]

SEED = 40003


def run_episode(x_mm, condition, delta):

    env = RewardV3Wrapper(
        RandomizedSO101Env()
    )

    try:
        try:
            obs, reset_info = env.reset(
                seed=SEED,
                options={
                    "xy_mm": [float(x_mm), 0.0]
                },
            )

        except RuntimeError as exc:

            if "NO_SAFE_INITIAL_POSITION" not in str(exc):
                raise

            return {
                "x_mm": x_mm,
                "condition": condition,
                "delta": delta,
                "seed": SEED,
                "status": "INVALID_INITIAL_POSITION",
                "reason": str(exc),
                "success": None,
            }

        correction_clipped_frames = 0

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

                original = float(action[5])

                corrected = float(
                    np.clip(
                        original + delta,
                        -1.0,
                        1.0,
                    )
                )

                action[5] = corrected

                if abs(
                    corrected - (original + delta)
                ) > 1e-12:
                    correction_clipped_frames += 1

            obs, reward, terminated, truncated, info = (
                env.step(action)
            )

            if terminated or truncated:
                break

        assert env.hold_count == 200

        return {
            "x_mm": x_mm,
            "condition": condition,
            "delta": delta,
            "seed": SEED,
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
            "correction_clipped_frames": (
                correction_clipped_frames
            ),
            "reset_info": reset_info,
        }

    finally:
        env.close()


def main():

    print("========== B396.63.2 GENERALIZATION ==========")
    print("MODEL_HASH_VERIFIED: True")
    print("ACTIVE_SCALE: 0.0")

    results = []

    for x_mm in POSITIONS:

        print()
        print("========== POSITION:", x_mm, "mm ==========")

        for condition, delta in CONDITIONS:

            result = run_episode(
                x_mm,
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
                f"ROT={result['max_rotation_deg']:.6f}deg "
                f"COLLISION={result['collision_frames']}"
            )

    valid = [
        r for r in results
        if r["status"] == "VALID"
    ]

    invalid = [
        r for r in results
        if r["status"] != "VALID"
    ]

    print()
    print("========== B396.63.2 SUMMARY ==========")

    for condition, _ in CONDITIONS:

        subset = [
            r for r in valid
            if r["condition"] == condition
        ]

        success = sum(
            int(r["success"])
            for r in subset
        )

        print(
            condition,
            "SUCCESS:",
            f"{success}/{len(subset)}",
        )

    print("TOTAL_ATTEMPTS:", len(results))
    print("VALID_TRAJECTORIES:", len(valid))
    print("INVALID_INITIAL_POSITIONS:", len(invalid))

    OUT.mkdir(parents=True, exist_ok=True)

    dst = OUT / "B396_63_2_RESULTS.json"

    dst.write_text(
        json.dumps(
            {
                "experiment": "B396.63.2",
                "model_hash_verified": True,
                "active_scale": 0.0,
                "results": results,
                "training_started": False,
                "hardware_deployment_allowed": False,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("RESULT_FILE:", dst)
    print("TRAINING_STARTED: False")
    print("HARDWARE_DEPLOYMENT_ALLOWED: False")
    print("B396.63.2 GENERALIZATION COMPLETE")


if __name__ == "__main__":
    main()
