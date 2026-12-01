import os
import sys
import json
import hashlib
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

ROOT = Path.cwd()
OUT = ROOT / "outputs/b396_mujoco/b396_64_xy_generalization"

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

X_POSITIONS = [-15.0, 0.0, 15.0]
Y_POSITIONS = [-10.0, 0.0, 10.0]

CONDITIONS = [
    ("BASELINE", 0.0),
    ("DIM5_NEG_055", -0.55),
]

SEED = 40003


def run_episode(x_mm, y_mm, condition, delta):

    env = RewardV3Wrapper(RandomizedSO101Env())

    try:
        try:
            obs, reset_info = env.reset(
                seed=SEED,
                options={
                    "xy_mm": [
                        float(x_mm),
                        float(y_mm),
                    ]
                },
            )

        except RuntimeError as exc:
            if "NO_SAFE_INITIAL_POSITION" not in str(exc):
                raise

            return {
                "x_mm": x_mm,
                "y_mm": y_mm,
                "condition": condition,
                "status": "INVALID_INITIAL_POSITION",
                "success": None,
                "reason": str(exc),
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
            "y_mm": y_mm,
            "condition": condition,
            "status": "VALID",
            "success": bool(info["episode_screen_pass"]),
            "hold_ratio": float(info["hold_success_ratio"]),
            "max_slip_mm": float(info["max_slip_mm"]),
            "max_rotation_deg": float(info["max_rotation_deg"]),
            "collision_frames": int(info["collision_frames"]),
            "reset_info": reset_info,
        }

    finally:
        env.close()


def main():

    results = []

    print("========== B396.64 XY GENERALIZATION ==========")
    print("MODEL_HASH_VERIFIED: True")
    print("ACTIVE_SCALE: 0.0")

    for x_mm in X_POSITIONS:
        for y_mm in Y_POSITIONS:

            print()
            print(f"POSITION X={x_mm:+.1f} Y={y_mm:+.1f}")

            for condition, delta in CONDITIONS:

                r = run_episode(
                    x_mm,
                    y_mm,
                    condition,
                    delta,
                )

                results.append(r)

                if r["status"] != "VALID":
                    print(
                        condition,
                        "INVALID_INITIAL_POSITION",
                    )
                    continue

                print(
                    f"{condition}: "
                    f"SUCCESS={r['success']} "
                    f"HOLD={r['hold_ratio']:.3f} "
                    f"SLIP={r['max_slip_mm']:.6f}mm "
                    f"ROT={r['max_rotation_deg']:.6f}deg "
                    f"COLLISION={r['collision_frames']}"
                )

    print()
    print("========== B396.64 SUMMARY ==========")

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

    paired = {}

    for r in results:
        key = (r["x_mm"], r["y_mm"])
        paired.setdefault(key, {})[r["condition"]] = r

    improved = []
    regressed = []
    unchanged = []

    for position, pair in paired.items():

        if not all(
            name in pair
            for name, _ in CONDITIONS
        ):
            continue

        a = pair["BASELINE"]
        b = pair["DIM5_NEG_055"]

        if (
            a["status"] != "VALID"
            or b["status"] != "VALID"
        ):
            continue

        if not a["success"] and b["success"]:
            improved.append(position)

        elif a["success"] and not b["success"]:
            regressed.append(position)

        else:
            unchanged.append(position)

    print("IMPROVED_POSITIONS:", improved)
    print("REGRESSED_POSITIONS:", regressed)
    print("UNCHANGED_POSITIONS:", unchanged)

    OUT.mkdir(parents=True, exist_ok=True)

    dst = OUT / "B396_64_RESULTS.json"

    dst.write_text(
        json.dumps(
            {
                "experiment": "B396.64",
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

    print("TOTAL_ATTEMPTS:", len(results))
    print("RESULT_FILE:", dst)
    print("TRAINING_STARTED: False")
    print("HARDWARE_DEPLOYMENT_ALLOWED: False")
    print("B396.64 COMPLETE")


if __name__ == "__main__":
    main()
