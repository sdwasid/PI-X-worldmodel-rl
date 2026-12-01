import os
import sys
import json
import hashlib
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

ROOT = Path.cwd()
OUT = ROOT / "outputs/b396_mujoco/b396_67_failure_diagnosis"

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

DELTAS = [
    ("BASELINE", 0.0),
    ("DIM5_NEG_055", -0.55),
    ("DIM5_NEG_070", -0.70),
]


def run_episode(x_mm, y_mm, condition, delta):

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

        records = []
        reference_pos = None
        reference_R = None

        for step in range(1400):

            action, _ = policy.predict(
                obs,
                deterministic=True,
            )

            action = np.asarray(
                action,
                dtype=np.float64,
            ).copy()

            if step >= 1200 and delta != 0.0:
                action[5] = np.clip(
                    action[5] + delta,
                    -1.0,
                    1.0,
                )

            obs, reward, terminated, truncated, info = (
                env.step(action)
            )

            if step >= 1200:

                pos, R = env.relative_pose()

                pos = np.asarray(
                    pos,
                    dtype=np.float64,
                ).copy()

                R = np.asarray(
                    R,
                    dtype=np.float64,
                ).copy()

                if reference_pos is None:
                    reference_pos = pos.copy()
                    reference_R = R.copy()

                delta_pos_mm = (
                    pos - reference_pos
                ) * 1000.0

                slip_mm = float(
                    np.linalg.norm(delta_pos_mm)
                )

                relative_R = reference_R.T @ R

                c = np.clip(
                    (np.trace(relative_R) - 1.0) / 2.0,
                    -1.0,
                    1.0,
                )

                rotation_deg = float(
                    np.degrees(np.arccos(c))
                )

                records.append({
                    "step": step + 1,
                    "relative_dx_mm": float(
                        delta_pos_mm[0]
                    ),
                    "relative_dy_mm": float(
                        delta_pos_mm[1]
                    ),
                    "relative_dz_mm": float(
                        delta_pos_mm[2]
                    ),
                    "slip_mm": slip_mm,
                    "rotation_deg": rotation_deg,
                    "gripper_actual_deg": float(
                        np.degrees(
                            env.env.data.qpos[5]
                        )
                    ),
                    "gripper_target_deg": float(
                        np.degrees(
                            env.env.data.ctrl[5]
                        )
                    ),
                    "gripper_torque_Nm": float(
                        env.env.data.actuator_force[5]
                    ),
                    "dual_contact": bool(
                        info["dual_contact"]
                    ),
                })

            if terminated or truncated:
                break

        assert env.hold_count == 200
        assert len(records) == 200

        max_record = max(
            records,
            key=lambda r: r["slip_mm"],
        )

        final_record = records[-1]

        return {
            "condition": condition,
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
            "max_slip_step": max_record["step"],
            "max_slip_vector_mm": [
                max_record["relative_dx_mm"],
                max_record["relative_dy_mm"],
                max_record["relative_dz_mm"],
            ],
            "final_slip_vector_mm": [
                final_record["relative_dx_mm"],
                final_record["relative_dy_mm"],
                final_record["relative_dz_mm"],
            ],
            "records": records,
        }

    finally:
        env.close()


def main():

    results = []

    print("========== B396.67 FAILURE DIAGNOSIS ==========")
    print("MODEL_HASH_VERIFIED: True")
    print("ACTIVE_SCALE: 0.0")

    for x, y in POSITIONS:

        for condition, delta in DELTAS:

            r = run_episode(
                x,
                y,
                condition,
                delta,
            )

            results.append(r)

            print()
            print(
                f"X={x:+.1f} "
                f"Y={y:+.1f} "
                f"CONDITION={condition}"
            )

            print(
                "SUCCESS:",
                r["success"],
                "HOLD:",
                r["hold_ratio"],
            )

            print(
                "MAX_SLIP_MM:",
                round(r["max_slip_mm"], 6)
            )

            print(
                "MAX_SLIP_STEP:",
                r["max_slip_step"]
            )

            print(
                "MAX_SLIP_VECTOR_MM:",
                [
                    round(v, 6)
                    for v in r["max_slip_vector_mm"]
                ]
            )

            print(
                "FINAL_SLIP_VECTOR_MM:",
                [
                    round(v, 6)
                    for v in r["final_slip_vector_mm"]
                ]
            )

    OUT.mkdir(parents=True, exist_ok=True)

    dst = OUT / "B396_67_RESULTS.json"

    dst.write_text(
        json.dumps(
            {
                "experiment": "B396.67",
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
    print("========== B396.67 SUMMARY ==========")
    print("TRAJECTORIES:", len(results))
    print("RESULT_FILE:", dst)
    print("TRAINING_STARTED: False")
    print("HARDWARE_DEPLOYMENT_ALLOWED: False")
    print("B396.67 COMPLETE")


if __name__ == "__main__":
    main()
