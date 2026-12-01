import os
import sys
import json
import hashlib
from pathlib import Path

import numpy as np
import mujoco
from stable_baselines3 import PPO

ROOT = Path.cwd()
OUT = ROOT / "outputs/b396_mujoco/b396_62_contact_force"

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
from mujoco_residual_env import RESIDUAL_LIMITS_DEG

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

CONDITIONS = [
    ("BASELINE", 0.0),
    ("DIM5_NEG_055", -0.55),
    ("DIM5_NEG_060", -0.60),
]

POSITIONS = [
    (13.25, 40003),
    (14.25, 40004),
]


def geom_name(model, gid):
    return (
        mujoco.mj_id2name(
            model,
            mujoco.mjtObj.mjOBJ_GEOM,
            int(gid),
        )
        or f"geom_{gid}"
    )


def body_name(model, gid):
    bid = int(model.geom_bodyid[int(gid)])

    return (
        mujoco.mj_id2name(
            model,
            mujoco.mjtObj.mjOBJ_BODY,
            bid,
        )
        or f"body_{bid}"
    )


def contact_forces(model, data):
    fixed_total = 0.0
    moving_total = 0.0

    fixed_count = 0
    moving_count = 0

    fixed_peak = 0.0
    moving_peak = 0.0

    for ci in range(data.ncon):
        contact = data.contact[ci]

        g1 = int(contact.geom1)
        g2 = int(contact.geom2)

        b1 = body_name(model, g1)
        b2 = body_name(model, g2)

        n1 = geom_name(model, g1).lower()
        n2 = geom_name(model, g2).lower()

        # Only object-to-jaw contacts are included.
        object1 = "object" in b1.lower()
        object2 = "object" in b2.lower()

        fixed1 = (
            b1 == "gripper"
            and "fixed_jaw" in n1
        )
        fixed2 = (
            b2 == "gripper"
            and "fixed_jaw" in n2
        )

        moving1 = b1 == "moving_jaw_so101_v1"
        moving2 = b2 == "moving_jaw_so101_v1"

        is_fixed = (
            (object1 and fixed2)
            or (object2 and fixed1)
        )

        is_moving = (
            (object1 and moving2)
            or (object2 and moving1)
        )

        if not (is_fixed or is_moving):
            continue

        force6 = np.zeros(6, dtype=np.float64)

        mujoco.mj_contactForce(
            model,
            data,
            ci,
            force6,
        )

        normal = abs(float(force6[0]))

        if is_fixed:
            fixed_total += normal
            fixed_count += 1
            fixed_peak = max(fixed_peak, normal)

        if is_moving:
            moving_total += normal
            moving_count += 1
            moving_peak = max(moving_peak, normal)

    return {
        "fixed_force_N": fixed_total,
        "moving_force_N": moving_total,
        "fixed_contacts": fixed_count,
        "moving_contacts": moving_count,
        "fixed_peak_N": fixed_peak,
        "moving_peak_N": moving_peak,
    }


def run_episode(condition, delta, x_mm, seed):

    env = RewardV3Wrapper(
        RandomizedSO101Env()
    )

    try:
        obs, _ = env.reset(
            seed=seed,
            options={
                "xy_mm": [float(x_mm), 0.0]
            },
        )

        base_env = env.env

        model = base_env.model
        data = base_env.data

        jid = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            "gripper",
        )

        aid = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_ACTUATOR,
            "gripper",
        )

        assert jid >= 0
        assert aid == 5

        qadr = int(model.jnt_qposadr[jid])
        vadr = int(model.jnt_dofadr[jid])

        records = []

        clipped_frames = 0
        actuator_target_clipped_frames = 0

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

            if step >= 1200:

                original = float(action[5])

                corrected = float(
                    np.clip(
                        original + delta,
                        -1.0,
                        1.0,
                    )
                )

                if abs(
                    corrected - (original + delta)
                ) > 1e-12:
                    clipped_frames += 1

                action[5] = corrected

                # Target before actuator-range clipping.
                base_target = float(
                    base_env.controls[step, 5]
                )

                raw_target = (
                    base_target
                    + np.deg2rad(
                        corrected
                        * RESIDUAL_LIMITS_DEG[5]
                    )
                )

                lo, hi = model.actuator_ctrlrange[aid]

                if (
                    model.actuator_ctrllimited[aid]
                    and (
                        raw_target < lo
                        or raw_target > hi
                    )
                ):
                    actuator_target_clipped_frames += 1

            obs, reward, terminated, truncated, info = (
                env.step(action)
            )

            if step >= 1200:

                forces = contact_forces(
                    model,
                    data,
                )

                record = {
                    "step": step + 1,
                    "gripper_actual_deg": float(
                        np.degrees(data.qpos[qadr])
                    ),
                    "gripper_target_deg": float(
                        np.degrees(data.ctrl[aid])
                    ),
                    "gripper_velocity_deg_s": float(
                        np.degrees(data.qvel[vadr])
                    ),
                    "gripper_actuator_force_Nm": float(
                        data.actuator_force[aid]
                    ),
                    "object_dz_mm": float(
                        info["object_dz_mm"]
                    ),
                    "dual_contact": bool(
                        info["dual_contact"]
                    ),
                    **forces,
                }

                record["tracking_error_deg"] = (
                    record["gripper_target_deg"]
                    - record["gripper_actual_deg"]
                )

                records.append(record)

            if terminated or truncated:
                break

        assert env.hold_count == 200
        assert len(records) == 200

        def values(key):
            return np.array(
                [r[key] for r in records],
                dtype=float,
            )

        result = {
            "condition": condition,
            "delta": delta,
            "x_mm": x_mm,
            "seed": seed,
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
            "correction_clipped_frames": clipped_frames,
            "actuator_target_clipped_frames": (
                actuator_target_clipped_frames
            ),
            "mean_gripper_actual_deg": float(
                values("gripper_actual_deg").mean()
            ),
            "mean_gripper_target_deg": float(
                values("gripper_target_deg").mean()
            ),
            "max_abs_tracking_error_deg": float(
                np.abs(
                    values("tracking_error_deg")
                ).max()
            ),
            "mean_abs_actuator_force_Nm": float(
                np.abs(
                    values("gripper_actuator_force_Nm")
                ).mean()
            ),
            "peak_abs_actuator_force_Nm": float(
                np.abs(
                    values("gripper_actuator_force_Nm")
                ).max()
            ),
            "mean_fixed_force_N": float(
                values("fixed_force_N").mean()
            ),
            "mean_moving_force_N": float(
                values("moving_force_N").mean()
            ),
            "peak_fixed_force_N": float(
                values("fixed_peak_N").max()
            ),
            "peak_moving_force_N": float(
                values("moving_peak_N").max()
            ),
            "fixed_contact_frames": int(
                np.count_nonzero(
                    values("fixed_contacts") > 0
                )
            ),
            "moving_contact_frames": int(
                np.count_nonzero(
                    values("moving_contacts") > 0
                )
            ),
            "records": records,
        }

        return result

    finally:
        env.close()


def main():

    results = []

    print("========== B396.62.5 CONTACT FORCE ==========")
    print("MODEL_HASH_VERIFIED: True")
    print("ACTIVE_SCALE:", os.environ["ACTIVE_SCALE"])

    for condition, delta in CONDITIONS:

        for x_mm, seed in POSITIONS:

            result = run_episode(
                condition,
                delta,
                x_mm,
                seed,
            )

            results.append(result)

            print()
            print(
                f"CONDITION={condition} "
                f"X={x_mm:+.2f}mm "
                f"SUCCESS={result['success']} "
                f"SLIP={result['max_slip_mm']:.6f}mm "
                f"HOLD={result['hold_ratio']:.3f}"
            )

            print(
                "GRIPPER_ACTUAL_DEG:",
                round(
                    result["mean_gripper_actual_deg"],
                    6,
                ),
                "TARGET_DEG:",
                round(
                    result["mean_gripper_target_deg"],
                    6,
                ),
            )

            print(
                "FIXED_FORCE_N:",
                round(
                    result["mean_fixed_force_N"],
                    6,
                ),
                "MOVING_FORCE_N:",
                round(
                    result["mean_moving_force_N"],
                    6,
                ),
            )

            print(
                "ACTUATOR_FORCE_NM:",
                round(
                    result["mean_abs_actuator_force_Nm"],
                    6,
                ),
                "PEAK_NM:",
                round(
                    result["peak_abs_actuator_force_Nm"],
                    6,
                ),
            )

            print(
                "ACTION_CLIPPED:",
                result["correction_clipped_frames"],
                "TARGET_CLIPPED:",
                result["actuator_target_clipped_frames"],
            )

    assert len(results) == 6

    OUT.mkdir(parents=True, exist_ok=True)

    dst = OUT / "B396_62_5_RESULTS.json"

    dst.write_text(
        json.dumps(
            {
                "experiment": "B396.62.5",
                "results": results,
                "model_hash_verified": True,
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
    print("========== B396.62.5 SUMMARY ==========")
    print("TRAJECTORIES:", len(results))
    print("MODEL_HASH_VERIFIED: True")
    print("ACTIVE_SCALE: 0.0")
    print("TRAINING_STARTED: False")
    print("HARDWARE_DEPLOYMENT_ALLOWED: False")
    print("RESULT_FILE:", dst)
    print("B396.62.5 CONTACT FORCE COMPLETE")


if __name__ == "__main__":
    main()
