import os
import sys
import json
import hashlib
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

ROOT = Path.cwd()

OUT = ROOT / (
    "outputs/b396_mujoco/"
    "b396_33_object_rotation"
)

assert os.environ.get("ACTIVE_SCALE") == "0.0"

for folder in [
    "outputs/b395_mujoco/b395_2_random_reset",
    "outputs/b394_mujoco/b394_3_reward_validation",
    "outputs/b394_mujoco/b394_4_ppo_training",
]:
    sys.path.insert(0, str(ROOT / folder))

from randomized_env import RandomizedSO101Env
from reward_v3_wrapper import RewardV3Wrapper

MODEL_PATH = ROOT / (
    "outputs/b394_mujoco/"
    "b394_4_ppo_training/"
    "B394_4_1_PPO.zip"
)

EXPECTED_HASH = (
    "2ceb3176d93e739e5d993b95780b10c270b798e202d75aba8fb9d8b7eae38e84"
)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


assert MODEL_PATH.is_file()
assert sha256(MODEL_PATH) == EXPECTED_HASH

model = PPO.load(str(MODEL_PATH), device="cpu")


def rotation_angle_deg(R):
    c = np.clip(
        (np.trace(R) - 1.0) / 2.0,
        -1.0,
        1.0,
    )
    return float(
        np.degrees(np.arccos(c))
    )


def rotation_vector_deg(R):
    """
    返回旋转向量：
    方向为旋转轴，模长为旋转角度（度）。
    """
    from scipy.spatial.transform import Rotation

    return np.degrees(
        Rotation.from_matrix(R).as_rotvec()
    )


def run_episode(x, seed):

    env = RewardV3Wrapper(RandomizedSO101Env())

    records = []

    try:
        obs, _ = env.reset(
            seed=seed,
            options={"xy_mm": [float(x), 0.0]},
        )

        reference_R = None

        for step in range(1400):

            action, _ = model.predict(
                obs,
                deterministic=True,
            )

            action = np.asarray(
                action,
                dtype=np.float32,
            )

            obs, reward, terminated, truncated, info = (
                env.step(action)
            )

            if env.hold_count > 0:

                d = env.env.data

                gR = d.xmat[
                    env.env.gripper_body
                ].reshape(3, 3).copy()

                oR = d.xmat[
                    env.env.object_body
                ].reshape(3, 3).copy()

                relative_R = gR.T @ oR

                if reference_R is None:
                    reference_R = relative_R.copy()

                delta_R = (
                    reference_R.T @ relative_R
                )

                angle = rotation_angle_deg(delta_R)

                rotvec = rotation_vector_deg(delta_R)

                records.append({
                    "step": int(info["step_index"]),
                    "relative_rotation_deg": angle,
                    "rotation_vector_deg": (
                        rotvec.tolist()
                    ),
                    "object_dz_mm": float(
                        info["object_dz_mm"]
                    ),
                })

            if terminated or truncated:
                break

        assert len(records) == 200
        assert records[0]["step"] == 1201

        angles = np.asarray(
            [
                r["relative_rotation_deg"]
                for r in records
            ]
        )

        vectors = np.asarray(
            [
                r["rotation_vector_deg"]
                for r in records
            ]
        )

        result = {
            "x_mm": x,
            "seed": seed,
            "hold_frames": len(records),
            "final_relative_rotation_deg": float(
                angles[-1]
            ),
            "max_relative_rotation_deg": float(
                angles.max()
            ),
            "mean_relative_rotation_deg": float(
                angles.mean()
            ),
            "final_rotation_vector_deg": (
                vectors[-1].tolist()
            ),
            "max_abs_rotation_components_deg": (
                np.abs(vectors).max(axis=0).tolist()
            ),
            "hold_ratio": float(
                info["hold_success_ratio"]
            ),
            "max_slip_mm": float(
                info["max_slip_mm"]
            ),
            "records": records,
        }

        return result

    finally:
        env.close()


results = []

print(
    "========== B396.33 OBJECT ROTATION ==========",
    flush=True
)

for x, seed in [
    (13.25, 40003),
    (14.25, 40004),
]:

    result = run_episode(x, seed)
    results.append(result)

    print()
    print(
        f"POSITION_X_MM: +{x:.2f}",
        flush=True
    )

    for key in [
        "final_relative_rotation_deg",
        "max_relative_rotation_deg",
        "mean_relative_rotation_deg",
        "final_rotation_vector_deg",
        "max_abs_rotation_components_deg",
        "max_slip_mm",
        "hold_ratio",
    ]:
        print(
            key.upper() + ":",
            result[key],
            flush=True
        )

assert sha256(MODEL_PATH) == EXPECTED_HASH

OUT.mkdir(
    parents=True,
    exist_ok=True
)

path = OUT / "B396_33_RESULTS.json"

path.write_text(
    json.dumps(
        {
            "experiment": "B396.33",
            "model": "B394",
            "results": results,
            "model_hash_verified": True,
            "active_scale": 0.0,
            "training_started": False,
        },
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

print()
print("========== B396.33 SUMMARY ==========")
print("TRAJECTORIES:", len(results))
print(
    "HOLD_FRAMES:",
    sum(r["hold_frames"] for r in results)
)
print("MODEL_HASH_VERIFIED: True")
print("ACTIVE_SCALE: 0.0")
print("TRAINING_STARTED: False")
print("RESULT_FILE:", path)
print("B396.33 OBJECT ROTATION COMPLETE")
