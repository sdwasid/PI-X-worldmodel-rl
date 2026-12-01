import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

ROOT = Path.cwd()
OUT = ROOT / "outputs/b396_mujoco/b396_28_rotation_decomposition"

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
    "outputs/b394_mujoco/b394_4_ppo_training/"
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


def run_episode(x, seed):

    env = RewardV3Wrapper(RandomizedSO101Env())

    records = []
    total_reward = 0.0

    try:
        obs, _ = env.reset(
            seed=seed,
            options={"xy_mm": [float(x), 0.0]},
        )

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

            total_reward += float(reward)

            if env.hold_count > 0:

                d = env.env.data

                gp = d.xpos[
                    env.env.gripper_body
                ].copy()

                op = d.xpos[
                    env.env.object_body
                ].copy()

                gR = d.xmat[
                    env.env.gripper_body
                ].reshape(3, 3).copy()

                relative = gR.T @ (op - gp)

                records.append({
                    "step": int(info["step_index"]),
                    "gripper_pos": gp.tolist(),
                    "object_pos": op.tolist(),
                    "gripper_R": gR.tolist(),
                    "relative": relative.tolist(),
                })

            if terminated or truncated:
                break

        assert len(records) == 200
        assert records[0]["step"] == 1201

        first = records[0]
        last = records[-1]

        gp0 = np.asarray(first["gripper_pos"])
        gp1 = np.asarray(last["gripper_pos"])

        op0 = np.asarray(first["object_pos"])
        op1 = np.asarray(last["object_pos"])

        R0 = np.asarray(first["gripper_R"])
        R1 = np.asarray(last["gripper_R"])

        r0 = np.asarray(first["relative"])
        r1 = np.asarray(last["relative"])

        # 世界坐标系中物体相对夹爪的位移。
        world_relative_delta = (
            (op1 - gp1) - (op0 - gp0)
        )

        # 将世界相对位移投影到初始夹爪坐标系。
        translation_component = (
            R0.T @ world_relative_delta
        )

        # 夹爪坐标系旋转带来的坐标表示变化。
        rotation_component = (
            (R1.T - R0.T) @ (op1 - gp1)
        )

        # 两者之和应等于最终局部相对位移。
        actual_relative_delta = r1 - r0

        reconstructed = (
            translation_component
            + rotation_component
        )

        reconstruction_error = float(
            np.linalg.norm(
                reconstructed - actual_relative_delta
            )
        )

        assert reconstruction_error < 1e-9

        relative_R = R0.T @ R1

        cosine = np.clip(
            (np.trace(relative_R) - 1.0) / 2.0,
            -1.0,
            1.0,
        )

        gripper_rotation_deg = float(
            np.degrees(np.arccos(cosine))
        )

        return {
            "x_mm": x,
            "seed": seed,
            "hold_frames": len(records),
            "gripper_rotation_deg": gripper_rotation_deg,
            "translation_component_local_mm": (
                translation_component * 1000
            ).tolist(),
            "rotation_component_local_mm": (
                rotation_component * 1000
            ).tolist(),
            "actual_relative_delta_local_mm": (
                actual_relative_delta * 1000
            ).tolist(),
            "translation_norm_mm": float(
                np.linalg.norm(
                    translation_component
                ) * 1000
            ),
            "rotation_norm_mm": float(
                np.linalg.norm(
                    rotation_component
                ) * 1000
            ),
            "actual_relative_norm_mm": float(
                np.linalg.norm(
                    actual_relative_delta
                ) * 1000
            ),
            "reconstruction_error_mm": (
                reconstruction_error * 1000
            ),
            "max_slip_mm": float(
                info["max_slip_mm"]
            ),
            "hold_ratio": float(
                info["hold_success_ratio"]
            ),
            "total_reward": total_reward,
        }

    finally:
        env.close()


results = []

print(
    "========== B396.28 ROTATION DECOMPOSITION ==========",
    flush=True,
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
        flush=True,
    )

    for key in [
        "gripper_rotation_deg",
        "translation_component_local_mm",
        "rotation_component_local_mm",
        "actual_relative_delta_local_mm",
        "translation_norm_mm",
        "rotation_norm_mm",
        "actual_relative_norm_mm",
        "reconstruction_error_mm",
        "max_slip_mm",
        "hold_ratio",
    ]:
        print(
            key.upper() + ":",
            result[key],
            flush=True,
        )

assert sha256(MODEL_PATH) == EXPECTED_HASH

OUT.mkdir(parents=True, exist_ok=True)

path = OUT / "B396_28_RESULTS.json"

path.write_text(
    json.dumps(
        {
            "experiment": "B396.28",
            "model": "B394",
            "results": results,
            "model_hash_verified": True,
            "active_scale": 0.0,
            "training_started": False,
        },
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)

print()
print("========== B396.28 SUMMARY ==========")
print("TRAJECTORIES:", len(results))
print("HOLD_FRAMES:", sum(
    r["hold_frames"] for r in results
))
print("MODEL_HASH_VERIFIED: True")
print("ACTIVE_SCALE: 0.0")
print("TRAINING_STARTED: False")
print("RESULT_FILE:", path)
print("B396.28 ROTATION DECOMPOSITION COMPLETE")
