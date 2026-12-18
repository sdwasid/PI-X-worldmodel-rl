import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

ROOT = Path.cwd()
OUT = ROOT / "outputs/b396_mujoco/b396_27_pose_decomposition"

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
    first_hold_step = None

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

                if first_hold_step is None:
                    first_hold_step = step + 1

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

                relative_pos = gR.T @ (op - gp)

                records.append({
                    "step": int(info["step_index"]),
                    "gripper_world_mm": (
                        gp * 1000.0
                    ).tolist(),
                    "object_world_mm": (
                        op * 1000.0
                    ).tolist(),
                    "relative_local_mm": (
                        relative_pos * 1000.0
                    ).tolist(),
                    "object_dz_mm": float(
                        info["object_dz_mm"]
                    ),
                    "clearance_mm": float(
                        info["clearance_mm"]
                    ),
                    "dual_contact": bool(
                        info["dual_contact"]
                    ),
                })

            if terminated or truncated:
                break

        assert len(records) == 200
        assert first_hold_step == 1201

        gp = np.asarray(
            [r["gripper_world_mm"] for r in records],
            dtype=np.float64,
        )

        op = np.asarray(
            [r["object_world_mm"] for r in records],
            dtype=np.float64,
        )

        rel = np.asarray(
            [r["relative_local_mm"] for r in records],
            dtype=np.float64,
        )

        gripper_delta = gp[-1] - gp[0]
        object_delta = op[-1] - op[0]
        relative_delta = rel[-1] - rel[0]

        result = {
            "x_mm": x,
            "seed": seed,
            "first_hold_step": first_hold_step,
            "hold_frames": len(records),
            "gripper_world_delta_mm": (
                gripper_delta.tolist()
            ),
            "object_world_delta_mm": (
                object_delta.tolist()
            ),
            "relative_local_delta_mm": (
                relative_delta.tolist()
            ),
            "relative_local_abs_delta_mm": (
                np.abs(relative_delta).tolist()
            ),
            "relative_local_total_mm": float(
                np.linalg.norm(relative_delta)
            ),
            "gripper_world_total_mm": float(
                np.linalg.norm(gripper_delta)
            ),
            "object_world_total_mm": float(
                np.linalg.norm(object_delta)
            ),
            "max_slip_mm": float(
                info["max_slip_mm"]
            ),
            "hold_ratio": float(
                info["hold_success_ratio"]
            ),
            "total_reward": total_reward,
            "records": records,
        }

        return result

    finally:
        env.close()


results = []

print(
    "========== B396.27 POSE DECOMPOSITION ==========",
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

    print(
        "GRIPPER_WORLD_DELTA_MM:",
        np.round(
            result["gripper_world_delta_mm"], 6
        ).tolist(),
        flush=True,
    )

    print(
        "OBJECT_WORLD_DELTA_MM:",
        np.round(
            result["object_world_delta_mm"], 6
        ).tolist(),
        flush=True,
    )

    print(
        "RELATIVE_LOCAL_DELTA_MM:",
        np.round(
            result["relative_local_delta_mm"], 6
        ).tolist(),
        flush=True,
    )

    print(
        "RELATIVE_LOCAL_ABS_DELTA_MM:",
        np.round(
            result["relative_local_abs_delta_mm"], 6
        ).tolist(),
        flush=True,
    )

    print(
        "RELATIVE_LOCAL_TOTAL_MM:",
        round(
            result["relative_local_total_mm"], 6
        ),
        flush=True,
    )

    print(
        "MAX_SLIP_MM:",
        round(
            result["max_slip_mm"], 6
        ),
        flush=True,
    )

    print(
        "HOLD_RATIO:",
        result["hold_ratio"],
        flush=True,
    )

assert sha256(MODEL_PATH) == EXPECTED_HASH

OUT.mkdir(parents=True, exist_ok=True)

path = OUT / "B396_27_RESULTS.json"

path.write_text(
    json.dumps(
        {
            "experiment": "B396.27",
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
print("========== B396.27 SUMMARY ==========")
print("TRAJECTORIES:", len(results))
print("HOLD_FRAMES:", sum(
    r["hold_frames"] for r in results
))
print("MODEL_HASH_VERIFIED: True")
print("ACTIVE_SCALE: 0.0")
print("TRAINING_STARTED: False")
print("RESULT_FILE:", path)
print("B396.27 POSE DECOMPOSITION COMPLETE")
