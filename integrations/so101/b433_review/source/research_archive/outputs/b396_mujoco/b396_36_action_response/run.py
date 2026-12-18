import os
import sys
import json
import hashlib
from pathlib import Path

import numpy as np
import mujoco
from stable_baselines3 import PPO

ROOT = Path.cwd()
OUT = ROOT / "outputs/b396_mujoco/b396_36_action_response"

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

policy = PPO.load(
    str(MODEL_PATH),
    device="cpu",
)


def relative_position(env):

    base = env.env
    d = base.data

    gp = d.xpos[
        base.gripper_body
    ].copy()

    op = d.xpos[
        base.object_body
    ].copy()

    R = d.xmat[
        base.gripper_body
    ].reshape(3, 3).copy()

    return R.T @ (op - gp)


def make_env(x_mm, seed):

    env = RewardV3Wrapper(
        RandomizedSO101Env()
    )

    obs, _ = env.reset(
        seed=seed,
        options={
            "xy_mm": [float(x_mm), 0.0]
        },
    )

    return env, obs


def rollout_to_probe(x_mm, seed, probe_step=1300):

    env, obs = make_env(x_mm, seed)

    try:
        for step in range(probe_step):

            action, _ = policy.predict(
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

            if terminated or truncated:
                raise RuntimeError(
                    "EPISODE_ENDED_BEFORE_PROBE"
                )

        return relative_position(env)

    finally:
        env.close()


def branch_response(
    x_mm,
    seed,
    action_dim,
    perturbation,
    probe_step=1300,
    horizon=10,
):

    env, obs = make_env(x_mm, seed)

    try:
        for step in range(probe_step):

            action, _ = policy.predict(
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

            if terminated or truncated:
                raise RuntimeError(
                    "EPISODE_ENDED_BEFORE_PROBE"
                )

        start_pos = relative_position(env)

        for _ in range(horizon):

            action, _ = policy.predict(
                obs,
                deterministic=True,
            )

            action = np.asarray(
                action,
                dtype=np.float32,
            ).copy()

            action[action_dim] += perturbation

            obs, reward, terminated, truncated, info = (
                env.step(action)
            )

            if terminated or truncated:
                raise RuntimeError(
                    "BRANCH_TERMINATED"
                )

        end_pos = relative_position(env)

        return (
            end_pos - start_pos
        ) * 1000.0

    finally:
        env.close()


DELTA = 0.02
HORIZON = 10

positions = [
    (13.25, 40003),
    (14.25, 40004),
]

results = []

print(
    "========== B396.36 ACTION RESPONSE ==========",
    flush=True,
)

for x_mm, seed in positions:

    J = np.zeros((3, 6))

    print()
    print(
        f"POSITION_X_MM: +{x_mm:.2f}",
        flush=True,
    )

    for dim in range(6):

        positive = branch_response(
            x_mm=x_mm,
            seed=seed,
            action_dim=dim,
            perturbation=DELTA,
            horizon=HORIZON,
        )

        negative = branch_response(
            x_mm=x_mm,
            seed=seed,
            action_dim=dim,
            perturbation=-DELTA,
            horizon=HORIZON,
        )

        response = (
            positive - negative
        ) / (2.0 * DELTA)

        J[:, dim] = response

        print(
            f"DIM={dim} "
            f"RESPONSE_MM_PER_ACTION="
            f"{np.round(response, 6).tolist()}",
            flush=True,
        )

    U, S, Vt = np.linalg.svd(
        J,
        full_matrices=False,
    )

    print()
    print(
        "RESPONSE_MATRIX_3X6:",
        flush=True,
    )

    for row in J:
        print(
            np.round(row, 6).tolist(),
            flush=True,
        )

    print(
        "SINGULAR_VALUES:",
        np.round(S, 6).tolist(),
        flush=True,
    )

    print(
        "Y_RESPONSE_ROW:",
        np.round(J[1], 6).tolist(),
        flush=True,
    )

    strongest_dim = int(
        np.argmax(np.abs(J[1]))
    )

    print(
        "STRONGEST_Y_DIM:",
        strongest_dim,
        flush=True,
    )

    results.append({
        "x_mm": x_mm,
        "seed": seed,
        "probe_step": 1300,
        "horizon": HORIZON,
        "delta": DELTA,
        "response_matrix_3x6": J.tolist(),
        "singular_values": S.tolist(),
        "strongest_y_dim": strongest_dim,
    })


assert sha256(MODEL_PATH) == EXPECTED_HASH

OUT.mkdir(
    parents=True,
    exist_ok=True,
)

path = OUT / "B396_36_RESULTS.json"

path.write_text(
    json.dumps(
        {
            "experiment": "B396.36",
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
print("========== B396.36 SUMMARY ==========")
print("POSITIONS:", len(results))
print("ACTION_DIMENSIONS:", 6)
print("MODEL_HASH_VERIFIED: True")
print("ACTIVE_SCALE: 0.0")
print("TRAINING_STARTED: False")
print("HARDWARE_DEPLOYMENT_ALLOWED: False")
print("RESULT_FILE:", path)
print("B396.36 ACTION RESPONSE COMPLETE")
