import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

ROOT = Path.cwd()
OUT = ROOT / "outputs/b396_mujoco/b396_22_dim3_ablation"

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
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


assert MODEL_PATH.is_file()
assert sha256(MODEL_PATH) == EXPECTED_HASH

model = PPO.load(
    str(MODEL_PATH),
    device="cpu",
)

MODES = {
    "BASELINE": 1.0,
    "ZERO_DIM3": 0.0,
    "HALF_DIM3": 0.5,
    "FLIP_DIM3": -1.0,
}

POSITIONS = [
    (13.25, 40003),
    (14.25, 40004),
]


def run_episode(mode, factor, x, seed):

    env = RewardV3Wrapper(RandomizedSO101Env())

    total_reward = 0.0
    action_modified_steps = 0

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
            ).copy()

            assert action.shape == (6,)
            assert np.isfinite(action).all()

            # 只对第4维进行消融。
            if mode != "BASELINE":
                action[3] *= factor
                action_modified_steps += 1

            obs, reward, terminated, truncated, info = (
                env.step(action)
            )

            assert np.isfinite(obs).all()
            assert np.isfinite(reward)

            total_reward += float(reward)

            if terminated or truncated:
                break

        return {
            "mode": mode,
            "factor": factor,
            "x_mm": x,
            "seed": seed,
            "steps": int(info["step_index"]),
            "modified_steps": action_modified_steps,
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
            "total_reward": total_reward,
        }

    finally:
        env.close()


results = []

print(
    "========== B396.22 DIM3 ABLATION ==========",
    flush=True,
)

for mode, factor in MODES.items():

    for x, seed in POSITIONS:

        result = run_episode(
            mode,
            factor,
            x,
            seed,
        )

        results.append(result)

        print(
            f"MODE={mode} "
            f"X={x:+.2f}mm "
            f"SUCCESS={result['success']} "
            f"HOLD={result['hold_ratio']:.3f} "
            f"SLIP={result['max_slip_mm']:.6f} "
            f"REWARD={result['total_reward']:.4f}",
            flush=True,
        )

assert sha256(MODEL_PATH) == EXPECTED_HASH

OUT.mkdir(parents=True, exist_ok=True)

path = OUT / "B396_22_RESULTS.json"

path.write_text(
    json.dumps(
        {
            "experiment": "B396.22",
            "model": "B394",
            "ablation_dimension": 3,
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
print("========== B396.22 SUMMARY ==========")
print("EXPERIMENT_GROUPS:", len(MODES))
print("TRAJECTORIES:", len(results))
print(
    "SUCCESS_COUNT:",
    sum(r["success"] for r in results),
)
print("MODEL_HASH_VERIFIED: True")
print("ACTIVE_SCALE: 0.0")
print("TRAINING_STARTED: False")
print("RESULT_FILE:", path)
print("B396.22 ABLATION COMPLETE")
