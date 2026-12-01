import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

ROOT = Path.cwd()
OUT = ROOT / "outputs/b396_mujoco/b396_24_sensitivity"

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

POSITIONS = [
    (13.25, 40003),
    (14.25, 40004),
]

MODES = ["BASELINE"] + [
    f"ZERO_DIM{i}" for i in range(6)
]


def run_episode(mode, x, seed):

    env = RewardV3Wrapper(RandomizedSO101Env())

    total_reward = 0.0
    modified_steps = 0
    first_hold_step = None
    steps = 0
    final_info = None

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

            # 仅在已验证的保持阶段修改动作。
            # 当前环境保持阶段为最后200步。
            if step >= 1200 and mode != "BASELINE":
                dim = int(mode.replace("ZERO_DIM", ""))
                action[dim] = 0.0
                modified_steps += 1

            obs, reward, terminated, truncated, info = (
                env.step(action)
            )

            assert np.isfinite(obs).all()
            assert np.isfinite(reward)

            total_reward += float(reward)
            steps += 1
            final_info = info

            if env.hold_count == 1 and first_hold_step is None:
                first_hold_step = step + 1

            if terminated or truncated:
                break

        assert steps == 1400
        assert env.hold_count == 200
        assert first_hold_step == 1201, (
            f"UNEXPECTED_HOLD_START: {first_hold_step}"
        )

        if mode == "BASELINE":
            assert modified_steps == 0
        else:
            assert modified_steps == 200

        return {
            "mode": mode,
            "x_mm": x,
            "seed": seed,
            "steps": steps,
            "hold_frames": int(env.hold_count),
            "first_hold_step": first_hold_step,
            "modified_steps": modified_steps,
            "success": bool(
                final_info["episode_screen_pass"]
            ),
            "hold_ratio": float(
                final_info["hold_success_ratio"]
            ),
            "max_slip_mm": float(
                final_info["max_slip_mm"]
            ),
            "max_rotation_deg": float(
                final_info["max_rotation_deg"]
            ),
            "collision_frames": int(
                final_info["collision_frames"]
            ),
            "total_reward": total_reward,
        }

    finally:
        env.close()


results = []

print(
    "========== B396.24 SIX-DIM SENSITIVITY ==========",
    flush=True,
)

for mode in MODES:

    for x, seed in POSITIONS:

        result = run_episode(mode, x, seed)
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

path = OUT / "B396_24_RESULTS.json"

path.write_text(
    json.dumps(
        {
            "experiment": "B396.24",
            "model": "B394",
            "modes": MODES,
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
print("========== B396.24 SUMMARY ==========")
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
print("B396.24 SENSITIVITY COMPLETE")
