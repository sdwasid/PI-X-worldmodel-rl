import os
import sys
import json
import hashlib
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

ROOT = Path.cwd()
OUT = ROOT / "outputs/b396_mujoco/b396_34_hold_scale"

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


def run_episode(x_mm, seed, hold_scale):

    env = RewardV3Wrapper(RandomizedSO101Env())

    total_reward = 0.0
    hold_records = []

    try:
        obs, _ = env.reset(
            seed=seed,
            options={"xy_mm": [float(x_mm), 0.0]},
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

            # 保持前1200步完全使用原始B394动作。
            # 仅保持阶段缩放PPO残差。
            if step >= 1200:
                action = action * hold_scale

            obs, reward, terminated, truncated, info = (
                env.step(action)
            )

            total_reward += float(reward)

            if env.hold_count > 0:

                pos, R = env.relative_pose()

                if env.reference_pos is None:
                    raise RuntimeError(
                        "HOLD_REFERENCE_MISSING"
                    )

                slip_mm = float(
                    np.linalg.norm(
                        pos - env.reference_pos
                    ) * 1000.0
                )

                relative_R = env.reference_R.T @ R

                cosine = np.clip(
                    (np.trace(relative_R) - 1.0) / 2.0,
                    -1.0,
                    1.0,
                )

                rotation_deg = float(
                    np.degrees(np.arccos(cosine))
                )

                hold_records.append({
                    "step": int(info["step_index"]),
                    "slip_mm": slip_mm,
                    "rotation_deg": rotation_deg,
                    "object_dz_mm": float(
                        info["object_dz_mm"]
                    ),
                    "clearance_mm": float(
                        info["clearance_mm"]
                    ),
                })

            if terminated or truncated:
                break

        assert len(hold_records) == 200

        result = {
            "x_mm": x_mm,
            "seed": seed,
            "hold_scale": hold_scale,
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
            "hold_records": hold_records,
        }

        return result

    finally:
        env.close()


scales = [
    ("BASELINE", 1.00),
    ("HOLD_095", 0.95),
    ("HOLD_105", 1.05),
    ("HOLD_110", 1.10),
]

positions = [
    (13.25, 40003),
    (14.25, 40004),
]

results = []

print(
    "========== B396.34 HOLD SCALE A/B ==========",
    flush=True
)

for mode, scale in scales:

    for x, seed in positions:

        result = run_episode(
            x_mm=x,
            seed=seed,
            hold_scale=scale,
        )

        result["mode"] = mode
        results.append(result)

        print(
            f"MODE={mode} "
            f"X={x:+.2f}mm "
            f"SUCCESS={result['success']} "
            f"HOLD={result['hold_ratio']:.3f} "
            f"SLIP={result['max_slip_mm']:.6f} "
            f"ROT={result['max_rotation_deg']:.6f} "
            f"COLLISION={result['collision_frames']} "
            f"REWARD={result['total_reward']:.4f}",
            flush=True
        )

assert sha256(MODEL_PATH) == EXPECTED_HASH

OUT.mkdir(parents=True, exist_ok=True)

path = OUT / "B396_34_RESULTS.json"

path.write_text(
    json.dumps(
        {
            "experiment": "B396.34",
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
print("========== B396.34 SUMMARY ==========")

for mode, scale in scales:

    subset = [
        r for r in results
        if r["mode"] == mode
    ]

    success_count = sum(
        r["success"] for r in subset
    )

    print(
        f"{mode}: "
        f"SUCCESS={success_count}/{len(subset)} "
        f"MEAN_HOLD={np.mean([r['hold_ratio'] for r in subset]):.4f} "
        f"MEAN_SLIP={np.mean([r['max_slip_mm'] for r in subset]):.6f}",
        flush=True
    )

print("TRAJECTORIES:", len(results))
print("MODEL_HASH_VERIFIED: True")
print("ACTIVE_SCALE: 0.0")
print("TRAINING_STARTED: False")
print("RESULT_FILE:", path)
print("B396.34 HOLD SCALE A/B COMPLETE")
