import os
import sys
import json
import hashlib
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

ROOT = Path.cwd()
OUT = ROOT / "outputs/b396_mujoco/b396_35_feedback"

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


def run_episode(x_mm, seed, gain):

    env = RewardV3Wrapper(RandomizedSO101Env())

    total_reward = 0.0
    reference_y = None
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
            ).copy()

            correction = 0.0
            error_y_mm = 0.0

            if step >= 1200:

                relative_pos, _ = env.relative_pose()

                current_y = float(
                    relative_pos[1] * 1000.0
                )

                if reference_y is None:
                    reference_y = current_y

                error_y_mm = (
                    current_y - reference_y
                )

                correction = float(
                    np.clip(
                        -gain * error_y_mm,
                        -0.02,
                        0.02,
                    )
                )

                # 探索性反馈：
                # 暂时作用于动作索引1。
                # 尚未证明其对应局部Y方向。
                action[1] += correction

            obs, reward, terminated, truncated, info = (
                env.step(action)
            )

            total_reward += float(reward)

            if env.hold_count > 0:

                pos, R = env.relative_pose()

                slip_mm = float(
                    np.linalg.norm(
                        pos - env.reference_pos
                    ) * 1000.0
                )

                hold_records.append({
                    "step": int(info["step_index"]),
                    "error_y_mm": error_y_mm,
                    "correction": correction,
                    "slip_mm": slip_mm,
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

        return {
            "x_mm": x_mm,
            "seed": seed,
            "gain": gain,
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
            "max_abs_correction": float(
                max(
                    abs(r["correction"])
                    for r in hold_records
                )
            ),
            "hold_records": hold_records,
        }

    finally:
        env.close()


modes = [
    ("BASELINE", 0.00),
    ("FEEDBACK_001", 0.01),
    ("FEEDBACK_003", 0.03),
    ("FEEDBACK_005", 0.05),
]

positions = [
    (13.25, 40003),
    (14.25, 40004),
]

results = []

print(
    "========== B396.35 FEEDBACK TEST ==========",
    flush=True,
)

for mode, gain in modes:

    for x, seed in positions:

        result = run_episode(
            x_mm=x,
            seed=seed,
            gain=gain,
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
            f"MAX_CORRECTION={result['max_abs_correction']:.6f} "
            f"REWARD={result['total_reward']:.4f}",
            flush=True,
        )

assert sha256(MODEL_PATH) == EXPECTED_HASH

OUT.mkdir(parents=True, exist_ok=True)

path = OUT / "B396_35_RESULTS.json"

path.write_text(
    json.dumps(
        {
            "experiment": "B396.35",
            "model": "B394",
            "results": results,
            "model_hash_verified": True,
            "active_scale": 0.0,
            "training_started": False,
            "oracle_feedback": True,
            "hardware_deployment_allowed": False,
        },
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)

print()
print("========== B396.35 SUMMARY ==========")

for mode, gain in modes:

    subset = [
        r for r in results
        if r["mode"] == mode
    ]

    print(
        f"{mode}: "
        f"SUCCESS={sum(r['success'] for r in subset)}/{len(subset)} "
        f"MEAN_HOLD={np.mean([r['hold_ratio'] for r in subset]):.4f} "
        f"MEAN_SLIP={np.mean([r['max_slip_mm'] for r in subset]):.6f}",
        flush=True,
    )

print("TRAJECTORIES:", len(results))
print("MODEL_HASH_VERIFIED: True")
print("ACTIVE_SCALE: 0.0")
print("TRAINING_STARTED: False")
print("ORACLE_FEEDBACK: True")
print("HARDWARE_DEPLOYMENT_ALLOWED: False")
print("RESULT_FILE:", path)
print("B396.35 FEEDBACK TEST COMPLETE")
