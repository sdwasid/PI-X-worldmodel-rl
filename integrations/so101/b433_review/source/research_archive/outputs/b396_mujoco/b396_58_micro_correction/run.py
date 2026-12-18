import os
import sys
import json
import hashlib
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

ROOT = Path.cwd()
OUT = ROOT / "outputs/b396_mujoco/b396_58_micro_correction"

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

assert sha256(MODEL_PATH) == EXPECTED_HASH

policy = PPO.load(str(MODEL_PATH), device="cpu")

CONDITIONS = {
    "BASELINE": 0.0,
    "CORRECTION_NEG": -0.02,
    "CORRECTION_POS": 0.02,
}

CASES = [
    (13.25, 40003),
    (14.25, 40004),
]


def run_episode(x_mm, seed, correction):

    env = RewardV3Wrapper(RandomizedSO101Env())

    try:
        obs, _ = env.reset(
            seed=seed,
            options={"xy_mm": [float(x_mm), 0.0]},
        )

        hold_start = 1400 - 200

        for step in range(1400):

            action, _ = policy.predict(
                obs,
                deterministic=True,
            )

            action = np.asarray(
                action,
                dtype=np.float64,
            ).copy()

            if step >= hold_start:
                action[4] = np.clip(
                    action[4] + correction,
                    -1.0,
                    1.0,
                )

            obs, reward, terminated, truncated, info = (
                env.step(action)
            )

            if terminated or truncated:
                break

        assert env.hold_count == 200

        return {
            "x_mm": x_mm,
            "seed": seed,
            "success": bool(info["episode_screen_pass"]),
            "hold_ratio": float(info["hold_success_ratio"]),
            "max_slip_mm": float(info["max_slip_mm"]),
            "max_rotation_deg": float(info["max_rotation_deg"]),
            "collision_frames": int(info["collision_frames"]),
            "object_dz_mm": float(info["object_dz_mm"]),
            "clearance_mm": float(info["clearance_mm"]),
        }

    finally:
        env.close()


print("========== B396.58 MICRO CORRECTION ==========", flush=True)

results = []

for condition, correction in CONDITIONS.items():

    print()
    print("CONDITION:", condition, flush=True)

    for x_mm, seed in CASES:

        result = run_episode(
            x_mm,
            seed,
            correction,
        )

        result["condition"] = condition
        result["correction"] = correction

        results.append(result)

        print(
            f"X={x_mm:+.2f}mm "
            f"SUCCESS={result['success']} "
            f"HOLD={result['hold_ratio']:.3f} "
            f"SLIP={result['max_slip_mm']:.6f} "
            f"ROT={result['max_rotation_deg']:.6f} "
            f"HEIGHT={result['object_dz_mm']:.6f} "
            f"COLLISION={result['collision_frames']}",
            flush=True,
        )

assert sha256(MODEL_PATH) == EXPECTED_HASH

OUT.mkdir(parents=True, exist_ok=True)

path = OUT / "B396_58_RESULTS.json"

path.write_text(
    json.dumps(
        {
            "experiment": "B396.58",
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
print("========== B396.58 SUMMARY ==========")

for condition in CONDITIONS:

    subset = [
        r for r in results
        if r["condition"] == condition
    ]

    print(
        condition,
        "SUCCESS=",
        sum(r["success"] for r in subset),
        "/",
        len(subset),
        "MEAN_SLIP_MM=",
        round(
            float(np.mean([
                r["max_slip_mm"] for r in subset
            ])),
            6,
        ),
        "MEAN_HOLD=",
        round(
            float(np.mean([
                r["hold_ratio"] for r in subset
            ])),
            6,
        ),
    )

print("MODEL_HASH_VERIFIED: True")
print("ACTIVE_SCALE: 0.0")
print("TRAINING_STARTED: False")
print("HARDWARE_DEPLOYMENT_ALLOWED: False")
print("RESULT_FILE:", path)
print("B396.58 MICRO CORRECTION COMPLETE")
