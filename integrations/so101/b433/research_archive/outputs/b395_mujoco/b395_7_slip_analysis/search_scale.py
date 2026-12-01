import os
import sys
import json
import hashlib
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path.cwd()

OUT = ROOT / "outputs/b395_mujoco/b395_7_slip_analysis"

sys.path.insert(
    0,
    str(ROOT / "outputs/b395_mujoco/b395_2_random_reset"),
)

sys.path.insert(
    0,
    str(ROOT / "outputs/b394_mujoco/b394_3_reward_validation"),
)

sys.path.insert(
    0,
    str(ROOT / "outputs/b394_mujoco/b394_4_ppo_training"),
)

from randomized_env import RandomizedSO101Env
from reward_v3_wrapper import RewardV3Wrapper

MODELS = {
    "B394_PPO": (
        ROOT
        / "outputs/b394_mujoco/b394_4_ppo_training"
        / "B394_4_1_PPO.zip"
    ),
    "B395_PPO": (
        ROOT
        / "outputs/b395_mujoco/b395_4_training"
        / "B395_4_3_RANDOM_PPO.zip"
    ),
}

EXPECTED_SHA = {
    "B394_PPO": (
        "2ceb3176d93e739e5d993b95780b10"
        "c270b798e202d75aba8fb9d8b7eae38e84"
    ),
    "B395_PPO": (
        "4130c7b7d799b98c056711cd835a490"
        "77a6b4c53c6a2acf7f354a1bbc17610c7"
    ),
}


def sha256(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


for name, path in MODELS.items():
    assert sha256(path) == EXPECTED_SHA[name], (
        f"MODEL_SHA_MISMATCH: {name}"
    )


def rollout(policy, scale, model=None):

    env = RewardV3Wrapper(
        RandomizedSO101Env()
    )

    try:
        obs, reset_info = env.reset(
            seed=30000,
            options={"xy_mm": [13.0, 0.0]},
        )

        assert abs(reset_info["dx_mm"] - 13.0) < 1e-6
        assert abs(reset_info["dy_mm"]) < 1e-6

        total_reward = 0.0
        final_info = None

        for step in range(1400):

            if model is None:
                action = np.zeros(
                    6,
                    dtype=np.float32,
                )
            else:
                action, _ = model.predict(
                    obs,
                    deterministic=True,
                )

                action = np.asarray(
                    action,
                    dtype=np.float32,
                ) * scale

            obs, reward, terminated, truncated, info = (
                env.step(action)
            )

            total_reward += float(reward)

            if terminated or truncated:
                final_info = dict(info)
                break

        assert final_info is not None
        assert step + 1 == 1400

        return {
            "policy": policy,
            "scale": scale,
            "screen_pass": bool(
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

print("========== B395.7.5 RESIDUAL ABLATION ==========")

# ZERO baseline already evaluated in B395.7.5

models = {
    name: PPO.load(str(path), device="cpu")
    for name, path in MODELS.items()
}

for name, model in models.items():

    if name != "B395_PPO":
        continue

    for scale in (
        0.40,
        0.45,
        0.50,
        0.55,
        0.60,
        0.65,
        0.70,
    ):

        r = rollout(
            name,
            scale,
            model,
        )

        results.append(r)

for r in results:

    print(
        f"POLICY={r['policy']}",
        f"SCALE={r['scale']:.2f}",
        f"PASS={r['screen_pass']}",
        f"HOLD={r['hold_ratio']:.4f}",
        f"SLIP={r['max_slip_mm']:.6f}mm",
        f"ROT={r['max_rotation_deg']:.6f}deg",
        f"COLLISION={r['collision_frames']}",
        f"REWARD={r['total_reward']:.4f}",
    )

output = OUT / "B395_7_5_RESULTS.json"

output.write_text(
    json.dumps(
        {
            "stage": "B395.7.5",
            "position": [13.0, 0.0],
            "results": results,
        },
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)

print()
print("========== B395.7.5 SUMMARY ==========")

successful = [
    r for r in results
    if r["screen_pass"]
]

print("TOTAL_ROLLOUTS:", len(results))
print("SUCCESSFUL_CONFIGS:", len(successful))

for r in successful:
    print(
        "SUCCESS:",
        r["policy"],
        f"SCALE={r['scale']:.2f}",
        f"SLIP={r['max_slip_mm']:.6f}mm",
    )

print("RESULT_FILE:", output)
print("MODEL_FILES_INTACT: True")
print("TRAINING_STARTED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("B395.7.5 COMPLETE")
