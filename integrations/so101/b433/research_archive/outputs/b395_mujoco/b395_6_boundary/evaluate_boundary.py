import os
import sys
import json
import hashlib
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path.cwd()
OUT = ROOT / "outputs/b395_mujoco/b395_6_boundary"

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

OLD_PATH = (
    ROOT / "outputs/b394_mujoco/b394_4_ppo_training"
    / "B394_4_1_PPO.zip"
)
NEW_PATH = (
    ROOT / "outputs/b395_mujoco/b395_4_training"
    / "B395_4_3_RANDOM_PPO.zip"
)

EXPECTED_OLD = (
    "2ceb3176d93e739e5d993b95780b10"
    "c270b798e202d75aba8fb9d8b7eae38e84"
)
EXPECTED_NEW = (
    "4130c7b7d799b98c056711cd835a490"
    "77a6b4c53c6a2acf7f354a1bbc17610c7"
)

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

assert sha256(OLD_PATH) == EXPECTED_OLD
assert sha256(NEW_PATH) == EXPECTED_NEW

old_model = PPO.load(str(OLD_PATH), device="cpu")
new_model = PPO.load(str(NEW_PATH), device="cpu")

policies = {
    "ZERO": None,
    "B394_PPO": old_model,
    "B395_PPO": new_model,
}

positions = [
    ("X_PLUS_10", 10.0, 0.0),
    ("X_MINUS_10", -10.0, 0.0),
    ("Y_PLUS_10", 0.0, 10.0),
    ("X_PLUS_15", 15.0, 0.0),
    ("X_MINUS_15", -15.0, 0.0),
    ("Y_PLUS_15", 0.0, 15.0),
]

results = []

print("========== B395.6.2 BOUNDARY EVALUATION ==========")
print("POSITIONS:", len(positions))
print("POLICIES:", len(policies))
print("TOTAL_ROLLOUTS:", len(positions) * len(policies))

for position_name, dx, dy in positions:

    for policy_name, model in policies.items():

        env = RewardV3Wrapper(RandomizedSO101Env())

        try:
            obs, reset_info = env.reset(
                seed=30000,
                options={"xy_mm": [dx, dy]},
            )

            assert abs(reset_info["dx_mm"] - dx) < 1e-6
            assert abs(reset_info["dy_mm"] - dy) < 1e-6

            total_reward = 0.0
            final_info = None

            for step in range(1400):

                if model is None:
                    action = np.zeros(6, dtype=np.float32)
                else:
                    action, _ = model.predict(
                        obs,
                        deterministic=True,
                    )

                obs, reward, terminated, truncated, info = (
                    env.step(action)
                )

                assert np.isfinite(reward)
                assert np.isfinite(obs).all()

                total_reward += float(reward)

                if terminated or truncated:
                    final_info = dict(info)
                    break

            assert final_info is not None
            assert step + 1 == 1400

            required = (
                "episode_screen_pass",
                "hold_success_ratio",
                "collision_frames",
                "max_slip_mm",
                "max_rotation_deg",
                "object_dz_mm",
                "clearance_mm",
            )

            assert all(k in final_info for k in required)

            row = {
                "position": position_name,
                "dx_mm": dx,
                "dy_mm": dy,
                "policy": policy_name,
                "screen_pass": bool(
                    final_info["episode_screen_pass"]
                ),
                "total_reward": float(total_reward),
                "hold_ratio": float(
                    final_info["hold_success_ratio"]
                ),
                "collision_frames": int(
                    final_info["collision_frames"]
                ),
                "max_slip_mm": float(
                    final_info["max_slip_mm"]
                ),
                "max_rotation_deg": float(
                    final_info["max_rotation_deg"]
                ),
                "final_dz_mm": float(
                    final_info["object_dz_mm"]
                ),
                "final_clearance_mm": float(
                    final_info["clearance_mm"]
                ),
            }

            results.append(row)

            print(
                f"POSITION={position_name}",
                f"POLICY={policy_name}",
                f"PASS={row['screen_pass']}",
                f"REWARD={row['total_reward']:.3f}",
                f"HOLD={row['hold_ratio']:.4f}",
                f"SLIP={row['max_slip_mm']:.4f}mm",
                f"ROT={row['max_rotation_deg']:.4f}deg",
                f"COLLISION={row['collision_frames']}",
            )

        finally:
            env.close()


summary = {}

for name in policies:
    subset = [
        r for r in results
        if r["policy"] == name
    ]

    summary[name] = {
        "screen_passes": sum(
            r["screen_pass"] for r in subset
        ),
        "episodes": len(subset),
        "mean_reward": float(np.mean([
            r["total_reward"] for r in subset
        ])),
        "mean_hold_ratio": float(np.mean([
            r["hold_ratio"] for r in subset
        ])),
        "max_slip_mm": max(
            r["max_slip_mm"] for r in subset
        ),
        "max_rotation_deg": max(
            r["max_rotation_deg"] for r in subset
        ),
        "collision_episodes": sum(
            r["collision_frames"] > 0
            for r in subset
        ),
    }

new_success = 0
regressions = 0

for position_name, _, _ in positions:

    old = next(
        r for r in results
        if r["position"] == position_name
        and r["policy"] == "B394_PPO"
    )

    new = next(
        r for r in results
        if r["position"] == position_name
        and r["policy"] == "B395_PPO"
    )

    if new["screen_pass"] and not old["screen_pass"]:
        new_success += 1

    if old["screen_pass"] and not new["screen_pass"]:
        regressions += 1

output = OUT / "B395_6_2_RESULTS.json"

output.write_text(
    json.dumps(
        {
            "stage": "B395.6.2",
            "positions": positions,
            "summary": summary,
            "new_success_vs_b394": new_success,
            "regressions_vs_b394": regressions,
            "results": results,
        },
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)

print()
print("========== B395.6.2 SUMMARY ==========")

for name, data in summary.items():
    print(
        name,
        f"SCREEN_PASS={data['screen_passes']}/6",
        f"MEAN_REWARD={data['mean_reward']:.4f}",
        f"MEAN_HOLD={data['mean_hold_ratio']:.4f}",
        f"MAX_SLIP={data['max_slip_mm']:.4f}mm",
        f"MAX_ROT={data['max_rotation_deg']:.4f}deg",
        f"COLLISION_EP={data['collision_episodes']}",
    )

print("NEW_SUCCESS_VS_B394:", new_success)
print("REGRESSIONS_VS_B394:", regressions)
print(
    "MODEL_FILES_INTACT:",
    sha256(OLD_PATH) == EXPECTED_OLD
    and sha256(NEW_PATH) == EXPECTED_NEW,
)
print("RESULT_FILE:", output)
print("TRAINING_STARTED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("B395.6.2 COMPLETE")
