import os
import sys
import json
import hashlib
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path.cwd()

OUT = (
    ROOT
    / "outputs/b395_mujoco/b395_5_evaluation"
)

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
    ROOT
    / "outputs/b394_mujoco/b394_4_ppo_training"
    / "B394_4_1_PPO.zip"
)

NEW_PATH = (
    ROOT
    / "outputs/b395_mujoco/b395_4_training"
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
        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


assert sha256(OLD_PATH) == EXPECTED_OLD
assert sha256(NEW_PATH) == EXPECTED_NEW

old_model = PPO.load(
    str(OLD_PATH),
    device="cpu",
)

new_model = PPO.load(
    str(NEW_PATH),
    device="cpu",
)

policies = {
    "ZERO": None,
    "B394_PPO": old_model,
    "B395_PPO": new_model,
}

seeds = list(range(20000, 20020))

results = []

print("========== B395.5.3 FULL REWARD V3 ==========")
print("SEEDS:", seeds[0], seeds[-1])
print("TOTAL_ROLLOUTS:", len(seeds) * len(policies))
print("ACTIVE_SCALE:", os.environ["ACTIVE_SCALE"])


for seed in seeds:

    reference_xy = None

    for name, model in policies.items():

        # 每条轨迹独立创建环境，避免跨策略状态污染。
        env = RewardV3Wrapper(
            RandomizedSO101Env()
        )

        try:
            obs, reset_info = env.reset(seed=seed)

            xy = np.array(
                [
                    reset_info["dx_mm"],
                    reset_info["dy_mm"],
                ],
                dtype=np.float64,
            )

            if reference_xy is None:
                reference_xy = xy.copy()
            else:
                assert np.array_equal(
                    xy,
                    reference_xy,
                ), "POSITION_MISMATCH"

            total_reward = 0.0
            final_info = None
            completed = False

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

                obs, reward, terminated, truncated, info = (
                    env.step(action)
                )

                assert np.isfinite(reward)
                assert np.isfinite(obs).all()

                total_reward += float(reward)

                if terminated or truncated:
                    final_info = dict(info)
                    completed = True
                    break

            assert completed, (
                f"EPISODE_NOT_FINISHED_{seed}_{name}"
            )

            assert step + 1 == 1400, (
                f"UNEXPECTED_EPISODE_LENGTH_{seed}_{name}"
            )

            required = (
                "episode_screen_pass",
                "hold_success_ratio",
                "collision_frames",
                "max_slip_mm",
                "max_rotation_deg",
                "object_dz_mm",
                "clearance_mm",
            )

            missing = [
                key
                for key in required
                if key not in final_info
            ]

            assert not missing, (
                f"MISSING_FINAL_INFO_{seed}_{name}:"
                f"{missing}"
            )

            row = {
                "seed": seed,
                "policy": name,
                "dx_mm": float(xy[0]),
                "dy_mm": float(xy[1]),
                "steps": step + 1,
                "total_reward": total_reward,
                "episode_screen_pass": bool(
                    final_info["episode_screen_pass"]
                ),
                "hold_success_ratio": float(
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

            assert all(
                np.isfinite(row[k])
                for k in (
                    "total_reward",
                    "hold_success_ratio",
                    "max_slip_mm",
                    "max_rotation_deg",
                    "final_dz_mm",
                    "final_clearance_mm",
                )
            )

            results.append(row)

            print(
                f"SEED={seed}",
                f"POLICY={name}",
                f"PASS={row['episode_screen_pass']}",
                f"HOLD={row['hold_success_ratio']:.4f}",
                f"SLIP={row['max_slip_mm']:.4f}mm",
                f"ROT={row['max_rotation_deg']:.4f}deg",
                f"REWARD={total_reward:.3f}",
            )

        finally:
            env.close()


summary = {}

for name in policies:

    subset = [
        r for r in results
        if r["policy"] == name
    ]

    assert len(subset) == 20

    summary[name] = {
        "episodes": len(subset),
        "screen_passes": sum(
            r["episode_screen_pass"]
            for r in subset
        ),
        "mean_reward": float(
            np.mean([
                r["total_reward"]
                for r in subset
            ])
        ),
        "mean_hold_ratio": float(
            np.mean([
                r["hold_success_ratio"]
                for r in subset
            ])
        ),
        "max_slip_mm": float(
            max(
                r["max_slip_mm"]
                for r in subset
            )
        ),
        "max_rotation_deg": float(
            max(
                r["max_rotation_deg"]
                for r in subset
            )
        ),
        "collision_episodes": sum(
            r["collision_frames"] > 0
            for r in subset
        ),
    }


def by_seed(policy):
    return {
        r["seed"]: r
        for r in results
        if r["policy"] == policy
    }


zero = by_seed("ZERO")
old = by_seed("B394_PPO")
new = by_seed("B395_PPO")

new_success = 0
regressions = 0

for seed in seeds:

    old_ok = old[seed]["episode_screen_pass"]
    new_ok = new[seed]["episode_screen_pass"]

    if new_ok and not old_ok:
        new_success += 1

    if old_ok and not new_ok:
        regressions += 1


output = OUT / "B395_5_3_RESULTS.json"

output.write_text(
    json.dumps(
        {
            "stage": "B395.5.3",
            "seed_range": [20000, 20019],
            "success_definition": (
                "RewardV3 episode_screen_pass"
            ),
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
print("========== B395.5.3 SUMMARY ==========")

for name, data in summary.items():

    print(
        name,
        f"SCREEN_PASS={data['screen_passes']}/20",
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
print("B395.5.3 COMPLETE")
