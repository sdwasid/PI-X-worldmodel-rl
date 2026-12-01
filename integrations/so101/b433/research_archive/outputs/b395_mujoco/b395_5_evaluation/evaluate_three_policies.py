import os
import sys
import json
import hashlib
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path.cwd()
OUT = ROOT / "outputs/b395_mujoco/b395_5_evaluation"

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
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

assert sha256(OLD_PATH) == EXPECTED_OLD
assert sha256(NEW_PATH) == EXPECTED_NEW

old_model = PPO.load(str(OLD_PATH), device="cpu")
new_model = PPO.load(str(NEW_PATH), device="cpu")

env = RewardV3Wrapper(RandomizedSO101Env())

policies = {
    "ZERO": None,
    "B394_PPO": old_model,
    "B395_PPO": new_model,
}

seeds = list(range(20000, 20020))

results = []

print("========== B395.5.1 EVALUATION ==========")
print("SEEDS:", seeds[0], seeds[-1])
print("POLICIES:", list(policies))
print("TOTAL_ROLLOUTS:", len(seeds) * len(policies))

for seed in seeds:

    reference_xy = None

    for policy_name, model in policies.items():

        obs, reset_info = env.reset(seed=seed)

        xy = np.array([
            reset_info["dx_mm"],
            reset_info["dy_mm"],
        ])

        if reference_xy is None:
            reference_xy = xy
        else:
            assert np.array_equal(
                xy,
                reference_xy,
            ), "INITIAL_POSITION_MISMATCH"

        total_reward = 0.0
        max_dz = float("-inf")
        max_clearance = float("-inf")
        unexpected_frames = 0
        dual_frames = 0
        hold_dual_frames = 0
        hold_table_free_frames = 0
        hold_frames = 0
        final_info = {}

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

            dz = float(
                info.get("object_dz_mm", 0.0)
            )

            clearance = float(
                info.get("clearance_mm", 0.0)
            )

            max_dz = max(max_dz, dz)
            max_clearance = max(
                max_clearance,
                clearance,
            )

            if info.get("unexpected_contacts", 0) > 0:
                unexpected_frames += 1

            if info.get("dual_contact", False):
                dual_frames += 1

            # 与B394保持阶段定义一致：
            # 1400步中的最后200步。
            if step >= 1200:
                hold_frames += 1

                if info.get("dual_contact", False):
                    hold_dual_frames += 1

                if info.get("table_free", False):
                    hold_table_free_frames += 1

            final_info = info

            if terminated or truncated:
                break

        hold_dual_ratio = (
            hold_dual_frames / hold_frames
            if hold_frames else 0.0
        )

        hold_table_free_ratio = (
            hold_table_free_frames / hold_frames
            if hold_frames else 0.0
        )

        # 仅为初步几何代理指标，不等于B394完整成功判据。
        geometry_proxy_pass = (
            step + 1 == 1400
            and hold_dual_ratio >= 0.99
            and hold_table_free_ratio >= 0.99
            and float(
                final_info.get("object_dz_mm", 0.0)
            ) >= 10.0
            and float(
                final_info.get("clearance_mm", 0.0)
            ) >= 5.0
            and unexpected_frames == 0
        )

        row = {
            "seed": seed,
            "policy": policy_name,
            "dx_mm": float(xy[0]),
            "dy_mm": float(xy[1]),
            "steps": step + 1,
            "total_reward": total_reward,
            "final_dz_mm": float(
                final_info.get("object_dz_mm", 0.0)
            ),
            "final_clearance_mm": float(
                final_info.get("clearance_mm", 0.0)
            ),
            "max_dz_mm": max_dz,
            "max_clearance_mm": max_clearance,
            "hold_dual_ratio": hold_dual_ratio,
            "hold_table_free_ratio": hold_table_free_ratio,
            "unexpected_frames": unexpected_frames,
            "geometry_proxy_pass": geometry_proxy_pass,
        }

        results.append(row)

        print(
            f"SEED={seed}",
            f"POLICY={policy_name}",
            f"XY=({xy[0]:+.2f},{xy[1]:+.2f})",
            f"REWARD={total_reward:.3f}",
            f"DZ={row['final_dz_mm']:.3f}",
            f"HOLD={hold_dual_ratio:.3f}",
            f"UNEXPECTED={unexpected_frames}",
            f"PROXY_PASS={geometry_proxy_pass}",
        )

summary = {}

for name in policies:

    subset = [
        r for r in results
        if r["policy"] == name
    ]

    summary[name] = {
        "episodes": len(subset),
        "mean_reward": float(
            np.mean([
                r["total_reward"]
                for r in subset
            ])
        ),
        "mean_final_dz_mm": float(
            np.mean([
                r["final_dz_mm"]
                for r in subset
            ])
        ),
        "geometry_proxy_passes": sum(
            r["geometry_proxy_pass"]
            for r in subset
        ),
        "unexpected_contact_episodes": sum(
            r["unexpected_frames"] > 0
            for r in subset
        ),
    }

output = OUT / "B395_5_1_RESULTS.json"

output.write_text(
    json.dumps(
        {
            "stage": "B395.5.1",
            "seed_range": [20000, 20019],
            "metric_note": (
                "geometry_proxy_pass is not the full "
                "B394 RewardV3 success criterion"
            ),
            "summary": summary,
            "results": results,
        },
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)

env.close()

print()
print("========== B395.5.1 SUMMARY ==========")

for name, data in summary.items():
    print(
        name,
        f"PROXY_PASS={data['geometry_proxy_passes']}/20",
        f"MEAN_REWARD={data['mean_reward']:.4f}",
        f"MEAN_DZ={data['mean_final_dz_mm']:.4f}",
        f"UNEXPECTED_EP={data['unexpected_contact_episodes']}",
    )

print("MODEL_FILES_INTACT:", (
    sha256(OLD_PATH) == EXPECTED_OLD
    and sha256(NEW_PATH) == EXPECTED_NEW
))
print("TRAINING_STARTED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("B395.5.1 COMPLETE")
