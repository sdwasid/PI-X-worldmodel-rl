import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

ROOT = Path.cwd()
OUT = ROOT / "outputs/b396_mujoco/b396_20_action_diagnosis"

assert os.environ.get("ACTIVE_SCALE") == "0.0"

for folder in [
    "outputs/b395_mujoco/b395_2_random_reset",
    "outputs/b394_mujoco/b394_3_reward_validation",
    "outputs/b394_mujoco/b394_4_ppo_training",
]:
    sys.path.insert(0, str(ROOT / folder))

from randomized_env import RandomizedSO101Env
from reward_v3_wrapper import RewardV3Wrapper


MODELS = {
    "B394": {
        "path": ROOT / (
            "outputs/b394_mujoco/b394_4_ppo_training/"
            "B394_4_1_PPO.zip"
        ),
        "sha256": (
            "2ceb3176d93e739e5d993b95780b10c270b798e202d75aba8fb9d8b7eae38e84"
        ),
        "scale": 1.0,
    },
    "B396": {
        "path": ROOT / (
            "outputs/b396_mujoco/b396_9_training/"
            "B396_9_MIXED_PPO.zip"
        ),
        "sha256": (
            "baacf130576b521b217ee6e43cfe6e318c918cde83ddb6711aadc3b833f5a7f7"
        ),
        "scale": 0.60,
    },
}


def sha256(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


for name, cfg in MODELS.items():
    assert cfg["path"].is_file()
    assert sha256(cfg["path"]) == cfg["sha256"]


def run_episode(name, model, scale, x, seed):

    env = RewardV3Wrapper(RandomizedSO101Env())

    records = []
    total_reward = 0.0

    try:
        obs, _ = env.reset(
            seed=seed,
            options={"xy_mm": [float(x), 0.0]},
        )

        for step in range(1400):

            raw_action, _ = model.predict(
                obs,
                deterministic=True,
            )

            raw_action = np.asarray(
                raw_action,
                dtype=np.float32,
            )

            applied_action = raw_action * scale

            obs, reward, terminated, truncated, info = (
                env.step(applied_action)
            )

            assert np.isfinite(obs).all()
            assert np.isfinite(reward)

            total_reward += float(reward)

            records.append({
                "step": int(info["step_index"]),
                "hold": bool(env.hold_count > 0),
                "raw_action": raw_action.tolist(),
                "applied_action": applied_action.tolist(),
                "action_l2": float(
                    np.linalg.norm(applied_action)
                ),
                "reward": float(reward),
            })

            if terminated or truncated:
                break

        hold = [
            r for r in records
            if r["hold"]
        ]

        assert len(hold) == 200

        action_norms = np.asarray(
            [r["action_l2"] for r in hold],
            dtype=np.float64,
        )

        action_vectors = np.asarray(
            [r["applied_action"] for r in hold],
            dtype=np.float64,
        )

        action_changes = np.linalg.norm(
            np.diff(action_vectors, axis=0),
            axis=1,
        )

        last50 = action_vectors[-50:]

        result = {
            "model": name,
            "x_mm": x,
            "seed": seed,
            "scale": scale,
            "steps": len(records),
            "hold_frames": len(hold),
            "hold_action_mean_l2": float(
                action_norms.mean()
            ),
            "hold_action_max_l2": float(
                action_norms.max()
            ),
            "hold_action_change_mean_l2": float(
                action_changes.mean()
            ),
            "hold_action_change_max_l2": float(
                action_changes.max()
            ),
            "last50_action_mean_l2": float(
                np.linalg.norm(
                    last50,
                    axis=1,
                ).mean()
            ),
            "total_reward": total_reward,
            "success": bool(
                info["episode_screen_pass"]
            ),
            "max_slip_mm": float(
                info["max_slip_mm"]
            ),
            "hold_ratio": float(
                info["hold_success_ratio"]
            ),
            "records": records,
        }

        return result

    finally:
        env.close()


positions = [
    (13.25, 40003),
    (14.25, 40004),
]

results = []

print(
    "========== B396.20 ACTION DIAGNOSIS ==========",
    flush=True,
)

for name, cfg in MODELS.items():

    model = PPO.load(
        str(cfg["path"]),
        device="cpu",
    )

    for x, seed in positions:

        result = run_episode(
            name,
            model,
            cfg["scale"],
            x,
            seed,
        )

        results.append(result)

        print()
        print(
            f"MODEL={name} X={x:+.2f}mm",
            flush=True,
        )
        print(
            "HOLD_ACTION_MEAN_L2:",
            result["hold_action_mean_l2"],
            flush=True,
        )
        print(
            "HOLD_ACTION_MAX_L2:",
            result["hold_action_max_l2"],
            flush=True,
        )
        print(
            "HOLD_ACTION_CHANGE_MEAN_L2:",
            result["hold_action_change_mean_l2"],
            flush=True,
        )
        print(
            "HOLD_ACTION_CHANGE_MAX_L2:",
            result["hold_action_change_max_l2"],
            flush=True,
        )
        print(
            "LAST50_ACTION_MEAN_L2:",
            result["last50_action_mean_l2"],
            flush=True,
        )
        print(
            "MAX_SLIP_MM:",
            result["max_slip_mm"],
            flush=True,
        )
        print(
            "HOLD_RATIO:",
            result["hold_ratio"],
            flush=True,
        )

for name, cfg in MODELS.items():
    assert sha256(cfg["path"]) == cfg["sha256"]

OUT.mkdir(parents=True, exist_ok=True)

path = OUT / "B396_20_RESULTS.json"

path.write_text(
    json.dumps(
        {
            "experiment": "B396.20",
            "results": results,
            "model_hashes_verified": True,
            "active_scale": 0.0,
            "training_started": False,
        },
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)

print()
print("========== B396.20 SUMMARY ==========")
print("TRAJECTORIES:", len(results))
print(
    "TOTAL_FRAMES:",
    sum(r["steps"] for r in results),
)
print("MODEL_HASHES_VERIFIED: True")
print("ACTIVE_SCALE: 0.0")
print("TRAINING_STARTED: False")
print("RESULT_FILE:", path)
print("B396.20 ACTION DIAGNOSIS COMPLETE")
