import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

ROOT = Path.cwd()
OUT = ROOT / "outputs/b396_mujoco/b396_25_dim1_failure"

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


assert sha256(MODEL_PATH) == EXPECTED_HASH

model = PPO.load(str(MODEL_PATH), device="cpu")


def run_episode(mode, x, seed):

    env = RewardV3Wrapper(RandomizedSO101Env())

    records = []
    total_reward = 0.0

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

            if step >= 1200 and mode == "ZERO_DIM1":
                action[1] = 0.0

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

                relative_R = env.reference_R.T @ R

                c = np.clip(
                    (np.trace(relative_R) - 1.0) / 2.0,
                    -1.0,
                    1.0,
                )

                rotation_deg = float(
                    np.degrees(np.arccos(c))
                )

                reasons = []

                if not info["dual_contact"]:
                    reasons.append("NO_DUAL_CONTACT")

                if not info["table_free"]:
                    reasons.append("NOT_TABLE_FREE")

                if info["object_dz_mm"] < 10.0:
                    reasons.append("LOW_LIFT")

                if info["clearance_mm"] < 5.0:
                    reasons.append("LOW_CLEARANCE")

                if info["unexpected_contacts"] > 0:
                    reasons.append("UNEXPECTED_CONTACT")

                if slip_mm > 1.0:
                    reasons.append("SLIP_OVER_1MM")

                if rotation_deg > 2.0:
                    reasons.append("ROTATION_OVER_2DEG")

                records.append({
                    "step": int(info["step_index"]),
                    "object_dz_mm": float(
                        info["object_dz_mm"]
                    ),
                    "clearance_mm": float(
                        info["clearance_mm"]
                    ),
                    "dual_contact": bool(
                        info["dual_contact"]
                    ),
                    "table_free": bool(
                        info["table_free"]
                    ),
                    "slip_mm": slip_mm,
                    "rotation_deg": rotation_deg,
                    "good": len(reasons) == 0,
                    "reasons": reasons,
                    "action_dim1": float(action[1]),
                })

            if terminated or truncated:
                break

        assert len(records) == 200
        assert len(records) == env.hold_count

        bad = [
            r for r in records
            if not r["good"]
        ]

        reason_counts = Counter(
            reason
            for r in bad
            for reason in r["reasons"]
        )

        return {
            "mode": mode,
            "x_mm": x,
            "seed": seed,
            "hold_frames": len(records),
            "bad_frames": len(bad),
            "first_bad_step": (
                bad[0]["step"] if bad else None
            ),
            "reason_counts": dict(reason_counts),
            "min_object_dz_mm": min(
                r["object_dz_mm"] for r in records
            ),
            "min_clearance_mm": min(
                r["clearance_mm"] for r in records
            ),
            "dual_contact_frames": sum(
                r["dual_contact"] for r in records
            ),
            "table_free_frames": sum(
                r["table_free"] for r in records
            ),
            "max_slip_mm": max(
                r["slip_mm"] for r in records
            ),
            "max_rotation_deg": max(
                r["rotation_deg"] for r in records
            ),
            "hold_ratio": float(
                info["hold_success_ratio"]
            ),
            "success": bool(
                info["episode_screen_pass"]
            ),
            "total_reward": total_reward,
            "records": records,
        }

    finally:
        env.close()


results = []

print(
    "========== B396.25 DIM1 FAILURE DIAGNOSIS ==========",
    flush=True,
)

for mode in ["BASELINE", "ZERO_DIM1"]:

    for x, seed in [
        (13.25, 40003),
        (14.25, 40004),
    ]:

        result = run_episode(
            mode,
            x,
            seed,
        )

        results.append(result)

        print()
        print(
            f"MODE={mode} X={x:+.2f}mm",
            flush=True,
        )
        print(
            "FIRST_BAD_STEP:",
            result["first_bad_step"],
            flush=True,
        )
        print(
            "BAD_FRAMES:",
            result["bad_frames"],
            flush=True,
        )
        print(
            "REASON_COUNTS:",
            result["reason_counts"],
            flush=True,
        )
        print(
            "MIN_OBJECT_DZ_MM:",
            result["min_object_dz_mm"],
            flush=True,
        )
        print(
            "MIN_CLEARANCE_MM:",
            result["min_clearance_mm"],
            flush=True,
        )
        print(
            "DUAL_CONTACT_FRAMES:",
            result["dual_contact_frames"],
            flush=True,
        )
        print(
            "TABLE_FREE_FRAMES:",
            result["table_free_frames"],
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

assert sha256(MODEL_PATH) == EXPECTED_HASH

OUT.mkdir(parents=True, exist_ok=True)

path = OUT / "B396_25_RESULTS.json"

path.write_text(
    json.dumps(
        {
            "experiment": "B396.25",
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
print("========== B396.25 SUMMARY ==========")
print("TRAJECTORIES:", len(results))
print("HOLD_FRAMES:", sum(
    r["hold_frames"] for r in results
))
print("MODEL_HASH_VERIFIED: True")
print("ACTIVE_SCALE: 0.0")
print("TRAINING_STARTED: False")
print("RESULT_FILE:", path)
print("B396.25 DIAGNOSIS COMPLETE")
