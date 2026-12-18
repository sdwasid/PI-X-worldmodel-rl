import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

ROOT = Path.cwd()
OUT = ROOT / "outputs/b396_mujoco/b396_17_hold_diagnosis"

assert os.environ.get("ACTIVE_SCALE") == "0.0"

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
    "B394": {
        "path": ROOT / (
            "outputs/b394_mujoco/b394_4_ppo_training/"
            "B394_4_1_PPO.zip"
        ),
        "hash": (
            "2ceb3176d93e739e5d993b95780b10c270b798e202d75aba8fb9d8b7eae38e84"
        ),
        "scale": 1.0,
    },
    "B396": {
        "path": ROOT / (
            "outputs/b396_mujoco/b396_9_training/"
            "B396_9_MIXED_PPO.zip"
        ),
        "hash": (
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
    assert sha256(cfg["path"]) == cfg["hash"]


def diagnose_episode(name, model, scale, x, seed):

    env = RewardV3Wrapper(RandomizedSO101Env())

    records = []
    total_reward = 0.0

    try:
        obs, _ = env.reset(
            seed=seed,
            options={
                "xy_mm": [float(x), 0.0],
            },
        )

        for _ in range(1400):

            action, _ = model.predict(
                obs,
                deterministic=True,
            )

            action = (
                np.asarray(action, dtype=np.float32)
                * scale
            )

            obs, reward, terminated, truncated, info = (
                env.step(action)
            )

            assert np.isfinite(obs).all()
            assert np.isfinite(reward)

            total_reward += float(reward)

            step = int(info["step_index"])

            in_hold = env.hold_count > 0

            slip_mm = None
            rotation_deg = None
            good = None
            reasons = []

            if in_hold:

                pos, R = env.relative_pose()

                slip_mm = float(
                    np.linalg.norm(
                        pos - env.reference_pos
                    ) * 1000.0
                )

                relative_R = env.reference_R.T @ R

                c = np.clip(
                    (np.trace(relative_R) - 1) / 2,
                    -1.0,
                    1.0,
                )

                rotation_deg = float(
                    np.degrees(np.arccos(c))
                )

                if not info["dual_contact"]:
                    reasons.append("NO_DUAL_CONTACT")

                if not info["table_free"]:
                    reasons.append("NOT_TABLE_FREE")

                if info["object_dz_mm"] < 10.0:
                    reasons.append("LOW_LIFT")

                if info["clearance_mm"] < 5.0:
                    reasons.append("LOW_CLEARANCE")

                if info["unexpected_contacts"] != 0:
                    reasons.append("UNEXPECTED_CONTACT")

                if slip_mm > 1.0:
                    reasons.append("SLIP_OVER_1MM")

                if rotation_deg > 2.0:
                    reasons.append("ROTATION_OVER_2DEG")

                good = len(reasons) == 0

            records.append({
                "step": step,
                "hold": bool(in_hold),
                "slip_mm": slip_mm,
                "rotation_deg": rotation_deg,
                "good": good,
                "reasons": reasons,
                "reward": float(reward),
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
            })

            if terminated or truncated:
                break

        hold_records = [
            r for r in records
            if r["hold"]
        ]

        bad_records = [
            r for r in hold_records
            if not r["good"]
        ]

        reason_counts = {}

        for r in bad_records:
            for reason in r["reasons"]:
                reason_counts[reason] = (
                    reason_counts.get(reason, 0) + 1
                )

        first_slip_over = next(
            (
                r["step"]
                for r in hold_records
                if r["slip_mm"] > 1.0
            ),
            None,
        )

        first_bad = (
            bad_records[0]["step"]
            if bad_records
            else None
        )

        calculated_ratio = (
            sum(r["good"] for r in hold_records)
            / len(hold_records)
            if hold_records
            else 0.0
        )

        final = info

        assert len(hold_records) == env.hold_count
        assert sum(r["good"] for r in hold_records) == env.hold_good

        assert abs(
            calculated_ratio
            - float(final["hold_success_ratio"])
        ) < 1e-9

        assert abs(
            max(r["slip_mm"] for r in hold_records)
            - float(final["max_slip_mm"])
        ) < 1e-6

        result = {
            "model": name,
            "x_mm": x,
            "seed": seed,
            "scale": scale,
            "steps": len(records),
            "hold_frames": len(hold_records),
            "bad_hold_frames": len(bad_records),
            "hold_ratio": calculated_ratio,
            "first_bad_step": first_bad,
            "first_slip_over_1mm": first_slip_over,
            "reason_counts": reason_counts,
            "max_slip_mm": float(
                final["max_slip_mm"]
            ),
            "max_rotation_deg": float(
                final["max_rotation_deg"]
            ),
            "success": bool(
                final["episode_screen_pass"]
            ),
            "total_reward": total_reward,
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
    "========== B396.17 HOLD DIAGNOSIS ==========",
    flush=True,
)

for name, cfg in MODELS.items():

    model = PPO.load(
        str(cfg["path"]),
        device="cpu",
    )

    for x, seed in positions:

        result = diagnose_episode(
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
            "HOLD_FRAMES:",
            result["hold_frames"],
            flush=True,
        )
        print(
            "BAD_HOLD_FRAMES:",
            result["bad_hold_frames"],
            flush=True,
        )
        print(
            "HOLD_RATIO:",
            result["hold_ratio"],
            flush=True,
        )
        print(
            "FIRST_BAD_STEP:",
            result["first_bad_step"],
            flush=True,
        )
        print(
            "FIRST_SLIP_OVER_1MM:",
            result["first_slip_over_1mm"],
            flush=True,
        )
        print(
            "REASON_COUNTS:",
            result["reason_counts"],
            flush=True,
        )

for name, cfg in MODELS.items():
    assert sha256(cfg["path"]) == cfg["hash"]

OUT.mkdir(parents=True, exist_ok=True)

path = OUT / "B396_17_RESULTS.json"

path.write_text(
    json.dumps(
        {
            "experiment": "B396.17",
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
print("========== B396.17 SUMMARY ==========")
print("TRAJECTORIES:", len(results))
print(
    "TOTAL_FRAMES:",
    sum(r["steps"] for r in results),
)
print("MODEL_HASHES_VERIFIED: True")
print("ACTIVE_SCALE: 0.0")
print("TRAINING_STARTED: False")
print("RESULT_FILE:", path)
print("B396.17 HOLD DIAGNOSIS COMPLETE")
