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
    / "outputs/b395_mujoco/b395_7_slip_analysis"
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
from reward_v2 import compute_reward_v2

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


results = {}

print("========== B395.7.2 SLIP ANALYSIS ==========")

for name, path in MODELS.items():

    assert sha256(path) == EXPECTED_SHA[name], (
        f"MODEL_SHA_MISMATCH: {name}"
    )

    model = PPO.load(
        str(path),
        device="cpu",
    )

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

        records = []
        final_info = None
        total_reward = 0.0

        for step in range(1400):

            action, _ = model.predict(
                obs,
                deterministic=True,
            )

            action = np.asarray(
                action,
                dtype=np.float64,
            )

            obs, reward, terminated, truncated, info = (
                env.step(action)
            )

            total_reward += float(reward)

            _, phase = compute_reward_v2(
                step_index=info["step_index"],
                total_steps=1400,
                object_dz_mm=info["object_dz_mm"],
                clearance_mm=info["clearance_mm"],
                dual_contact=info["dual_contact"],
                table_free=info["table_free"],
                unexpected_contacts=info["unexpected_contacts"],
                action=action,
            )

            if phase == "hold":

                assert env.reference_pos is not None
                assert env.reference_R is not None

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

                good = bool(
                    info["dual_contact"]
                    and info["table_free"]
                    and info["object_dz_mm"] >= 10.0
                    and info["clearance_mm"] >= 5.0
                    and info["unexpected_contacts"] == 0
                    and slip_mm <= 1.0
                    and rotation_deg <= 2.0
                )

                records.append({
                    "step": int(info["step_index"]),
                    "slip_mm": slip_mm,
                    "rotation_deg": rotation_deg,
                    "good": good,
                    "action": action.tolist(),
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
                    "unexpected_contacts": int(
                        info["unexpected_contacts"]
                    ),
                })

            if terminated or truncated:
                final_info = dict(info)
                break

        assert final_info is not None
        assert step + 1 == 1400
        assert records

        over = [
            r for r in records
            if r["slip_mm"] > 1.0
        ]

        bad = [
            r for r in records
            if not r["good"]
        ]

        first_over = (
            over[0]["step"]
            if over else None
        )

        last_over = (
            over[-1]["step"]
            if over else None
        )

        max_slip_record = max(
            records,
            key=lambda r: r["slip_mm"],
        )

        summary = {
            "policy": name,
            "position": "X_PLUS_13",
            "hold_steps": len(records),
            "bad_hold_steps": len(bad),
            "slip_over_1mm_steps": len(over),
            "first_slip_over_1mm": first_over,
            "last_slip_over_1mm": last_over,
            "max_slip_step": max_slip_record["step"],
            "max_slip_mm": max_slip_record["slip_mm"],
            "final_slip_mm": records[-1]["slip_mm"],
            "screen_pass": bool(
                final_info["episode_screen_pass"]
            ),
            "hold_ratio": float(
                final_info["hold_success_ratio"]
            ),
            "total_reward": total_reward,
        }

        results[name] = {
            "summary": summary,
            "records": records,
        }

        print()
        print("POLICY:", name)

        for key, value in summary.items():
            print(f"{key.upper()}: {value}")

        print("========== FIRST 10 OVER-LIMIT STEPS ==========")

        for r in over[:10]:
            print(
                f"STEP={r['step']}",
                f"SLIP={r['slip_mm']:.6f}mm",
                f"ROT={r['rotation_deg']:.6f}deg",
                f"GOOD={r['good']}",
            )

    finally:
        env.close()


output = OUT / "B395_7_2_RESULTS.json"

output.write_text(
    json.dumps(
        {
            "stage": "B395.7.2",
            "position": [13.0, 0.0],
            "results": results,
        },
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)

print()
print("========== B395.7.2 SUMMARY ==========")

for name, data in results.items():

    s = data["summary"]

    print(
        name,
        f"FIRST_OVER={s['first_slip_over_1mm']}",
        f"LAST_OVER={s['last_slip_over_1mm']}",
        f"OVER_STEPS={s['slip_over_1mm_steps']}",
        f"MAX_SLIP={s['max_slip_mm']:.6f}mm",
        f"MAX_STEP={s['max_slip_step']}",
        f"FINAL_SLIP={s['final_slip_mm']:.6f}mm",
        f"SCREEN_PASS={s['screen_pass']}",
    )

print("RESULT_FILE:", output)
print("MODEL_FILES_INTACT: True")
print("TRAINING_STARTED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("B395.7.2 COMPLETE")
