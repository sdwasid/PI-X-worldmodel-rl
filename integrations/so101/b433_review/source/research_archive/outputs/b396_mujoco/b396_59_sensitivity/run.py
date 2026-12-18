import os
import sys
import json
import hashlib
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

ROOT = Path.cwd()

OUT = ROOT / (
    "outputs/b396_mujoco/"
    "b396_59_sensitivity"
)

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
from mujoco_residual_env import RESIDUAL_LIMITS_DEG

MODEL = ROOT / (
    "outputs/b394_mujoco/"
    "b394_4_ppo_training/"
    "B394_4_1_PPO.zip"
)

EXPECTED_HASH = (
    "2ceb3176d93e739e5d993b95780b10c270b798e202d75aba8fb9d8b7eae38e84"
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


assert sha256(MODEL) == EXPECTED_HASH

limits = np.asarray(
    RESIDUAL_LIMITS_DEG,
    dtype=float,
)

assert limits.shape == (6,)
assert np.all(limits > 0)

policy = PPO.load(
    str(MODEL),
    device="cpu",
)

CASES = [
    (13.25, 40003),
    (14.25, 40004),
]

AMPLITUDE = 0.10

CONDITIONS = [
    ("BASELINE", None, 0.0)
]

for dim in range(6):
    CONDITIONS.append(
        (f"DIM{dim}_NEG", dim, -AMPLITUDE)
    )
    CONDITIONS.append(
        (f"DIM{dim}_POS", dim, +AMPLITUDE)
    )


def run_episode(x_mm, seed, dim, delta):

    env = RewardV3Wrapper(
        RandomizedSO101Env()
    )

    try:
        obs, _ = env.reset(
            seed=seed,
            options={
                "xy_mm": [float(x_mm), 0.0]
            },
        )

        hold_start = 1200

        hold_start_height = None
        min_hold_height = float("inf")
        max_hold_height = -float("inf")

        min_clearance = float("inf")
        dual_contact_frames = 0
        unexpected_frames = 0

        actual_correction_sum = 0.0
        correction_clipped_frames = 0

        for step in range(1400):

            action, _ = policy.predict(
                obs,
                deterministic=True,
            )

            action = np.asarray(
                action,
                dtype=np.float64,
            ).copy()

            assert action.shape == (6,)
            assert np.isfinite(action).all()

            if (
                step >= hold_start
                and dim is not None
            ):
                original = float(action[dim])

                corrected = float(
                    np.clip(
                        original + delta,
                        -1.0,
                        1.0,
                    )
                )

                action[dim] = corrected

                actual_correction_sum += (
                    corrected - original
                )

                if abs(
                    corrected - (original + delta)
                ) > 1e-12:
                    correction_clipped_frames += 1

            obs, reward, terminated, truncated, info = (
                env.step(action)
            )

            if step >= hold_start:

                height = float(
                    info["object_dz_mm"]
                )

                clearance = float(
                    info["clearance_mm"]
                )

                if hold_start_height is None:
                    hold_start_height = height

                min_hold_height = min(
                    min_hold_height,
                    height,
                )

                max_hold_height = max(
                    max_hold_height,
                    height,
                )

                min_clearance = min(
                    min_clearance,
                    clearance,
                )

                dual_contact_frames += int(
                    info["dual_contact"]
                )

                unexpected_frames += int(
                    info["unexpected_contacts"] > 0
                )

            if terminated or truncated:
                break

        assert env.hold_count == 200, (
            f"HOLD_COUNT={env.hold_count}"
        )

        final_height = float(
            info["object_dz_mm"]
        )

        return {
            "x_mm": float(x_mm),
            "seed": int(seed),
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
            "object_dz_mm": final_height,
            "hold_start_height_mm": (
                hold_start_height
            ),
            "min_hold_height_mm": (
                min_hold_height
            ),
            "max_hold_height_mm": (
                max_hold_height
            ),
            "hold_height_loss_mm": (
                hold_start_height
                - min_hold_height
            ),
            "min_clearance_mm": (
                min_clearance
            ),
            "dual_contact_frames": (
                dual_contact_frames
            ),
            "unexpected_hold_frames": (
                unexpected_frames
            ),
            "mean_applied_correction": (
                actual_correction_sum / 200.0
                if dim is not None
                else 0.0
            ),
            "correction_clipped_frames": (
                correction_clipped_frames
            ),
        }

    finally:
        env.close()


print(
    "========== B396.59 SENSITIVITY ==========",
    flush=True,
)

print(
    "RESIDUAL_LIMITS_DEG:",
    limits.tolist(),
    flush=True,
)

print(
    "CONDITIONS:",
    len(CONDITIONS),
    flush=True,
)

print(
    "EXPECTED_TRAJECTORIES:",
    len(CONDITIONS) * len(CASES),
    flush=True,
)

results = []

for name, dim, delta in CONDITIONS:

    print()
    print(
        "CONDITION:",
        name,
        flush=True,
    )

    for x_mm, seed in CASES:

        r = run_episode(
            x_mm,
            seed,
            dim,
            delta,
        )

        r["condition"] = name
        r["dimension"] = dim
        r["delta_normalized"] = delta

        r["nominal_delta_deg"] = (
            float(delta * limits[dim])
            if dim is not None
            else 0.0
        )

        results.append(r)

        print(
            f"X={x_mm:+.2f}mm "
            f"SUCCESS={r['success']} "
            f"HOLD={r['hold_ratio']:.3f} "
            f"SLIP={r['max_slip_mm']:.6f} "
            f"ROT={r['max_rotation_deg']:.6f} "
            f"HEIGHT_LOSS={r['hold_height_loss_mm']:.6f} "
            f"DUAL={r['dual_contact_frames']}/200 "
            f"COLLISION={r['collision_frames']}",
            flush=True,
        )

assert len(results) == 26
assert sha256(MODEL) == EXPECTED_HASH

OUT.mkdir(
    parents=True,
    exist_ok=True,
)

result_file = OUT / "B396_59_RESULTS.json"

result_file.write_text(
    json.dumps(
        {
            "experiment": "B396.59",
            "description": (
                "Frozen PPO six-dimensional "
                "hold-action sensitivity"
            ),
            "amplitude_normalized": AMPLITUDE,
            "residual_limits_deg": (
                limits.tolist()
            ),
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
print(
    "========== B396.59 COMPARISON =========="
)

baseline = {
    r["x_mm"]: r
    for r in results
    if r["condition"] == "BASELINE"
}

ranking = []

for name, dim, delta in CONDITIONS:

    subset = [
        r for r in results
        if r["condition"] == name
    ]

    improvements = []
    height_changes = []

    for r in subset:

        b = baseline[r["x_mm"]]

        improvements.append(
            b["max_slip_mm"]
            - r["max_slip_mm"]
        )

        height_changes.append(
            r["hold_height_loss_mm"]
            - b["hold_height_loss_mm"]
        )

    entry = {
        "condition": name,
        "success_count": sum(
            r["success"]
            for r in subset
        ),
        "mean_slip_improvement_mm": (
            float(np.mean(improvements))
        ),
        "worst_slip_improvement_mm": (
            float(np.min(improvements))
        ),
        "mean_extra_height_loss_mm": (
            float(np.mean(height_changes))
        ),
        "max_extra_height_loss_mm": (
            float(np.max(height_changes))
        ),
        "mean_hold_ratio": float(
            np.mean([
                r["hold_ratio"]
                for r in subset
            ])
        ),
        "max_collision_frames": max(
            r["collision_frames"]
            for r in subset
        ),
    }

    ranking.append(entry)

ranking.sort(
    key=lambda r: (
        r["success_count"],
        r["worst_slip_improvement_mm"],
        r["mean_slip_improvement_mm"],
    ),
    reverse=True,
)

for r in ranking:
    print(
        f"{r['condition']:12s} "
        f"SUCCESS={r['success_count']}/2 "
        f"MEAN_IMPROVE={r['mean_slip_improvement_mm']:+.6f}mm "
        f"WORST_IMPROVE={r['worst_slip_improvement_mm']:+.6f}mm "
        f"EXTRA_HEIGHT_LOSS={r['max_extra_height_loss_mm']:+.6f}mm "
        f"HOLD={r['mean_hold_ratio']:.3f} "
        f"COLLISION={r['max_collision_frames']}"
    )

print()
print(
    "========== B396.59 SUMMARY =========="
)
print("TRAJECTORIES:", len(results))
print("MODEL_HASH_VERIFIED: True")
print("ACTIVE_SCALE: 0.0")
print("TRAINING_STARTED: False")
print("HARDWARE_DEPLOYMENT_ALLOWED: False")
print("RESULT_FILE:", result_file)
print("B396.59 SENSITIVITY COMPLETE")
