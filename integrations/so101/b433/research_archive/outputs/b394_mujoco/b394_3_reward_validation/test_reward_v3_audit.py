import os
import sys
import json
from pathlib import Path

import numpy as np

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path.cwd()
ENV_DIR = ROOT / "outputs/b394_mujoco/b394_2_rl_env"
OUT = ROOT / "outputs/b394_mujoco/b394_3_reward_validation"

sys.path.insert(0, str(ENV_DIR))
sys.path.insert(0, str(OUT))

from mujoco_residual_env import SO101MuJoCoResidualEnv
from reward_v2 import compute_reward_v2


def rotation_error_deg(reference, current):
    R = reference.T @ current
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    return float(np.degrees(np.arccos(c)))


def relative_pose(env):
    d = env.data

    gp = d.xpos[env.gripper_body].copy()
    op = d.xpos[env.object_body].copy()

    gR = d.xmat[env.gripper_body].reshape(3, 3).copy()
    oR = d.xmat[env.object_body].reshape(3, 3).copy()

    return gR.T @ (op - gp), gR.T @ oR


def evaluate(strategy, seed):
    rng = np.random.default_rng(seed)

    env = SO101MuJoCoResidualEnv()
    env.reset(seed=seed)

    total_reward = 0.0
    unexpected_frames = 0
    hold_good = 0
    hold_count = 0

    hold_reference_pos = None
    hold_reference_R = None

    max_translation_mm = 0.0
    max_rotation_deg = 0.0

    final_info = None

    for step in range(1400):
        if strategy == "ZERO":
            action = np.zeros(6, dtype=np.float32)
        elif strategy == "RANDOM_SMALL":
            action = rng.uniform(
                -0.2, 0.2, 6
            ).astype(np.float32)
        else:
            action = rng.uniform(
                -1.0, 1.0, 6
            ).astype(np.float32)

        _, _, terminated, truncated, info = env.step(action)

        reward, phase = compute_reward_v2(
            step_index=step + 1,
            total_steps=1400,
            object_dz_mm=info["object_dz_mm"],
            clearance_mm=info["clearance_mm"],
            dual_contact=info["dual_contact"],
            table_free=info["table_free"],
            unexpected_contacts=info["unexpected_contacts"],
            action=action,
        )

        total_reward += reward

        unexpected_frames += int(
            info["unexpected_contacts"] > 0
        )

        if phase == "hold":
            hold_count += 1

            pos, R = relative_pose(env)

            if hold_reference_pos is None:
                hold_reference_pos = pos.copy()
                hold_reference_R = R.copy()

            translation_mm = (
                np.linalg.norm(pos - hold_reference_pos) * 1000
            )

            rotation_deg = rotation_error_deg(
                hold_reference_R, R
            )

            max_translation_mm = max(
                max_translation_mm,
                float(translation_mm),
            )

            max_rotation_deg = max(
                max_rotation_deg,
                float(rotation_deg),
            )

            good = (
                info["dual_contact"]
                and info["table_free"]
                and info["object_dz_mm"] >= 10
                and info["clearance_mm"] >= 5
                and info["unexpected_contacts"] == 0
            )

            hold_good += int(good)

        final_info = info

        if terminated or truncated:
            break

    hold_ratio = hold_good / max(hold_count, 1)

    screen_pass = (
        hold_ratio >= 0.99
        and unexpected_frames == 0
        and max_translation_mm <= 1.0
        and max_rotation_deg <= 2.0
    )

    result = {
        "strategy": strategy,
        "seed": seed,
        "reward_v2": float(total_reward),
        "unexpected_contact_frames": unexpected_frames,
        "hold_success_ratio": hold_ratio,
        "max_translation_drift_mm": max_translation_mm,
        "max_rotation_drift_deg": max_rotation_deg,
        "final_object_dz_mm": float(
            final_info["object_dz_mm"]
        ),
        "final_clearance_mm": float(
            final_info["clearance_mm"]
        ),
        "screen_pass": bool(screen_pass),
    }

    env.close()
    return result


results = []

cases = [("ZERO", 42)]

for seed in range(5):
    cases.append(("RANDOM_SMALL", 100 + seed))
    cases.append(("RANDOM_LARGE", 200 + seed))

for strategy, seed in cases:
    result = evaluate(strategy, seed)
    results.append(result)

    print(
        strategy,
        "SEED=", seed,
        "REWARD=", round(result["reward_v2"], 3),
        "HOLD=", round(result["hold_success_ratio"], 3),
        "COLLISION=", result["unexpected_contact_frames"],
        "SLIP_MM=", round(result["max_translation_drift_mm"], 4),
        "ROT_DEG=", round(result["max_rotation_drift_deg"], 4),
        "PASS=", result["screen_pass"],
        flush=True,
    )

baseline = results[0]

perturbations = results[1:]

ranking_pass = all(
    baseline["reward_v2"] > r["reward_v2"]
    for r in perturbations
)

baseline_pass = baseline["screen_pass"]

report = {
    "stage": "B394.3.3",
    "episodes": len(results),
    "results": results,
    "baseline_pass": baseline_pass,
    "ranking_pass": ranking_pass,
    "preliminary_multiseed_screen_pass": (
        baseline_pass and ranking_pass
    ),
    "reward_discrimination_verified": False,
    "ppo_training_started": False,
    "active_scale": 0.0,
    "hardware_connected": False,
    "torque_enable": False,
}

path = OUT / "B394_3_3_RESULTS.json"

path.write_text(
    json.dumps(report, indent=2)
)

print("\n" + "=" * 70)
print("B394.3.3 MULTISEED AND SLIP VALIDATION")
print("=" * 70)

print("EPISODES:", len(results))
print("BASELINE_PASS:", baseline_pass)
print("RANKING_PASS:", ranking_pass)
print(
    "PRELIMINARY_MULTISEED_SCREEN_PASS:",
    report["preliminary_multiseed_screen_pass"],
)
print("REWARD_DISCRIMINATION_VERIFIED: False")
print("PPO_TRAINING_STARTED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", path)
print("B394.3.3 COMPLETE")
