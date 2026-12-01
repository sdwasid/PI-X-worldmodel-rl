import os
import sys
import json
from pathlib import Path

import numpy as np

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path.cwd()
OUT = ROOT / "outputs/b395_mujoco/b395_3_reset_validation"

sys.path.insert(
    0,
    str(ROOT / "outputs/b395_mujoco/b395_2_random_reset"),
)

from randomized_env import RandomizedSO101Env

env = RandomizedSO101Env()

records = []
total_attempts = 0
total_rejected = 0
initial_failures = 0
rollout_failures = 0
max_abs_dz = 0.0
max_penetration_mm = 0.0
max_unexpected = 0
max_gripper_contact = 0

for seed in range(200):

    try:
        obs, info = env.reset(seed=seed)
    except Exception as exc:
        initial_failures += 1
        print("RESET_FAIL:", seed, repr(exc))
        continue

    attempts = int(info["attempts"])
    rejected = len(info["rejected_positions"])

    assert attempts == rejected + 1

    total_attempts += attempts
    total_rejected += rejected

    initial_z = float(
        env.data.xpos[env.object_body, 2]
    )

    episode_max_dz = 0.0
    episode_min_clearance = float(
        info["clearance_mm"]
    )
    episode_max_unexpected = 0
    episode_max_gripper = 0

    for step in range(30):

        action = np.zeros(6, dtype=np.float32)

        obs, reward, terminated, truncated, step_info = (
            env.step(action)
        )

        dz = (
            float(env.data.xpos[env.object_body, 2])
            - initial_z
        ) * 1000.0

        episode_max_dz = max(
            episode_max_dz,
            abs(dz),
        )

        episode_min_clearance = min(
            episode_min_clearance,
            float(step_info["clearance_mm"]),
        )

        episode_max_unexpected = max(
            episode_max_unexpected,
            int(step_info["unexpected_contacts"]),
        )

        fixed, moving, table, unexpected = (
            env._contact_state()
        )

        episode_max_gripper = max(
            episode_max_gripper,
            fixed + moving,
        )

        if terminated or truncated:
            break

    max_abs_dz = max(
        max_abs_dz,
        episode_max_dz,
    )

    max_penetration_mm = max(
        max_penetration_mm,
        max(0.0, -episode_min_clearance),
    )

    max_unexpected = max(
        max_unexpected,
        episode_max_unexpected,
    )

    max_gripper_contact = max(
        max_gripper_contact,
        episode_max_gripper,
    )

    safe_rollout = (
        episode_max_unexpected == 0
        and episode_max_gripper == 0
        and episode_min_clearance >= -0.5
    )

    if not safe_rollout:
        rollout_failures += 1

    records.append({
        "seed": seed,
        "dx_mm": info["dx_mm"],
        "dy_mm": info["dy_mm"],
        "attempts": attempts,
        "rejected": rejected,
        "max_abs_dz_mm": episode_max_dz,
        "min_clearance_mm": episode_min_clearance,
        "max_unexpected": episode_max_unexpected,
        "max_gripper_contact": episode_max_gripper,
        "safe_rollout": safe_rollout,
    })

    if (
        seed < 10
        or rejected > 0
        or not safe_rollout
    ):
        print(
            f"SEED={seed:03d}",
            f"DX={info['dx_mm']:+.3f}",
            f"DY={info['dy_mm']:+.3f}",
            f"ATTEMPTS={attempts}",
            f"REJECTED={rejected}",
            f"MAX_DZ={episode_max_dz:.4f}",
            f"MIN_CLEARANCE={episode_min_clearance:.4f}",
            f"GRIPPER={episode_max_gripper}",
            "PASS" if safe_rollout else "FAIL",
        )

# 重置后同seed复现
obs1, info1 = env.reset(seed=123456)
obs2, info2 = env.reset(seed=123456)

seed_reproducible = (
    np.array_equal(obs1, obs2)
    and info1 == info2
)

acceptance_rate = (
    len(records) / total_attempts
    if total_attempts else 0.0
)

summary = {
    "stage": "B395.3",
    "requested_seeds": 200,
    "successful_resets": len(records),
    "initial_failures": initial_failures,
    "total_attempts": total_attempts,
    "total_rejected": total_rejected,
    "acceptance_rate": acceptance_rate,
    "rollout_failures": rollout_failures,
    "max_abs_dz_mm": max_abs_dz,
    "max_penetration_mm": max_penetration_mm,
    "max_unexpected": max_unexpected,
    "max_gripper_contact": max_gripper_contact,
    "seed_reproducible": seed_reproducible,
    "records": records,
}

result = OUT / "B395_3_RESULTS.json"

result.write_text(
    json.dumps(
        summary,
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)

env.close()

print()
print("========== B395.3 SUMMARY ==========")
print("SUCCESSFUL_RESETS:", len(records), "/200")
print("INITIAL_FAILURES:", initial_failures)
print("TOTAL_ATTEMPTS:", total_attempts)
print("TOTAL_REJECTED:", total_rejected)
print("ACCEPTANCE_RATE:", round(acceptance_rate, 4))
print("ROLLOUT_FAILURES:", rollout_failures)
print("MAX_ABS_DZ_MM:", round(max_abs_dz, 5))
print("MAX_PENETRATION_MM:", round(max_penetration_mm, 5))
print("MAX_UNEXPECTED:", max_unexpected)
print("MAX_GRIPPER_CONTACT:", max_gripper_contact)
print("SEED_REPRODUCIBLE:", seed_reproducible)
print("RESULT_FILE:", result)
print("TRAINING_STARTED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")

passed = (
    len(records) == 200
    and initial_failures == 0
    and rollout_failures == 0
    and seed_reproducible
)

print("B395.3_STATUS:", "PASS" if passed else "REVIEW")

if not passed:
    raise SystemExit(1)

print("B395.3 COMPLETE")
