import os
import json
from pathlib import Path

import numpy as np

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path.cwd()

SRC = ROOT / (
    "outputs/b396_mujoco/b396_46_contact_dynamics/"
    "B396_46_RESULTS.json"
)

OUT = ROOT / (
    "outputs/b396_mujoco/b396_47_slip_analysis/"
    "B396_47_RESULTS.json"
)

assert SRC.is_file()

data = json.loads(SRC.read_text(encoding="utf-8"))

results = []

print("========== B396.47 SLIP ANALYSIS ==========")

for episode in data["results"]:

    s = episode["summary"]
    records = episode["records"]

    assert len(records) == 200

    error = np.asarray(
        [r["error_mm"] for r in records],
        dtype=float,
    )

    delta = np.diff(error, axis=0)

    displacement = np.linalg.norm(error, axis=1)

    step_motion = np.linalg.norm(delta, axis=1)

    y = error[:, 1]

    positive_y = int(np.sum(np.diff(y) > 0))
    negative_y = int(np.sum(np.diff(y) < 0))

    fixed_ratio = []
    moving_ratio = []

    for r in records:
        for side, target in [
            ("fixed", fixed_ratio),
            ("moving", moving_ratio),
        ]:
            ratio = r["contacts"][side]["ratio"]
            if ratio is not None:
                target.append(float(ratio))

    fixed_ratio = np.asarray(fixed_ratio)
    moving_ratio = np.asarray(moving_ratio)

    print()
    print(f"========== X={s['x_mm']:+.2f}mm ==========")

    print(
        "FINAL_ERROR_MM:",
        np.round(error[-1], 6).tolist(),
    )

    print(
        "MAX_DISPLACEMENT_MM:",
        round(float(displacement.max()), 6),
    )

    print(
        "MEAN_STEP_MOTION_MM:",
        round(float(step_motion.mean()), 8),
    )

    print(
        "MAX_STEP_MOTION_MM:",
        round(float(step_motion.max()), 8),
    )

    print(
        "Y_POSITIVE_STEPS:",
        positive_y,
    )

    print(
        "Y_NEGATIVE_STEPS:",
        negative_y,
    )

    print(
        "FIXED_FORCE_RATIO_MEAN:",
        round(float(fixed_ratio.mean()), 6),
    )

    print(
        "FIXED_FORCE_RATIO_MAX:",
        round(float(fixed_ratio.max()), 6),
    )

    print(
        "MOVING_FORCE_RATIO_MEAN:",
        round(float(moving_ratio.mean()), 6),
    )

    print(
        "MOVING_FORCE_RATIO_MAX:",
        round(float(moving_ratio.max()), 6),
    )

    for start, end in [
        (0, 50),
        (50, 100),
        (100, 150),
        (150, 200),
    ]:
        segment = error[start:end]

        print(
            f"WINDOW={start + 1:03d}-{end:03d} "
            f"START={np.round(segment[0], 6).tolist()} "
            f"END={np.round(segment[-1], 6).tolist()}"
        )

    results.append({
        "x_mm": s["x_mm"],
        "final_error_mm": error[-1].tolist(),
        "max_displacement_mm": float(displacement.max()),
        "mean_step_motion_mm": float(step_motion.mean()),
        "positive_y_steps": positive_y,
        "negative_y_steps": negative_y,
        "fixed_force_ratio_mean": float(fixed_ratio.mean()),
        "moving_force_ratio_mean": float(moving_ratio.mean()),
    })

OUT.parent.mkdir(parents=True, exist_ok=True)

OUT.write_text(
    json.dumps(
        {
            "experiment": "B396.47",
            "results": results,
            "active_scale": 0.0,
            "training_started": False,
            "hardware_deployment_allowed": False,
        },
        indent=2,
    ),
    encoding="utf-8",
)

print()
print("========== B396.47 SUMMARY ==========")
print("TRAJECTORIES:", len(results))
print("ACTIVE_SCALE: 0.0")
print("TRAINING_STARTED: False")
print("HARDWARE_DEPLOYMENT_ALLOWED: False")
print("RESULT_FILE:", OUT)
print("B396.47 SLIP ANALYSIS COMPLETE")
