import json
import os
from pathlib import Path

import numpy as np

ROOT = Path.cwd()

SOURCE = ROOT / (
    "outputs/b396_mujoco/"
    "b396_31_contact_direction/"
    "B396_31_RESULTS.json"
)

OUT = ROOT / (
    "outputs/b396_mujoco/"
    "b396_32_contact_analysis/"
    "B396_32_RESULTS.json"
)

assert os.environ.get("ACTIVE_SCALE") == "0.0"

data = json.loads(
    SOURCE.read_text(encoding="utf-8")
)

results = []

print("========== B396.32 CONTACT ANALYSIS ==========")

for item in data["results"]:

    frames = item["frames"]

    assert len(frames) == 200

    relative = np.asarray(
        [
            frame["relative_local_mm"]
            for frame in frames
        ],
        dtype=np.float64
    )

    delta = np.diff(relative, axis=0)

    final_drift = relative[-1] - relative[0]

    drift_norm = float(
        np.linalg.norm(final_drift)
    )

    direction = (
        final_drift / drift_norm
        if drift_norm > 1e-12
        else np.zeros(3)
    )

    pair_records = {}

    for frame in frames:

        for contact in frame["contacts"]:

            pair = contact["pair"]

            pair_records.setdefault(
                pair, []
            ).append(contact)

    pair_results = {}

    for pair, records in pair_records.items():

        velocities = np.asarray(
            [
                r["tangent_local_mm_s"]
                for r in records
            ],
            dtype=np.float64
        )

        speeds = np.linalg.norm(
            velocities, axis=1
        )

        projected = velocities @ direction

        mean_velocity = velocities.mean(axis=0)

        mean_projection = float(
            np.mean(projected)
        )

        positive_fraction = float(
            np.mean(projected > 0)
        )

        pair_results[pair] = {
            "samples": len(records),
            "mean_velocity_local_mm_s": (
                mean_velocity.tolist()
            ),
            "mean_speed_mm_s": float(
                np.mean(speeds)
            ),
            "mean_projection_mm_s": (
                mean_projection
            ),
            "positive_projection_fraction": (
                positive_fraction
            ),
            "mean_abs_projection_mm_s": float(
                np.mean(np.abs(projected))
            ),
        }

    result = {
        "x_mm": item["x_mm"],
        "hold_frames": len(frames),
        "final_drift_local_mm": (
            final_drift.tolist()
        ),
        "final_drift_norm_mm": drift_norm,
        "drift_direction_local": (
            direction.tolist()
        ),
        "mean_step_drift_local_mm": (
            delta.mean(axis=0).tolist()
        ),
        "contact_pairs": pair_results,
    }

    results.append(result)

    print()
    print(
        "POSITION_X_MM:",
        item["x_mm"]
    )

    print(
        "FINAL_DRIFT_LOCAL_MM:",
        np.round(
            final_drift, 6
        ).tolist()
    )

    print(
        "FINAL_DRIFT_NORM_MM:",
        round(drift_norm, 6)
    )

    print(
        "DRIFT_DIRECTION_LOCAL:",
        np.round(
            direction, 6
        ).tolist()
    )

    for pair, stats in pair_results.items():

        print()
        print("PAIR:", pair)

        print(
            "MEAN_PROJECTION_MM_S:",
            round(
                stats["mean_projection_mm_s"],
                6
            )
        )

        print(
            "POSITIVE_PROJECTION_FRACTION:",
            round(
                stats["positive_projection_fraction"],
                6
            )
        )

        print(
            "MEAN_ABS_PROJECTION_MM_S:",
            round(
                stats["mean_abs_projection_mm_s"],
                6
            )
        )

OUT.parent.mkdir(
    parents=True,
    exist_ok=True
)

OUT.write_text(
    json.dumps(
        {
            "experiment": "B396.32",
            "results": results,
            "active_scale": 0.0,
            "simulation_started": False,
            "training_started": False,
        },
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

print()
print("========== B396.32 SUMMARY ==========")
print("TRAJECTORIES:", len(results))
print("SIMULATION_STARTED: False")
print("TRAINING_STARTED: False")
print("ACTIVE_SCALE: 0.0")
print("RESULT_FILE:", OUT)
print("B396.32 CONTACT ANALYSIS COMPLETE")
