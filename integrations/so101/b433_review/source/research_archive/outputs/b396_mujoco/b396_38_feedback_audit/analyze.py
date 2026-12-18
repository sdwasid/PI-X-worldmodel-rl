import json
import os
from pathlib import Path

import numpy as np

ROOT = Path.cwd()

SOURCE = ROOT / (
    "outputs/b396_mujoco/"
    "b396_37_jacobian_feedback/"
    "B396_37_RESULTS.json"
)

OUT = ROOT / (
    "outputs/b396_mujoco/"
    "b396_38_feedback_audit/"
    "B396_38_RESULTS.json"
)

assert os.environ.get("ACTIVE_SCALE") == "0.0"
assert SOURCE.is_file()

data = json.loads(
    SOURCE.read_text(encoding="utf-8")
)

results = []

print("========== B396.38 FEEDBACK AUDIT ==========")

for item in data["results"]:

    records = item["hold_records"]

    assert len(records) == 200

    corrections = np.asarray(
        [r["correction"] for r in records],
        dtype=np.float64
    )

    errors = np.asarray(
        [r["error_mm"] for r in records],
        dtype=np.float64
    )

    heights = np.asarray(
        [r["object_dz_mm"] for r in records],
        dtype=np.float64
    )

    clearance = np.asarray(
        [r["clearance_mm"] for r in records],
        dtype=np.float64
    )

    assert corrections.shape == (200, 6)
    assert errors.shape == (200, 3)

    saturated = (
        np.abs(corrections) >= 0.019999
    )

    stats = {
        "mode": item["mode"],
        "x_mm": item["x_mm"],
        "success": item["success"],
        "hold_ratio": item["hold_ratio"],
        "max_slip_mm": item["max_slip_mm"],
        "max_rotation_deg": item["max_rotation_deg"],
        "saturation_fraction_by_dim": (
            saturated.mean(axis=0).tolist()
        ),
        "mean_abs_correction_by_dim": (
            np.abs(corrections).mean(axis=0).tolist()
        ),
        "max_abs_correction_by_dim": (
            np.abs(corrections).max(axis=0).tolist()
        ),
        "mean_correction_by_dim": (
            corrections.mean(axis=0).tolist()
        ),
        "final_error_mm": errors[-1].tolist(),
        "height_start_mm": float(heights[0]),
        "height_end_mm": float(heights[-1]),
        "height_delta_mm": float(
            heights[-1] - heights[0]
        ),
        "min_height_mm": float(heights.min()),
        "min_clearance_mm": float(clearance.min()),
    }

    results.append(stats)

    print()
    print(
        f"MODE={item['mode']} "
        f"X={item['x_mm']:+.2f}mm"
    )

    print(
        "SATURATION_FRACTION_BY_DIM:",
        np.round(
            stats["saturation_fraction_by_dim"], 4
        ).tolist()
    )

    print(
        "MEAN_ABS_CORRECTION_BY_DIM:",
        np.round(
            stats["mean_abs_correction_by_dim"], 6
        ).tolist()
    )

    print(
        "MEAN_CORRECTION_BY_DIM:",
        np.round(
            stats["mean_correction_by_dim"], 6
        ).tolist()
    )

    print(
        "FINAL_ERROR_MM:",
        np.round(
            stats["final_error_mm"], 6
        ).tolist()
    )

    print(
        "HEIGHT_DELTA_MM:",
        round(
            stats["height_delta_mm"], 6
        )
    )

    print(
        "MIN_HEIGHT_MM:",
        round(
            stats["min_height_mm"], 6
        )
    )

    print(
        "MIN_CLEARANCE_MM:",
        round(
            stats["min_clearance_mm"], 6
        )
    )


# 比较不同增益的实际动作差异。
comparisons = []

for x in [13.25, 14.25]:

    by_mode = {
        item["mode"]: np.asarray(
            [
                r["correction"]
                for r in item["hold_records"]
            ],
            dtype=np.float64
        )
        for item in data["results"]
        if float(item["x_mm"]) == x
    }

    for mode_a, mode_b in [
        ("JAC_025", "JAC_050"),
        ("JAC_050", "JAC_100"),
        ("JAC_025", "JAC_100"),
    ]:

        a = by_mode[mode_a]
        b = by_mode[mode_b]

        diff = np.abs(a - b)

        comparison = {
            "x_mm": x,
            "mode_a": mode_a,
            "mode_b": mode_b,
            "mean_abs_difference": float(
                diff.mean()
            ),
            "max_abs_difference": float(
                diff.max()
            ),
        }

        comparisons.append(comparison)

        print()
        print(
            f"COMPARE X={x:+.2f} "
            f"{mode_a} VS {mode_b}"
        )

        print(
            "MEAN_ABS_ACTION_DIFFERENCE:",
            round(
                comparison["mean_abs_difference"],
                8
            )
        )

        print(
            "MAX_ABS_ACTION_DIFFERENCE:",
            round(
                comparison["max_abs_difference"],
                8
            )
        )


OUT.parent.mkdir(
    parents=True,
    exist_ok=True
)

OUT.write_text(
    json.dumps(
        {
            "experiment": "B396.38",
            "results": results,
            "comparisons": comparisons,
            "active_scale": 0.0,
            "simulation_started": False,
            "training_started": False,
            "hardware_deployment_allowed": False,
        },
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

print()
print("========== B396.38 SUMMARY ==========")
print("TRAJECTORIES:", len(results))
print("SIMULATION_STARTED: False")
print("TRAINING_STARTED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_DEPLOYMENT_ALLOWED: False")
print("RESULT_FILE:", OUT)
print("B396.38 FEEDBACK AUDIT COMPLETE")
