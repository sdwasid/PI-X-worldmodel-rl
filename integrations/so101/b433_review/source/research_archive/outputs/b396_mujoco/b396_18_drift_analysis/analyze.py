import json
import os
from pathlib import Path

assert os.environ.get("ACTIVE_SCALE") == "0.0"

root = Path.cwd()

source = (
    root /
    "outputs/b396_mujoco/b396_17_hold_diagnosis/"
    "B396_17_RESULTS.json"
)

out = (
    root /
    "outputs/b396_mujoco/b396_18_drift_analysis/"
    "B396_18_RESULTS.json"
)

data = json.loads(source.read_text(encoding="utf-8"))

results = []

print("========== B396.18 DRIFT ANALYSIS ==========")

for item in data["results"]:

    hold = [
        row for row in item["records"]
        if row["hold"]
    ]

    assert len(hold) == 200

    def first_cross(threshold):
        return next(
            (
                row["step"]
                for row in hold
                if row["slip_mm"] > threshold
            ),
            None,
        )

    slip_penalty = sum(
        0.1 * max(0.0, row["slip_mm"] - 0.5)
        for row in hold
    )

    rotation_penalty = sum(
        0.05 * max(0.0, row["rotation_deg"] - 1.0)
        for row in hold
    )

    tail = hold[-50:]

    drift_start = tail[0]["slip_mm"]
    drift_end = tail[-1]["slip_mm"]

    record = {
        "model": item["model"],
        "x_mm": item["x_mm"],
        "first_over_0_5": first_cross(0.5),
        "first_over_0_8": first_cross(0.8),
        "first_over_0_9": first_cross(0.9),
        "first_over_1_0": first_cross(1.0),
        "last_50_start_slip_mm": drift_start,
        "last_50_end_slip_mm": drift_end,
        "last_50_delta_mm": drift_end - drift_start,
        "cumulative_slip_penalty": slip_penalty,
        "cumulative_rotation_penalty": rotation_penalty,
        "cumulative_hold_penalty": (
            slip_penalty + rotation_penalty
        ),
        "total_reward": item["total_reward"],
    }

    results.append(record)

    print()
    print(
        f"MODEL={item['model']} "
        f"X={item['x_mm']:+.2f}mm"
    )

    print(
        "FIRST_THRESHOLD_STEPS:",
        {
            "0.5mm": record["first_over_0_5"],
            "0.8mm": record["first_over_0_8"],
            "0.9mm": record["first_over_0_9"],
            "1.0mm": record["first_over_1_0"],
        },
    )

    print(
        "LAST_50_DRIFT_DELTA_MM:",
        round(record["last_50_delta_mm"], 6),
    )

    print(
        "CUMULATIVE_SLIP_PENALTY:",
        round(slip_penalty, 6),
    )

    print(
        "CUMULATIVE_ROTATION_PENALTY:",
        round(rotation_penalty, 6),
    )

    print(
        "CUMULATIVE_HOLD_PENALTY:",
        round(
            record["cumulative_hold_penalty"],
            6,
        ),
    )

out.write_text(
    json.dumps(
        {
            "experiment": "B396.18",
            "results": results,
            "active_scale": 0.0,
            "training_started": False,
        },
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)

print()
print("========== B396.18 SUMMARY ==========")
print("TRAJECTORIES:", len(results))
print("HOLD_FRAMES_ANALYZED:", len(results) * 200)
print("RESULT_FILE:", out)
print("ACTIVE_SCALE: 0.0")
print("TRAINING_STARTED: False")
print("B396.18 ANALYSIS COMPLETE")
