import json
import os
from pathlib import Path

ROOT = Path.cwd()

assert os.environ.get("ACTIVE_SCALE") == "0.0"

source = (
    ROOT /
    "outputs/b396_mujoco/b396_10_evaluation/"
    "B396_10_RESULTS.json"
)

out = (
    ROOT /
    "outputs/b396_mujoco/b396_11_diagnosis/"
    "B396_11_RESULTS.json"
)

data = json.loads(source.read_text(encoding="utf-8"))
records = data["records"]

policies = [
    "ZERO",
    "B394",
    "B395_S060",
    "B396_S100",
    "B396_S060",
]

positions = sorted(set(r["x_mm"] for r in records))

print("========== B396.11 POSITION COMPARISON ==========")

for x in positions:
    print(f"\nX={x:+.2f}mm")

    for policy in policies:
        matches = [
            r for r in records
            if r["policy"] == policy
            and r["x_mm"] == x
        ]

        assert len(matches) == 1, (
            f"RECORD_COUNT_ERROR: {policy} {x}"
        )

        r = matches[0]

        print(
            f"{policy:12s}",
            f"SUCCESS={str(r['success']):5s}",
            f"REWARD={r['total_reward']:.4f}",
        )

print()
print("========== B396.11 REGRESSION ANALYSIS ==========")

comparisons = []

for x in positions:

    baseline = next(
        r for r in records
        if r["policy"] == "B394"
        and r["x_mm"] == x
    )

    candidate = next(
        r for r in records
        if r["policy"] == "B396_S060"
        and r["x_mm"] == x
    )

    if baseline["success"] is True and candidate["success"] is False:
        status = "REGRESSION"
    elif baseline["success"] is False and candidate["success"] is True:
        status = "IMPROVEMENT"
    elif baseline["success"] is True and candidate["success"] is True:
        status = "BOTH_PASS"
    elif baseline["success"] is False and candidate["success"] is False:
        status = "BOTH_FAIL"
    else:
        status = "UNKNOWN"

    item = {
        "x_mm": x,
        "baseline_success": baseline["success"],
        "candidate_success": candidate["success"],
        "status": status,
        "reward_delta": (
            candidate["total_reward"]
            - baseline["total_reward"]
        ),
        "baseline_final_info": baseline.get("final_info", {}),
        "candidate_final_info": candidate.get("final_info", {}),
    }

    comparisons.append(item)

    print(
        f"X={x:+.2f}mm",
        f"STATUS={status}",
        f"REWARD_DELTA={item['reward_delta']:+.4f}",
    )

counts = {
    status: sum(r["status"] == status for r in comparisons)
    for status in [
        "REGRESSION",
        "IMPROVEMENT",
        "BOTH_PASS",
        "BOTH_FAIL",
        "UNKNOWN",
    ]
}

print()
print("========== B396.11 SUMMARY ==========")

for key, value in counts.items():
    print(f"{key}: {value}")

print("ACTIVE_SCALE:", os.environ["ACTIVE_SCALE"])
print("TRAINING_STARTED: False")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")

out.write_text(
    json.dumps(
        {
            "experiment": "B396.11",
            "comparisons": comparisons,
            "counts": counts,
            "note": (
                "Only previously saved final_info is available. "
                "Detailed failure causes require trajectory diagnostics."
            ),
        },
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)

print("RESULT_FILE:", out)
print("B396.11 DIAGNOSIS COMPLETE")
