import json
import os
from pathlib import Path

ROOT = Path.cwd()

assert os.environ.get("ACTIVE_SCALE") == "0.0"

OUT = (
    ROOT /
    "outputs/b396_mujoco/b396_13_reward_analysis"
)

SOURCE = (
    ROOT /
    "outputs/b396_mujoco/b396_12_failure_analysis/"
    "B396_12_RESULTS.json"
)

data = json.loads(
    SOURCE.read_text(encoding="utf-8")
)

failures = data["failures"]


def slip_penalty(slip_mm):
    return 0.1 * max(0.0, slip_mm - 0.5)


def rotation_penalty(rotation_deg):
    return 0.05 * max(0.0, rotation_deg - 1.0)


print("========== B396.13 REWARD SENSITIVITY ==========")

print()
print("SLIP PENALTY TABLE")

for slip in [0.5, 0.8, 0.9, 1.0, 1.1, 1.2, 1.5, 2.0]:

    penalty = slip_penalty(slip)

    print(
        f"SLIP={slip:.2f}mm "
        f"PENALTY={penalty:.5f}"
    )

print()
print("ROTATION PENALTY TABLE")

for rotation in [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]:

    penalty = rotation_penalty(rotation)

    print(
        f"ROTATION={rotation:.2f}deg "
        f"PENALTY={penalty:.5f}"
    )

print()
print("========== FAILURE PENALTY COMPARISON ==========")

records = []

for failure in failures:

    x = failure["x_mm"]

    for name, key in [
        ("B394", "baseline_final_info"),
        ("B396", "candidate_final_info"),
    ]:

        info = failure[key]

        slip = float(info["max_slip_mm"])
        rotation = float(info["max_rotation_deg"])
        hold_ratio = float(info["hold_success_ratio"])

        sp = slip_penalty(slip)
        rp = rotation_penalty(rotation)

        record = {
            "x_mm": x,
            "model": name,
            "max_slip_mm": slip,
            "max_rotation_deg": rotation,
            "hold_ratio": hold_ratio,
            "slip_penalty_at_max": sp,
            "rotation_penalty_at_max": rp,
            "combined_penalty_at_max": sp + rp,
        }

        records.append(record)

        print(
            f"X={x:+.2f}mm "
            f"MODEL={name} "
            f"SLIP={slip:.4f} "
            f"HOLD={hold_ratio:.3f} "
            f"SLIP_PENALTY={sp:.5f} "
            f"ROT_PENALTY={rp:.5f} "
            f"COMBINED={sp+rp:.5f}"
        )

result = {
    "experiment": "B396.13",
    "records": records,
    "note": (
        "Penalties calculated at episode maximum values. "
        "These are not actual cumulative reward penalties."
    ),
    "active_scale": 0.0,
    "training_started": False,
}

OUT.mkdir(parents=True, exist_ok=True)

path = OUT / "B396_13_RESULTS.json"

path.write_text(
    json.dumps(
        result,
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)

print()
print("========== B396.13 SUMMARY ==========")
print("FAILURE_POSITIONS:", len(failures))
print("POLICY_RECORDS:", len(records))
print("REWARD_FORMULA_CHECK: COMPLETE")
print("RESULT_FILE:", path)
print("ACTIVE_SCALE:", os.environ["ACTIVE_SCALE"])
print("TRAINING_STARTED: False")
print("B396.13 ANALYSIS COMPLETE")
