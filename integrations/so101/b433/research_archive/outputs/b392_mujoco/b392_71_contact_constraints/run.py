import os
import json
from pathlib import Path

import numpy as np

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs/b392_mujoco")
OUT = ROOT / "b392_71_contact_constraints"
OUT.mkdir(parents=True, exist_ok=True)

p62 = json.loads((
    ROOT /
    "b392_62_opposing_contact/B392_62_RESULTS.json"
).read_text())

p66 = json.loads((
    ROOT /
    "b392_66_gripper_geometry/B392_66_RESULTS.json"
).read_text())

p69 = json.loads((
    ROOT /
    "b392_69_wrist_optimization/B392_69_RESULTS.json"
).read_text())

p70 = json.loads((
    ROOT /
    "b392_70_collision_root_cause/B392_70_RESULTS.json"
).read_text())

print("=" * 72)
print("B392.71 CONTACT CONSTRAINT BASELINE")
print("=" * 72)

baseline = []

for dy in [-2, 0]:

    matches = [
        r for r in p66["results"]
        if r["dy_mm"] == dy
        and r["angle_deg"] == 19
    ]

    assert len(matches) == 1

    r = matches[0]

    f = np.asarray(r["fixed_center_mm"])
    m = np.asarray(r["moving_center_mm"])

    dx = float(f[0] - m[0])
    dz = float(f[2] - m[2])

    xz_error = float(np.hypot(dx, dz))

    row = {
        "source": "B392.62",
        "dy_mm": dy,
        "xz_error_mm": xz_error,
        "fixed_center_mm": f.tolist(),
        "moving_center_mm": m.tolist()
    }

    baseline.append(row)

    print(
        f"BASELINE DY={dy:+}",
        f"XZ_ERROR={xz_error:.4f}",
        f"FIXED_Y={f[1]:.3f}",
        f"MOVING_Y={m[1]:.3f}"
    )

best = p69["best_screening_candidate"]

print("\n========== OPTIMIZED GEOMETRY ==========")

print(
    "XZ_ERROR_MM:",
    round(best["xz_error_mm"], 4)
)

print(
    "OPEN_TOTAL_PEN_MM:",
    round(best["open_pen_mm"], 4)
)

print(
    "FIRST_DUAL:",
    best["first_dual"]
)

print(
    "FIRST_BLOCKER:",
    best["first_blocker"]
)

angles = {
    float(r["angle_deg"]): r
    for r in p70["results"]
}

assert 45.0 in angles
assert 35.25 in angles
assert 19.0 in angles

def classify(row):
    contacts = row["contacts"]

    table = [
        c for c in contacts
        if c["geom"] == "b386_table"
    ]

    jaw = [
        c for c in contacts
        if (
            c["geom"].startswith("fixed_jaw")
            or "moving_jaw" in c["geom"]
            or "moving_jaw" in c["body"]
        )
    ]

    return {
        "table_pen_mm": max(
            [c["penetration_mm"] for c in table],
            default=0.0
        ),
        "jaw_pen_mm": max(
            [c["penetration_mm"] for c in jaw],
            default=0.0
        ),
        "fixed_count": row["fixed_count"],
        "moving_count": row["moving_count"]
    }

diagnostics = {}

for angle in [45.0, 35.25, 19.0]:

    r = classify(angles[angle])
    diagnostics[str(angle)] = r

    print(f"\nANGLE={angle}")

    print(
        "TABLE_PEN_MM:",
        round(r["table_pen_mm"], 4)
    )

    print(
        "JAW_PEN_MM:",
        round(r["jaw_pen_mm"], 4)
    )

    print(
        "FIXED_CONTACTS:",
        r["fixed_count"]
    )

    print(
        "MOVING_CONTACTS:",
        r["moving_count"]
    )

report = {
    "stage": "B392.71",
    "baseline": baseline,
    "optimized_xz_error_mm":
        best["xz_error_mm"],
    "diagnostics": diagnostics,
    "contact_constraint_optimization_executed": False,
    "collision_safety_verified": False,
    "force_closure_verified": False,
    "dynamic_grasp_verified": False,
    "original_xml_modified": False,
    "active_scale": 0.0,
    "hardware_connected": False,
    "torque_enable": False
}

output = OUT / "B392_71_RESULTS.json"
output.write_text(json.dumps(report, indent=2))

print("\n========== SUMMARY ==========")
print("BASELINES:", len(baseline))
print("DIAGNOSTIC_ANGLES:", len(diagnostics))
print("CONTACT_CONSTRAINT_OPTIMIZATION_EXECUTED: False")
print("COLLISION_SAFETY_VERIFIED: False")
print("FORCE_CLOSURE_VERIFIED: False")
print("DYNAMIC_GRASP_VERIFIED: False")
print("ORIGINAL_XML_MODIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", output)
print("B392.71 COMPLETE")
