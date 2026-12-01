import json
import os
from pathlib import Path

import numpy as np

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs/b392_mujoco")
OUT = ROOT / "b392_68_feasibility"
OUT.mkdir(parents=True, exist_ok=True)

p66 = json.loads((
    ROOT / "b392_66_gripper_geometry/B392_66_RESULTS.json"
).read_text())

p67 = json.loads((
    ROOT / "b392_67_closure_direction/B392_67_RESULTS.json"
).read_text())

rows = []

print("=" * 72)
print("B392.68 GRASP GEOMETRY FEASIBILITY")
print("=" * 72)

for dy in [-2, 0]:

    states = {
        float(r["angle_deg"]): r
        for r in p66["results"]
        if r["dy_mm"] == dy
    }

    assert 19.0 in states
    assert 17.0 in states

    s19 = states[19.0]
    s17 = states[17.0]

    f19 = np.asarray(s19["fixed_center_mm"])
    m19 = np.asarray(s19["moving_center_mm"])

    f17 = np.asarray(s17["fixed_center_mm"])
    m17 = np.asarray(s17["moving_center_mm"])

    dx19 = float(f19[0] - m19[0])
    dx17 = float(f17[0] - m17[0])

    dz19 = float(f19[2] - m19[2])
    dz17 = float(f17[2] - m17[2])

    # Descriptive finite difference only.
    # No extrapolation beyond the sampled joint range.
    improvement_x = dx19 - dx17

    reduction_pct = (
        100.0 * improvement_x / abs(dx19)
        if abs(dx19) > 1e-9 else 0.0
    )

    row = {
        "dy_mm": dy,
        "dx_19_mm": dx19,
        "dx_17_mm": dx17,
        "dz_19_mm": dz19,
        "dz_17_mm": dz17,
        "x_improvement_mm": improvement_x,
        "x_reduction_pct": reduction_pct,
        "remaining_x_offset_mm": abs(dx17),
        "closing_alone_aligns_centers": abs(dx17) <= 2.0
    }

    rows.append(row)

    print(f"\nDY={dy:+} mm")
    print("DX_19_MM:", round(dx19, 4))
    print("DX_17_MM:", round(dx17, 4))
    print("DZ_19_MM:", round(dz19, 4))
    print("DZ_17_MM:", round(dz17, 4))
    print("X_IMPROVEMENT_MM:", round(improvement_x, 4))
    print("X_REDUCTION_PCT:", round(reduction_pct, 2))
    print("REMAINING_X_OFFSET_MM:", round(abs(dx17), 4))
    print(
        "CLOSING_ALONE_ALIGNS_CENTERS:",
        row["closing_alone_aligns_centers"]
    )

assert len(rows) == 2

report = {
    "stage": "B392.68",
    "results": rows,
    "center_alignment_threshold_mm": 2.0,
    "threshold_is_diagnostic_not_grasp_criterion": True,
    "collision_safety_verified": False,
    "force_closure_verified": False,
    "dynamic_grasp_verified": False,
    "original_xml_modified": False,
    "active_scale": 0.0,
    "hardware_connected": False,
    "torque_enable": False
}

path = OUT / "B392_68_RESULTS.json"
path.write_text(json.dumps(report, indent=2))

print("\n========== SUMMARY ==========")
print("EVALUATED:", len(rows))
print(
    "CENTER_ALIGNED_AT_17_DEG:",
    sum(r["closing_alone_aligns_centers"] for r in rows)
)
print("COLLISION_SAFETY_VERIFIED: False")
print("FORCE_CLOSURE_VERIFIED: False")
print("DYNAMIC_GRASP_VERIFIED: False")
print("ORIGINAL_XML_MODIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", path)
print("B392.68 COMPLETE")
