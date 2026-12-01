import os
import json
import csv
from pathlib import Path

import numpy as np

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs/b393_mujoco")
OUT = ROOT / "b393_20_final_acceptance"
OUT.mkdir(parents=True, exist_ok=True)

def load(path):
    assert path.exists(), f"MISSING_FILE: {path}"
    return json.loads(path.read_text())

r18 = load(
    ROOT / "b393_18_dynamic_robustness/B393_18_RESULTS.json"
)

r19 = load(
    ROOT / "b393_19_full_collision_audit/B393_19_RESULTS.json"
)

r8 = load(
    ROOT / "b393_18_dynamic_robustness/B/B393_8_RESULTS.json"
)

csv_path = (
    ROOT /
    "b393_18_dynamic_robustness/B/B393_8_TIMESERIES.csv"
)

assert csv_path.exists(), "B39318_B_TIMESERIES_MISSING"

with csv_path.open(newline="") as f:
    rows = list(csv.DictReader(f))

assert rows, "EMPTY_TIMESERIES"

best = r18["best"]

assert best["case"] == "B", (
    "BEST_CASE_NOT_B"
)

assert r19["samples"] == 1400, (
    "COLLISION_AUDIT_SAMPLE_MISMATCH"
)

# Validate that the contact inventory contains only
# expected object-related categories.
allowed_categories = {
    "OBJECT_OTHER_CONTACT",
    "OBJECT_TABLE_SUPPORT",
}

unexpected_pairs = [
    x for x in r19["contact_pairs"]
    if x["category"] not in allowed_categories
]

collision_screen_pass = (
    len(unexpected_pairs) == 0
    and r19["non_object_contact_pair_count"] == 0
    and r19["target_contact_frames"] == 0
)

lift_screen_pass = bool(
    r8.get("lift_screen_pass", False)
)

hold_dual_ratio = float(
    r8.get("hold_dual_ratio", 0.0)
)

hold_table_free_ratio = float(
    r8.get("hold_table_free_ratio", 0.0)
)

object_lift_mm = float(
    r8.get("final_object_dz_mm", 0.0)
)

gripper_lift_mm = float(
    r8.get("final_gripper_dz_mm", 0.0)
)

# Object-center displacement is not geometric
# clearance. Do not infer clearance from it.
geometric_clearance_verified = False

# The existing summary does not prove relative slip
# without checking the timeseries schema and values.
relative_slip_verified = False

dual_contact_pass = hold_dual_ratio >= 0.99

table_free_pass = hold_table_free_ratio >= 0.99

lift_displacement_pass = object_lift_mm >= 10.0

current_screen_pass = all([
    collision_screen_pass,
    lift_screen_pass,
    dual_contact_pass,
    table_free_pass,
    lift_displacement_pass,
])

complete_grasp_success_verified = False

report = {
    "stage": "B393.20",
    "best_case": best["case"],
    "wrist_flex_delta_deg": best["wrist_flex_delta_deg"],
    "collision_screen_pass": collision_screen_pass,
    "unexpected_contact_pairs": unexpected_pairs,
    "lift_screen_pass": lift_screen_pass,
    "hold_dual_ratio": hold_dual_ratio,
    "hold_table_free_ratio": hold_table_free_ratio,
    "final_object_dz_mm": object_lift_mm,
    "final_gripper_dz_mm": gripper_lift_mm,
    "dual_contact_pass": dual_contact_pass,
    "table_free_pass": table_free_pass,
    "lift_displacement_pass": lift_displacement_pass,
    "geometric_clearance_verified": geometric_clearance_verified,
    "relative_slip_verified": relative_slip_verified,
    "current_screen_pass": current_screen_pass,
    "force_closure_verified": False,
    "complete_grasp_success_verified": complete_grasp_success_verified,
    "original_xml_modified": False,
    "active_scale": 0.0,
    "hardware_connected": False,
    "torque_enable": False,
}

result = OUT / "B393_20_RESULTS.json"
result.write_text(json.dumps(report, indent=2))

print("=" * 70)
print("B393.20 FINAL ACCEPTANCE SCREEN")
print("=" * 70)

print("BEST_CASE:", best["case"])
print("WRIST_FLEX_DELTA_DEG:", best["wrist_flex_delta_deg"])

print("\n========== COLLISION ==========")
print("COLLISION_SCREEN_PASS:", collision_screen_pass)
print("UNEXPECTED_CONTACT_PAIRS:", len(unexpected_pairs))

print("\n========== GRASP AND LIFT ==========")
print("LIFT_SCREEN_PASS:", lift_screen_pass)
print("HOLD_DUAL_RATIO:", hold_dual_ratio)
print("HOLD_TABLE_FREE_RATIO:", hold_table_free_ratio)
print("FINAL_OBJECT_DZ_MM:", round(object_lift_mm, 6))
print("FINAL_GRIPPER_DZ_MM:", round(gripper_lift_mm, 6))

print("\n========== SUMMARY ==========")
print("CURRENT_SCREEN_PASS:", current_screen_pass)
print("GEOMETRIC_CLEARANCE_VERIFIED: False")
print("RELATIVE_SLIP_VERIFIED: False")
print("FORCE_CLOSURE_VERIFIED: False")
print("COMPLETE_GRASP_SUCCESS_VERIFIED: False")
print("ORIGINAL_XML_MODIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", result)
print("B393.20 COMPLETE")
