import os
import json
from pathlib import Path

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs/b393_mujoco")
OUT = ROOT / "b393_20_2_final_fix"
OUT.mkdir(parents=True, exist_ok=True)

def load(path):
    assert path.exists(), f"MISSING: {path}"
    return json.loads(path.read_text())

r8 = load(
    ROOT / "b393_18_dynamic_robustness/B/B393_8_RESULTS.json"
)

r18 = load(
    ROOT / "b393_18_dynamic_robustness/B393_18_RESULTS.json"
)

r19 = load(
    ROOT / "b393_19_full_collision_audit/B393_19_RESULTS.json"
)

assert r18["best"]["case"] == "B"

# Correct nested JSON field access.
final = r8["final"]

object_dz = float(final["object_dz_mm"])
gripper_dz = float(final["gripper_dz_mm"])

hold_dual = float(r8["hold_dual_ratio"])
hold_table_free = float(r8["hold_table_free_ratio"])

lift_pass = r8["lift_screen_pass"] is True

collision_pass = (
    r19["non_object_contact_pair_count"] == 0
    and r19["target_contact_frames"] == 0
)

displacement_pass = (
    object_dz >= 10.0
    and gripper_dz > 0.0
)

dual_contact_pass = hold_dual >= 0.99
table_free_pass = hold_table_free >= 0.99

current_screen_pass = all([
    lift_pass,
    collision_pass,
    displacement_pass,
    dual_contact_pass,
    table_free_pass,
])

report = {
    "stage": "B393.20.2",
    "best_case": "B",
    "wrist_flex_delta_deg": -0.25,
    "object_dz_mm": object_dz,
    "gripper_dz_mm": gripper_dz,
    "hold_dual_ratio": hold_dual,
    "hold_table_free_ratio": hold_table_free,
    "lift_screen_pass": lift_pass,
    "collision_screen_pass": collision_pass,
    "displacement_pass": displacement_pass,
    "dual_contact_pass": dual_contact_pass,
    "table_free_pass": table_free_pass,
    "current_screen_pass": current_screen_pass,
    "geometric_clearance_verified": False,
    "relative_slip_verified": False,
    "force_closure_verified": False,
    "complete_grasp_success_verified": False,
    "original_xml_modified": False,
    "active_scale": 0.0,
    "hardware_connected": False,
    "torque_enable": False,
}

result = OUT / "B393_20_2_RESULTS.json"
result.write_text(json.dumps(report, indent=2))

print("=" * 70)
print("B393.20.2 FINAL ACCEPTANCE")
print("=" * 70)

print("BEST_CASE:", report["best_case"])
print("WRIST_FLEX_DELTA_DEG:", report["wrist_flex_delta_deg"])

print("\n========== GRASP AND LIFT ==========")
print("OBJECT_DZ_MM:", round(object_dz, 6))
print("GRIPPER_DZ_MM:", round(gripper_dz, 6))
print("HOLD_DUAL_RATIO:", hold_dual)
print("HOLD_TABLE_FREE_RATIO:", hold_table_free)

print("\n========== ACCEPTANCE ==========")
print("LIFT_SCREEN_PASS:", lift_pass)
print("COLLISION_SCREEN_PASS:", collision_pass)
print("DISPLACEMENT_PASS:", displacement_pass)
print("DUAL_CONTACT_PASS:", dual_contact_pass)
print("TABLE_FREE_PASS:", table_free_pass)

print("\n========== FINAL SUMMARY ==========")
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
print("B393.20.2 COMPLETE")
