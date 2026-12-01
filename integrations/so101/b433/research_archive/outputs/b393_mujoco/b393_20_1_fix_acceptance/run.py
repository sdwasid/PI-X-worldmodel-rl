import os
import json
from pathlib import Path

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs/b393_mujoco")
OUT = ROOT / "b393_20_1_fix_acceptance"
OUT.mkdir(parents=True, exist_ok=True)

def load(path):
    assert path.exists(), f"MISSING_FILE: {path}"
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

print("=" * 70)
print("B393.20.1 RESULT FIELD AUDIT")
print("=" * 70)

print("\n========== B393.8 JSON KEYS ==========")

for key, value in r8.items():
    print(f"{key}: {value}")

def find_numeric(data, candidates):
    for key in candidates:
        if key in data:
            value = data[key]

            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return key, float(value)

    return None, None

object_key, object_dz = find_numeric(
    r8,
    [
        "final_object_dz_mm",
        "object_final_dz_mm",
        "object_dz_mm",
        "final_obj_dz_mm",
        "object_lift_mm",
    ]
)

gripper_key, gripper_dz = find_numeric(
    r8,
    [
        "final_gripper_dz_mm",
        "gripper_final_dz_mm",
        "gripper_dz_mm",
        "final_grip_dz_mm",
        "gripper_lift_mm",
    ]
)

# Missing data must remain unknown.
# Never silently replace missing values with zero.
print("\n========== FIELD RESOLUTION ==========")

print("OBJECT_DZ_KEY:", object_key)
print("OBJECT_DZ_MM:", object_dz)

print("GRIPPER_DZ_KEY:", gripper_key)
print("GRIPPER_DZ_MM:", gripper_dz)

lift_screen_pass = (
    r8.get("lift_screen_pass") is True
)

hold_dual_ratio = float(
    r8["hold_dual_ratio"]
)

hold_table_free_ratio = float(
    r8["hold_table_free_ratio"]
)

collision_pass = (
    r19["non_object_contact_pair_count"] == 0
    and r19["target_contact_frames"] == 0
)

displacement_verified = (
    object_dz is not None
    and gripper_dz is not None
)

displacement_pass = (
    displacement_verified
    and object_dz >= 10.0
    and gripper_dz > 0.0
)

current_screen_pass = all([
    lift_screen_pass,
    hold_dual_ratio >= 0.99,
    hold_table_free_ratio >= 0.99,
    collision_pass,
    displacement_pass,
])

report = {
    "stage": "B393.20.1",
    "best_case": r18["best"]["case"],
    "object_dz_key": object_key,
    "object_dz_mm": object_dz,
    "gripper_dz_key": gripper_key,
    "gripper_dz_mm": gripper_dz,
    "displacement_verified": displacement_verified,
    "displacement_pass": displacement_pass,
    "lift_screen_pass": lift_screen_pass,
    "hold_dual_ratio": hold_dual_ratio,
    "hold_table_free_ratio": hold_table_free_ratio,
    "collision_screen_pass": collision_pass,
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

result = OUT / "B393_20_1_RESULTS.json"

result.write_text(
    json.dumps(report, indent=2)
)

print("\n========== B393.20.1 SUMMARY ==========")

print("BEST_CASE:", report["best_case"])
print("DISPLACEMENT_VERIFIED:", displacement_verified)
print("DISPLACEMENT_PASS:", displacement_pass)
print("OBJECT_DZ_MM:", object_dz)
print("GRIPPER_DZ_MM:", gripper_dz)
print("LIFT_SCREEN_PASS:", lift_screen_pass)
print("HOLD_DUAL_RATIO:", hold_dual_ratio)
print("HOLD_TABLE_FREE_RATIO:", hold_table_free_ratio)
print("COLLISION_SCREEN_PASS:", collision_pass)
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
print("B393.20.1 COMPLETE")
