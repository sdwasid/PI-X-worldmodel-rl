import json
import math
from pathlib import Path

BASE = Path("outputs/b409_mujoco")
SRC = BASE / "B409_7_4/YM2/EP56/B409_7_4_EP56.json"
OUT = BASE / "B409_7_5"

assert SRC.is_file(), SRC

d = json.loads(SRC.read_text())
rows = d["records"]

assert len(rows) == 359

latch = d.get("gripper_latch_step")
assert latch is not None

lift_rows = [
    r for r in rows
    if r.get("b611_phase") in ("LIFT", "COMPLETE")
]

assert lift_rows, "NO_LIFT_PHASE"

start = lift_rows[0]
final = rows[-1]
tail = rows[-10:]

z0 = float(start["object_xyz"][2])
zf = float(final["object_xyz"][2])

final_rise_mm = (zf - z0) * 1000

def both(r):
    return bool(
        r.get("fixed_pad_contact")
        and r.get("moving_pad_contact")
    )

def opposing(r):
    return bool(r.get("b7_opposing_contact"))

def finite_slip(r):
    v = r.get("relative_slip_mm")
    return (
        isinstance(v, (int, float))
        and math.isfinite(v)
        and v <= 5.0
    )

no_abort = (
    d.get("b611_abort_reason") is None
    and all(
        r.get("b611_phase") != "ABORT"
        for r in rows
    )
)

checks = {
    "final_object_rise_ge_50mm": final_rise_mm >= 50.0,
    "max_slip_le_5mm": (
        float(d["max_relative_slip_mm"]) <= 5.0
    ),
    "no_abort": no_abort,
    "last_10_both_contact": all(map(both, tail)),
    "last_10_opposing_contact": all(map(opposing, tail)),
    "last_10_slip_valid": all(map(finite_slip, tail)),
    "last_10_no_support_contact": all(
        not bool(r.get("support_contact"))
        for r in tail
    ),
    "lift_command_reached_60mm": (
        float(d.get("b611_lift_progress_mm", 0)) >= 59.9
    ),
}

print("========== B409.7.5 PHYSICAL VERIFICATION ==========")
print("LATCH_STEP:", latch)
print("FIRST_LIFT_STEP:", start["step"])
print("FINAL_STEP:", final["step"])
print("FINAL_PHASE:", d.get("b611_phase"))
print("FINAL_OBJECT_RISE_MM:", round(final_rise_mm, 4))
print("MAX_OBJECT_RISE_MM:", d.get("b611_max_object_rise_mm"))
print("MAX_SLIP_MM:", d.get("max_relative_slip_mm"))
print("LIFT_PROGRESS_MM:", d.get("b611_lift_progress_mm"))

print("\n========== LAST 10 FRAMES ==========")

for r in tail:
    rise = (
        float(r["object_xyz"][2]) - z0
    ) * 1000

    print(
        "STEP:", r["step"],
        "PHASE:", r.get("b611_phase"),
        "RISE_MM:", round(rise, 3),
        "BOTH:", both(r),
        "OPPOSING:", opposing(r),
        "SUPPORT:", r.get("support_contact"),
        "SLIP_MM:", r.get("relative_slip_mm"),
    )

print("\n========== CHECKS ==========")

for key, value in checks.items():
    print(key, "PASS" if value else "FAIL")

physical_pass = all(checks.values())

report = {
    "stage": "B409.7.5",
    "source": str(SRC),
    "checks": checks,
    "final_object_rise_mm": final_rise_mm,
    "maximum_object_rise_mm": d.get("b611_max_object_rise_mm"),
    "max_slip_mm": d.get("max_relative_slip_mm"),
    "original_phase": d.get("b611_phase"),
    "original_success_flag": d.get("b611_guarded_lift_verified"),
    "independent_physical_checks_pass": physical_pass,
    "original_report_modified": False,
    "simulation_rerun": False,
    "robot_connected": False,
    "torque_enabled": False,
    "active_scale": 0.0,
}

path = OUT / "B409_7_5_FINAL.json"

path.write_text(
    json.dumps(report, indent=2, ensure_ascii=False)
)

print("\n========== B409.7.5 FINAL ==========")
print("INDEPENDENT_PHYSICAL_CHECKS_PASS:", physical_pass)
print("ORIGINAL_SUCCESS_FLAG:", d.get("b611_guarded_lift_verified"))
print("ORIGINAL_PHASE:", d.get("b611_phase"))
print("SIMULATION_RERUN: NO")
print("ORIGINAL_REPORT_MODIFIED: NO")
print("ACTIVE_SCALE: 0.0")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("RESULT_JSON:", path)
