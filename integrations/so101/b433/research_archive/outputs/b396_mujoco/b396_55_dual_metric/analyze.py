import os
import json
from pathlib import Path

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path.cwd()

SRC54 = ROOT / (
    "outputs/b396_mujoco/b396_54_rotation_counterfactual/"
    "B396_54_RESULTS.json"
)

SRC51 = ROOT / (
    "outputs/b396_mujoco/b396_51_rigid_motion/"
    "B396_51_RESULTS.json"
)

OUT = ROOT / (
    "outputs/b396_mujoco/b396_55_dual_metric/"
    "B396_55_RESULTS.json"
)

d54 = json.loads(SRC54.read_text())
d51 = json.loads(SRC51.read_text())

assert len(d54["results"]) == 2
assert len(d51["results"]) == 2

results = []

print("========== B396.55 DUAL METRIC ==========")

for a, b in zip(d54["results"], d51["results"]):

    x = float(a["x_mm"])
    s = b["summary"]

    assert abs(x - float(s["x_mm"])) < 1e-8

    center = float(a["center_displacement_mm"])
    reference = float(
        a["actual_reference_displacement_mm"]
    )

    rotation = float(s["max_rotation_deg"])
    hold_ratio = float(s["hold_ratio"])

    original_pass = bool(s["success"])

    # 新指标仅用于诊断，不替代原始任务成功标准。
    contact_reference_pass = reference <= 1.0

    diagnostic_pass = (
        contact_reference_pass
        and rotation <= 2.0
        and hold_ratio >= 0.99
    )

    result = {
        "x_mm": x,
        "center_displacement_mm": center,
        "contact_reference_displacement_mm": reference,
        "max_rotation_deg": rotation,
        "hold_ratio": hold_ratio,
        "original_success": original_pass,
        "contact_reference_pass": contact_reference_pass,
        "diagnostic_pass": diagnostic_pass,
    }

    results.append(result)

    print()
    print(f"X={x:+.2f}mm")
    print("CENTER_MM:", round(center, 6))
    print("CONTACT_REFERENCE_MM:", round(reference, 6))
    print("ROTATION_DEG:", round(rotation, 6))
    print("HOLD_RATIO:", round(hold_ratio, 6))
    print("ORIGINAL_SUCCESS:", original_pass)
    print("CONTACT_REFERENCE_PASS:", contact_reference_pass)
    print("DIAGNOSTIC_PASS:", diagnostic_pass)

OUT.parent.mkdir(parents=True, exist_ok=True)

OUT.write_text(
    json.dumps(
        {
            "experiment": "B396.55",
            "results": results,
            "original_acceptance_unchanged": True,
            "diagnostic_only": True,
            "active_scale": 0.0,
            "simulation_started": False,
            "training_started": False,
            "hardware_deployment_allowed": False,
        },
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)

print()
print("========== B396.55 SUMMARY ==========")
print(
    "ORIGINAL_SUCCESS:",
    sum(r["original_success"] for r in results),
    "/",
    len(results),
)
print(
    "CONTACT_REFERENCE_PASS:",
    sum(r["contact_reference_pass"] for r in results),
    "/",
    len(results),
)
print(
    "DIAGNOSTIC_PASS:",
    sum(r["diagnostic_pass"] for r in results),
    "/",
    len(results),
)
print("ACTIVE_SCALE: 0.0")
print("TRAINING_STARTED: False")
print("HARDWARE_DEPLOYMENT_ALLOWED: False")
print("B396.55 DUAL METRIC COMPLETE")
