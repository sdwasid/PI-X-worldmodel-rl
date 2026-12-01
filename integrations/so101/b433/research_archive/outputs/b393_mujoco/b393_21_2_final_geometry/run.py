import os
import json
import runpy
import csv
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs/b393_mujoco")
OUT = ROOT / "b393_21_2_final_geometry"
OUT.mkdir(parents=True, exist_ok=True)

SOURCE = ROOT / "b393_18_dynamic_robustness/B/lift.py"

assert SOURCE.exists()

audit = json.loads(
    (
        ROOT /
        "b393_19_full_collision_audit/B393_19_RESULTS.json"
    ).read_text()
)

assert audit["samples"] == 1400

original_step = mujoco.mj_step
rows = []

def rotation_angle_deg(R):
    value = (np.trace(R) - 1.0) / 2.0
    value = np.clip(value, -1.0, 1.0)
    return float(np.rad2deg(np.arccos(value)))

def tracked_step(m, d, *args, **kwargs):
    result = original_step(m, d, *args, **kwargs)

    object_body = mujoco.mj_name2id(
        m,
        mujoco.mjtObj.mjOBJ_BODY,
        "b386_object"
    )

    gripper_body = mujoco.mj_name2id(
        m,
        mujoco.mjtObj.mjOBJ_BODY,
        "gripper"
    )

    object_geom = mujoco.mj_name2id(
        m,
        mujoco.mjtObj.mjOBJ_GEOM,
        "b386_object_geom"
    )

    table_geom = mujoco.mj_name2id(
        m,
        mujoco.mjtObj.mjOBJ_GEOM,
        "b386_table"
    )

    assert min(
        object_body,
        gripper_body,
        object_geom,
        table_geom
    ) >= 0

    object_pos = d.xpos[object_body].copy()
    gripper_pos = d.xpos[gripper_body].copy()

    object_R = d.xmat[object_body].reshape(3, 3).copy()
    gripper_R = d.xmat[gripper_body].reshape(3, 3).copy()

    geom_pos = d.geom_xpos[object_geom].copy()
    geom_R = d.geom_xmat[object_geom].reshape(3, 3).copy()

    half = m.geom_size[object_geom].copy()

    corners_local = np.array([
        [sx * half[0], sy * half[1], sz * half[2]]
        for sx in (-1, 1)
        for sy in (-1, 1)
        for sz in (-1, 1)
    ])

    corners_world = (
        geom_pos[None, :]
        + corners_local @ geom_R.T
    )

    min_object_z = float(
        np.min(corners_world[:, 2])
    )

    table_pos = d.geom_xpos[table_geom].copy()
    table_R = d.geom_xmat[table_geom].reshape(3, 3).copy()
    table_half = m.geom_size[table_geom].copy()

    table_corners = np.array([
        [sx * table_half[0],
         sy * table_half[1],
         sz * table_half[2]]
        for sx in (-1, 1)
        for sy in (-1, 1)
        for sz in (-1, 1)
    ])

    table_world = (
        table_pos[None, :]
        + table_corners @ table_R.T
    )

    table_top_z = float(
        np.max(table_world[:, 2])
    )

    clearance_mm = (
        min_object_z - table_top_z
    ) * 1000.0

    # Relative pose expressed in gripper coordinates.
    relative_pos = (
        gripper_R.T @ (object_pos - gripper_pos)
    )

    relative_R = gripper_R.T @ object_R

    fixed = 0
    moving = 0
    table = 0

    for c in d.contact[:d.ncon]:
        if c.dist > 0:
            continue

        a = int(c.geom1)
        b = int(c.geom2)

        if object_geom not in (a, b):
            continue

        other = b if a == object_geom else a

        if other == table_geom:
            table += 1
            continue

        other_name = mujoco.mj_id2name(
            m,
            mujoco.mjtObj.mjOBJ_GEOM,
            other
        ) or ""

        if other_name.startswith("fixed_jaw"):
            fixed += 1

        if other_name.startswith("moving_jaw"):
            moving += 1

    rows.append({
        "time_s": float(d.time),
        "clearance_mm": clearance_mm,
        "relative_pos": relative_pos.tolist(),
        "relative_R": relative_R.tolist(),
        "fixed_contacts": fixed,
        "moving_contacts": moving,
        "table_contacts": table,
    })

    return result

mujoco.mj_step = tracked_step

try:
    runpy.run_path(str(SOURCE))
finally:
    mujoco.mj_step = original_step

assert len(rows) == 1400, (
    f"EXPECTED_1400_STEPS_GOT_{len(rows)}"
)

# Last second of the 7-second experiment.
hold = [
    r for r in rows
    if r["time_s"] >= 6.0
]

assert len(hold) >= 190

reference_pos = np.asarray(
    hold[0]["relative_pos"]
)

reference_R = np.asarray(
    hold[0]["relative_R"]
)

for r in hold:
    current_pos = np.asarray(
        r["relative_pos"]
    )

    current_R = np.asarray(
        r["relative_R"]
    )

    r["relative_translation_drift_mm"] = float(
        np.linalg.norm(current_pos - reference_pos)
        * 1000.0
    )

    r["relative_rotation_drift_deg"] = (
        rotation_angle_deg(
            reference_R.T @ current_R
        )
    )

min_clearance = min(
    r["clearance_mm"]
    for r in hold
)

max_translation_drift = max(
    r["relative_translation_drift_mm"]
    for r in hold
)

max_rotation_drift = max(
    r["relative_rotation_drift_deg"]
    for r in hold
)

dual_ratio = sum(
    r["fixed_contacts"] > 0
    and r["moving_contacts"] > 0
    for r in hold
) / len(hold)

table_free_ratio = sum(
    r["table_contacts"] == 0
    for r in hold
) / len(hold)

collision_pass = (
    audit["non_object_contact_pair_count"] == 0
    and audit["target_contact_frames"] == 0
)

clearance_pass = min_clearance >= 5.0
translation_pass = max_translation_drift <= 1.0
rotation_pass = max_rotation_drift <= 2.0

dual_pass = dual_ratio >= 0.99
table_pass = table_free_ratio >= 0.99

final_screen_pass = all([
    collision_pass,
    clearance_pass,
    translation_pass,
    rotation_pass,
    dual_pass,
    table_pass,
])

report = {
    "stage": "B393.21.2",
    "best_case": "B",
    "samples": len(rows),
    "hold_samples": len(hold),
    "min_hold_clearance_mm": min_clearance,
    "max_relative_translation_drift_mm": max_translation_drift,
    "max_relative_rotation_drift_deg": max_rotation_drift,
    "hold_dual_ratio": dual_ratio,
    "hold_table_free_ratio": table_free_ratio,
    "collision_screen_pass": collision_pass,
    "clearance_pass": clearance_pass,
    "translation_pass": translation_pass,
    "rotation_pass": rotation_pass,
    "dual_contact_pass": dual_pass,
    "table_free_pass": table_pass,
    "final_screen_pass": final_screen_pass,
    "force_closure_verified": False,
    "complete_grasp_success_verified": False,
    "original_xml_modified": False,
    "active_scale": 0.0,
    "hardware_connected": False,
    "torque_enable": False,
}

result = OUT / "B393_21_2_RESULTS.json"
result.write_text(
    json.dumps(report, indent=2)
)

csv_path = OUT / "B393_21_2_HOLD.csv"

with csv_path.open("w", newline="") as f:
    writer = csv.writer(f)

    writer.writerow([
        "time_s",
        "clearance_mm",
        "relative_translation_drift_mm",
        "relative_rotation_drift_deg",
        "fixed_contacts",
        "moving_contacts",
        "table_contacts",
    ])

    for r in hold:
        writer.writerow([
            r["time_s"],
            r["clearance_mm"],
            r["relative_translation_drift_mm"],
            r["relative_rotation_drift_deg"],
            r["fixed_contacts"],
            r["moving_contacts"],
            r["table_contacts"],
        ])

print("\n" + "=" * 70)
print("B393.21.2 FINAL GEOMETRY AND SLIP ACCEPTANCE")
print("=" * 70)

print("SAMPLES:", len(rows))
print("HOLD_SAMPLES:", len(hold))

print("\n========== GEOMETRIC CLEARANCE ==========")
print("MIN_HOLD_CLEARANCE_MM:", round(min_clearance, 6))
print("CLEARANCE_PASS:", clearance_pass)

print("\n========== RELATIVE SLIP ==========")
print(
    "MAX_RELATIVE_TRANSLATION_DRIFT_MM:",
    round(max_translation_drift, 6)
)
print(
    "MAX_RELATIVE_ROTATION_DRIFT_DEG:",
    round(max_rotation_drift, 6)
)
print("TRANSLATION_PASS:", translation_pass)
print("ROTATION_PASS:", rotation_pass)

print("\n========== GRASP STABILITY ==========")
print("HOLD_DUAL_RATIO:", dual_ratio)
print("HOLD_TABLE_FREE_RATIO:", table_free_ratio)
print("DUAL_CONTACT_PASS:", dual_pass)
print("TABLE_FREE_PASS:", table_pass)

print("\n========== FINAL SUMMARY ==========")
print("COLLISION_SCREEN_PASS:", collision_pass)
print("FINAL_SCREEN_PASS:", final_screen_pass)
print("FORCE_CLOSURE_VERIFIED: False")
print("COMPLETE_GRASP_SUCCESS_VERIFIED: False")
print("ORIGINAL_XML_MODIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", result)
print("B393.21.2 COMPLETE")
