import os
import json
import runpy
import csv
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs/b393_mujoco")
OUT = ROOT / "b393_17_dynamic_collision_diagnosis"
OUT.mkdir(parents=True, exist_ok=True)

SOURCE = ROOT / "b393_16_dynamic_retest/lift.py"
CANDIDATE = ROOT / "b393_15_micro_clearance/B393_15_RESULTS.json"

assert SOURCE.exists()
assert CANDIDATE.exists()

candidate = json.loads(CANDIDATE.read_text())
q_ref = np.asarray(candidate["best"]["q_deg"], dtype=float)

original_step = mujoco.mj_step
rows = []

joint_names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

def monitored_step(m, d, *args, **kwargs):
    result = original_step(m, d, *args, **kwargs)

    bin_id = mujoco.mj_name2id(
        m,
        mujoco.mjtObj.mjOBJ_GEOM,
        "b386_visual_bin2_near"
    )

    assert bin_id >= 0

    jids = [
        mujoco.mj_name2id(
            m, mujoco.mjtObj.mjOBJ_JOINT, n
        )
        for n in joint_names
    ]

    assert all(j >= 0 for j in jids)

    qids = [int(m.jnt_qposadr[j]) for j in jids]

    actual = np.rad2deg(
        np.asarray(d.qpos[qids], dtype=float)
    )

    target = np.asarray(d.ctrl[:6], dtype=float)

    # Confirm actuator control convention before interpreting errors.
    actuator_joint_ids = [
        int(m.actuator_trnid[i, 0])
        for i in range(min(6, m.nu))
    ]

    actuator_mapping_valid = (
        m.nu >= 6
        and actuator_joint_ids == jids
    )

    # The existing B393.6/8 scripts use position targets
    # in radians for the six joint actuators.
    if actuator_mapping_valid:
        target_deg = np.rad2deg(target)
        errors = np.abs(actual - target_deg)
        max_error = float(np.max(errors[:5]))
    else:
        max_error = float("nan")

    contact_count = 0
    max_pen_mm = 0.0

    for c in d.contact[:d.ncon]:
        if {int(c.geom1), int(c.geom2)} != {bin_id, 42}:
            continue

        if c.dist <= 0:
            contact_count += 1
            max_pen_mm = max(
                max_pen_mm,
                -float(c.dist) * 1000
            )

    rows.append({
        "time_s": float(d.time),
        "contact_count": contact_count,
        "max_pen_mm": max_pen_mm,
        "max_joint_error_deg": max_error,
        "actuator_mapping_valid": actuator_mapping_valid,
        "actual_q_deg": actual.tolist(),
        "reference_delta_norm_deg": float(
            np.linalg.norm(actual[:5] - q_ref[:5])
        ),
    })

    return result

mujoco.mj_step = monitored_step

try:
    runpy.run_path(str(SOURCE))
finally:
    mujoco.mj_step = original_step

assert rows, "NO_DYNAMIC_SAMPLES"

contact_rows = [
    r for r in rows
    if r["contact_count"] > 0
]

free_rows = [
    r for r in rows
    if r["contact_count"] == 0
]

mapping_valid = all(
    r["actuator_mapping_valid"]
    for r in rows
)

def finite_max(values):
    values = [
        x for x in values
        if np.isfinite(x)
    ]
    return max(values) if values else None

max_error_contact = finite_max(
    r["max_joint_error_deg"]
    for r in contact_rows
)

max_error_free = finite_max(
    r["max_joint_error_deg"]
    for r in free_rows
)

max_ref_delta_contact = finite_max(
    r["reference_delta_norm_deg"]
    for r in contact_rows
)

max_ref_delta_free = finite_max(
    r["reference_delta_norm_deg"]
    for r in free_rows
)

report = {
    "stage": "B393.17",
    "samples": len(rows),
    "contact_frames": len(contact_rows),
    "free_frames": len(free_rows),
    "first_contact_s": (
        contact_rows[0]["time_s"]
        if contact_rows else None
    ),
    "last_contact_s": (
        contact_rows[-1]["time_s"]
        if contact_rows else None
    ),
    "max_penetration_mm": max(
        r["max_pen_mm"] for r in rows
    ),
    "actuator_mapping_valid": mapping_valid,
    "max_joint_error_contact_deg": max_error_contact,
    "max_joint_error_free_deg": max_error_free,
    "max_reference_delta_contact_deg": max_ref_delta_contact,
    "max_reference_delta_free_deg": max_ref_delta_free,
    "controller_tracking_root_cause_verified": False,
    "full_collision_path_verified": False,
    "original_xml_modified": False,
    "active_scale": 0.0,
    "hardware_connected": False,
    "torque_enable": False,
}

result = OUT / "B393_17_RESULTS.json"
result.write_text(json.dumps(report, indent=2))

csv_path = OUT / "B393_17_TIMESERIES.csv"

with csv_path.open("w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "time_s",
            "contact_count",
            "max_pen_mm",
            "max_joint_error_deg",
            "actuator_mapping_valid",
            "reference_delta_norm_deg",
            "actual_q_deg",
        ]
    )
    writer.writeheader()
    writer.writerows(rows)

print("\n" + "=" * 70)
print("B393.17 DYNAMIC COLLISION DIAGNOSIS")
print("=" * 70)

print("SAMPLES:", len(rows))
print("CONTACT_FRAMES:", len(contact_rows))
print("FREE_FRAMES:", len(free_rows))
print("FIRST_CONTACT_S:", report["first_contact_s"])
print("LAST_CONTACT_S:", report["last_contact_s"])
print("MAX_PENETRATION_MM:", report["max_penetration_mm"])

print("\n========== CONTROLLER TRACKING ==========")
print("ACTUATOR_MAPPING_VALID:", mapping_valid)
print("MAX_JOINT_ERROR_CONTACT_DEG:", max_error_contact)
print("MAX_JOINT_ERROR_FREE_DEG:", max_error_free)
print("MAX_REFERENCE_DELTA_CONTACT_DEG:", max_ref_delta_contact)
print("MAX_REFERENCE_DELTA_FREE_DEG:", max_ref_delta_free)

print("\n========== SUMMARY ==========")
print("CONTROLLER_TRACKING_ROOT_CAUSE_VERIFIED: False")
print("FULL_COLLISION_PATH_VERIFIED: False")
print("ORIGINAL_XML_MODIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", result)
print("TIMESERIES_FILE:", csv_path)
print("B393.17 COMPLETE")
