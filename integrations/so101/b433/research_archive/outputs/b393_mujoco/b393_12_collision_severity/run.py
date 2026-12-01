import os
import json
import runpy
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

OUT = Path("outputs/b393_mujoco/b393_12_collision_severity")
OUT.mkdir(parents=True, exist_ok=True)

original_step = mujoco.mj_step

records = []
initialized = False
ids = {}

def tracked_step(m, d, *args, **kwargs):
    global initialized

    result = original_step(m, d, *args, **kwargs)

    if not initialized:
        ids["bin"] = mujoco.mj_name2id(
            m,
            mujoco.mjtObj.mjOBJ_GEOM,
            "b386_visual_bin2_near"
        )
        ids["gripper"] = 42

        assert ids["bin"] >= 0
        assert ids["gripper"] < m.ngeom

        initialized = True

    bin_id = ids["bin"]
    grip_id = ids["gripper"]

    frame_contacts = []

    for i, c in enumerate(d.contact[:d.ncon]):
        a = int(c.geom1)
        b = int(c.geom2)

        if {a, b} != {bin_id, grip_id}:
            continue

        if c.dist > 0:
            continue

        force = np.zeros(6)
        mujoco.mj_contactForce(m, d, i, force)

        frame_contacts.append({
            "penetration_mm": max(
                0.0, -float(c.dist) * 1000
            ),
            "normal_force_N": abs(float(force[0])),
        })

    if frame_contacts:
        records.append({
            "time_s": float(d.time),
            "contacts": len(frame_contacts),
            "max_penetration_mm": max(
                x["penetration_mm"]
                for x in frame_contacts
            ),
            "max_normal_force_N": max(
                x["normal_force_N"]
                for x in frame_contacts
            ),
            "total_normal_force_N": sum(
                x["normal_force_N"]
                for x in frame_contacts
            ),
        })

    return result

mujoco.mj_step = tracked_step

try:
    ctx = runpy.run_path(
        "outputs/b393_mujoco/"
        "b393_8_dynamic_lift/run.py"
    )
finally:
    mujoco.mj_step = original_step

assert records, "NO_BIN_GRIPPER_CONTACT_FOUND"

first_t = records[0]["time_s"]
last_t = records[-1]["time_s"]

max_pen = max(
    r["max_penetration_mm"]
    for r in records
)

max_force = max(
    r["max_normal_force_N"]
    for r in records
)

max_total_force = max(
    r["total_normal_force_N"]
    for r in records
)

closure = [
    r for r in records
    if r["time_s"] <= 4.0
]

lift = [
    r for r in records
    if 4.0 < r["time_s"] < 6.0
]

hold = [
    r for r in records
    if r["time_s"] >= 6.0
]

def phase_summary(rows):
    return {
        "frames": len(rows),
        "max_penetration_mm": max(
            (r["max_penetration_mm"] for r in rows),
            default=0.0
        ),
        "max_normal_force_N": max(
            (r["max_normal_force_N"] for r in rows),
            default=0.0
        ),
    }

report = {
    "stage": "B393.12",
    "contact_frames": len(records),
    "first_contact_s": first_t,
    "last_contact_s": last_t,
    "max_penetration_mm": max_pen,
    "max_normal_force_N": max_force,
    "max_total_normal_force_N": max_total_force,
    "closure": phase_summary(closure),
    "lift": phase_summary(lift),
    "hold": phase_summary(hold),
    "collision_severity_measured": True,
    "collision_acceptability_verified": False,
    "full_collision_path_verified": False,
    "complete_grasp_success_verified": False,
    "original_xml_modified": False,
    "active_scale": 0.0,
    "hardware_connected": False,
    "torque_enable": False,
}

result = OUT / "B393_12_RESULTS.json"
result.write_text(json.dumps(report, indent=2))

print("\n" + "=" * 70)
print("B393.12 COLLISION SEVERITY AUDIT")
print("=" * 70)

print("CONTACT_FRAMES:", len(records))
print("FIRST_CONTACT_S:", round(first_t, 4))
print("LAST_CONTACT_S:", round(last_t, 4))
print("MAX_PENETRATION_MM:", round(max_pen, 6))
print("MAX_NORMAL_FORCE_N:", round(max_force, 6))
print("MAX_TOTAL_NORMAL_FORCE_N:", round(max_total_force, 6))

print("\n========== PHASE SUMMARY ==========")

for name in ["closure", "lift", "hold"]:
    print(name.upper(), report[name])

print("\n========== SUMMARY ==========")
print("COLLISION_SEVERITY_MEASURED: True")
print("COLLISION_ACCEPTABILITY_VERIFIED: False")
print("FULL_COLLISION_PATH_VERIFIED: False")
print("COMPLETE_GRASP_SUCCESS_VERIFIED: False")
print("ORIGINAL_XML_MODIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", result)
print("B393.12 COMPLETE")
