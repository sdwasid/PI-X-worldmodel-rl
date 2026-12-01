import json
from pathlib import Path
import numpy as np

ROOT = Path("outputs/b386_mujoco/b386_9_84/b386_72")

FILES = [
    ROOT / "b386_72_5_dynamic_replay.json",
    ROOT / "b386_72_5_diagnostic_replay.json",
    ROOT / "b386_72_7_7_matched_timing.json",
    ROOT / "b386_72_7_7_offset_dynamic.json",
]

VEL_KEYS = {
    "qvel", "joint_velocity", "joint_velocities",
    "actual_velocity", "velocity", "qvel_rad_s"
}

for path in FILES:
    print("\n" + "=" * 70)
    print("FILE:", path)

    if not path.exists():
        print("MISSING")
        continue

    data = json.loads(path.read_text())
    records = data.get("records", [])

    print("ROOT KEYS:", list(data.keys()))
    print("FRAMES:", len(records))
    print("SCENE:", data.get("scene"))
    print("EPISODE:", data.get("episode"))
    print("FRAMES EXECUTED:", data.get("frames_executed"))
    print("ACTIVE SCALE:", data.get("active_scale"))

    if not records:
        continue

    print("\nRECORD KEYS:")
    print(sorted(records[0].keys()))

    print("\nVELOCITY FIELDS:")
    print(sorted(set.intersection(
        *(set(r.keys()) for r in records)
    ) & VEL_KEYS) if records else [])

    print("\nFRAME 105-130:")
    for r in records:
        step = r.get("step", -1)

        if 105 <= step <= 130:
            q = r.get("object_quaternion")
            xyz = r.get("object_xyz")
            actual = r.get("actual_deg")

            print(
                "STEP", step,
                "XYZ", xyz,
                "QUAT", q,
                "ACTUAL_DEG", actual
            )

    print("\nTIME METADATA:")
    for k, v in data.items():
        if any(x in k.lower() for x in
               ["time", "dt", "frequency", "fps", "timestep"]):
            print(k, "=", v)

print("\n========== SCHEMA CHECK COMPLETE ==========")
print("SOURCE_FILES_MODIFIED=FALSE")
print("PHYSICS_STEP=FALSE")
print("HARDWARE_CONNECTED=FALSE")
print("TORQUE_ENABLE=FALSE")
print("ACTIVE_SCALE=0.0")
