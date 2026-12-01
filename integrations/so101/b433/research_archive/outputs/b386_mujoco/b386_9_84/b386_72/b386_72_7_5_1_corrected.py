import os
import json
import numpy as np
from pathlib import Path
from collections import defaultdict

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs/b386_mujoco/b386_9_84/b386_72")

SRC = ROOT / "b386_72_5_dynamic_replay.json"
OUT = ROOT / "b386_72_7_5_1_corrected.json"

data = json.loads(SRC.read_text())
records = data.get("records", data.get("results"))

assert len(records) == 359

print("========== B386.72.7.5.1 ==========")
print("FRAMES:", len(records))

print("\n========== SOURCE SCHEMA ==========")
print("RECORD KEYS:", list(records[0].keys()))

contacts0 = records[0].get(
    "contacts",
    records[0].get("object_contacts", [])
)

print("CONTACT FIELD:", "contacts" if "contacts" in records[0] else "object_contacts")
print("CONTACT SAMPLE:", contacts0[:2])

stats = defaultdict(lambda: {
    "frames": set(),
    "penetrations": [],
    "forces": [],
    "bodies": set()
})

frame_results = []

for i, rec in enumerate(records, 1):

    contacts = rec.get(
        "contacts",
        rec.get("object_contacts", [])
    )

    assert isinstance(contacts, list)

    frame_names = set()

    for c in contacts:

        name = c.get("geom", c.get("geom_name", "UNKNOWN"))

        s = stats[name]

        s["frames"].add(i)
        s["penetrations"].append(
            float(c.get("penetration_mm", 0))
        )
        s["forces"].append(
            float(c.get("normal_force_N", 0))
        )
        s["bodies"].add(c.get("body", "unknown"))

        frame_names.add(name)

    xyz = rec.get("object_xyz", [0, 0, 0])

    frame_results.append({
        "frame": i,
        "z_mm": float(xyz[2]) * 1000,
        "contacts": sorted(frame_names)
    })

def intervals(values):

    values = sorted(values)

    if not values:
        return []

    result = []
    start = previous = values[0]

    for x in values[1:]:

        if x > previous + 1:
            result.append([start, previous])
            start = x

        previous = x

    result.append([start, previous])

    return result

print("\n========== COLLISION CHRONOLOGY ==========")

summary = {}

for name, s in sorted(
    stats.items(),
    key=lambda x: len(x[1]["frames"]),
    reverse=True
):

    p = np.asarray(s["penetrations"])
    f = np.asarray(s["forces"])

    item = {
        "frames": len(s["frames"]),
        "intervals": intervals(s["frames"]),
        "max_penetration_mm": float(p.max()),
        "max_force_N": float(f.max()),
        "bodies": sorted(s["bodies"])
    }

    summary[name] = item

    print(
        f"{name}: "
        f"FRAMES={item['frames']} "
        f"MAX_PEN={item['max_penetration_mm']:.4f}mm "
        f"MAX_FORCE={item['max_force_N']:.4f}N "
        f"INTERVALS={item['intervals']}"
    )

print("\n========== GRASP AND LIFT ==========")

for i in [96, 107, 119, 145, 160, 186,
          187, 200, 220, 248, 260, 300, 359]:

    print(json.dumps(
        frame_results[i - 1],
        ensure_ascii=False
    ))

gripper_bodies = {
    "gripper",
    "moving_jaw_so101_v1"
}

last_gripper = 0

for name, s in stats.items():

    if s["bodies"] & gripper_bodies:
        if s["frames"]:
            last_gripper = max(
                last_gripper,
                max(s["frames"])
            )

max_frame = max(
    frame_results,
    key=lambda x: x["z_mm"]
)

print("\nLAST_GRIPPER_CONTACT:", last_gripper)
print("MAX_HEIGHT_FRAME:", json.dumps(max_frame))

report = {
    "stage": "B386.72.7.5.1",
    "total_frames": len(records),
    "geometry_statistics": summary,
    "last_gripper_contact_frame": last_gripper,
    "max_height_frame": max_frame,
    "xml_modified": False,
    "mj_step_executed": False,
    "real_robot_connection": False,
    "torque_enable": False,
    "ppo_training": False,
    "active_scale": 0.0
}

OUT.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

assert len(summary) > 0

print("\n========== FINAL ==========")
print("CONTACT_FIELD_CORRECTED: PASS")
print("CONTACT_GEOMETRIES:", len(summary))
print("XML_MODIFIED: NO")
print("MJ_STEP_EXECUTED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("PPO_TRAINING: NO")
print("ACTIVE_SCALE: 0.0")
print("REPORT:", OUT)
print("B386_72_7_5_1_COMPLETE")
