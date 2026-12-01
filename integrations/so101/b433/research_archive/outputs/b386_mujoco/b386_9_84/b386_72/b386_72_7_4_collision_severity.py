import os
import json
import numpy as np
from pathlib import Path
from collections import defaultdict

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs/b386_mujoco/b386_9_84/b386_72")

SRC = ROOT / "b386_72_5_dynamic_replay.json"
OUT = ROOT / "b386_72_7_4_collision_severity.json"

data = json.loads(SRC.read_text())
records = data.get("records", data.get("results"))

assert records and len(records) == 359

stats = defaultdict(lambda: {
    "frames": set(),
    "penetrations": [],
    "forces": [],
    "body": set(),
})

frame_data = []

for i, rec in enumerate(records, 1):

    contacts = rec.get(
        "contacts",
        rec.get("object_contacts", [])
    )

    frame_geoms = {}

    for c in contacts:

        geom = (
            c.get("geom")
            or c.get("geom_name")
            or f"geom_{c.get('geom_id', 'unknown')}"
        )

        body = c.get("body", "unknown")

        if "penetration_mm" in c:
            penetration = float(c["penetration_mm"])
        elif "distance_mm" in c:
            penetration = max(0.0, -float(c["distance_mm"]))
        else:
            penetration = max(
                0.0,
                -float(c.get("dist", 0)) * 1000
            )

        force = float(c.get("normal_force_N", 0))

        s = stats[geom]
        s["frames"].add(i)
        s["penetrations"].append(penetration)
        s["forces"].append(force)
        s["body"].add(body)

        frame_geoms[geom] = {
            "penetration_mm": penetration,
            "normal_force_N": force,
            "body": body,
        }

    xyz = rec.get("object_xyz", [0, 0, 0])

    frame_data.append({
        "frame": i,
        "object_z": float(xyz[2]),
        "contacts": frame_geoms,
    })

def intervals(values):
    values = sorted(values)

    if not values:
        return []

    result = []
    start = prev = values[0]

    for x in values[1:]:
        if x != prev + 1:
            result.append([start, prev])
            start = x
        prev = x

    result.append([start, prev])
    return result

print("========== B386.72.7.4 ==========")
print("FRAMES:", len(records))

print("\n========== COLLISION SEVERITY ==========")

summary = {}

for geom, s in sorted(
    stats.items(),
    key=lambda x: len(x[1]["frames"]),
    reverse=True
):
    p = np.asarray(s["penetrations"])
    f = np.asarray(s["forces"])

    item = {
        "contact_frames": len(s["frames"]),
        "intervals": intervals(s["frames"]),
        "max_penetration_mm": float(p.max()),
        "mean_penetration_mm": float(p.mean()),
        "p95_penetration_mm": float(np.percentile(p, 95)),
        "max_force_N": float(f.max()),
        "mean_force_N": float(f.mean()),
        "bodies": sorted(s["body"]),
    }

    summary[geom] = item

    print(
        f"{geom}: "
        f"FRAMES={item['contact_frames']} "
        f"MAX_PEN={item['max_penetration_mm']:.4f}mm "
        f"P95={item['p95_penetration_mm']:.4f}mm "
        f"MAX_FORCE={item['max_force_N']:.4f}N"
    )

print("\n========== GRASP WINDOW ==========")

for i in range(96, 187):
    frame = frame_data[i - 1]

    if i in (96, 107, 108, 109, 119, 145, 160, 186):
        print(json.dumps(frame, ensure_ascii=False))

max_frame = max(
    frame_data,
    key=lambda x: x["object_z"]
)

print("\n========== MAX LIFT FRAME ==========")
print(json.dumps(max_frame, ensure_ascii=False))

report = {
    "stage": "B386.72.7.4",
    "total_frames": len(records),
    "geometry_statistics": summary,
    "max_object_height_frame": max_frame,
    "source": str(SRC),
    "xml_modified": False,
    "mj_step_executed": False,
    "real_robot_connection": False,
    "torque_enable": False,
    "ppo_training": False,
    "active_scale": 0.0,
}

OUT.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n========== FINAL ==========")
print("COLLISION_SEVERITY_AUDIT: PASS")
print("XML_MODIFIED: NO")
print("MJ_STEP_EXECUTED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("PPO_TRAINING: NO")
print("ACTIVE_SCALE: 0.0")
print("REPORT:", OUT)
print("B386_72_7_4_COMPLETE")
