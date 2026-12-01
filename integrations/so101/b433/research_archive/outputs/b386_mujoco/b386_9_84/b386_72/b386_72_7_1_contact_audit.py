import os
import json
import hashlib
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs/b386_mujoco/b386_9_84")

SCENE = ROOT / "scene_v15_shifted_wall" / (
    "scene_b386_act70_visual_v15_shifted_wall_b386_70.xml"
)

REPORT = ROOT / "b386_72/b386_72_5_dynamic_replay.json"

OUT = ROOT / "b386_72/b386_72_7_1_contact_audit.json"

r = json.loads(REPORT.read_text())
records = r["records"]

assert len(records) == 359

EXPECTED_KEYS = {
    "step", "object_xyz", "jaw_gap_mm",
    "fixed_pad_contact", "moving_pad_contact",
    "nonpad_jaw_contact", "support_contact",
    "other_contact", "contacts",
    "actual_deg", "target_deg",
    "tracking_error_deg"
}

assert EXPECTED_KEYS.issubset(records[0].keys())

for c in records[0]["contacts"]:
    assert {
        "geom", "body", "distance_mm", "normal_force_N"
    }.issubset(c.keys())

def intervals(indices):
    if not indices:
        return []

    result = []
    start = previous = indices[0]

    for x in indices[1:]:
        if x != previous + 1:
            result.append([start, previous])
            start = x
        previous = x

    result.append([start, previous])
    return result

def frames(mask):
    return [i + 1 for i, value in enumerate(mask) if value]

print("========== B386.72.7.1 ==========")

print("SCENE_HASH:",
      hashlib.sha256(SCENE.read_bytes()).hexdigest())

print("FRAMES:", len(records))
print("FIELDS:", list(records[0].keys()))

# 1. Summary consistency

print("\n========== 1. OBJECT TRAJECTORY ==========")

xyz = np.asarray([x["object_xyz"] for x in records])

print("REPORT START:", r["object_start"])
print("RECORD START:", xyz[0].tolist())

print("REPORT END:", r["object_end"])
print("RECORD END:", xyz[-1].tolist())

print("END MATCH:",
      bool(np.allclose(xyz[-1], r["object_end"], atol=1e-7)))

print("REPORT MAX Z:", r["object_max_z"])
print("RECORD MAX Z:", float(xyz[:, 2].max()))

print("REPORT LIFT MM:", r["object_lift_mm"])
print("RECALCULATED LIFT MM:",
      float((xyz[:, 2].max() - xyz[0, 2]) * 1000))

# 2. Contact frame statistics

fixed = [x["fixed_pad_contact"] for x in records]
moving = [x["moving_pad_contact"] for x in records]
nonpad = [x["nonpad_jaw_contact"] for x in records]
support = [x["support_contact"] for x in records]
other = [x["other_contact"] for x in records]

both = [
    fixed[i] and moving[i]
    for i in range(len(records))
]

both_no_nonpad = [
    both[i] and not nonpad[i]
    for i in range(len(records))
]

both_no_obstacle = [
    both[i] and not nonpad[i] and not other[i]
    for i in range(len(records))
]

lifted_clean = [
    both[i] and not nonpad[i]
    and not other[i] and not support[i]
    for i in range(len(records))
]

print("\n========== 2. CONTACT STATISTICS ==========")

for name, mask in [
    ("FIXED_PAD", fixed),
    ("MOVING_PAD", moving),
    ("BOTH_PADS", both),
    ("NONPAD_JAW", nonpad),
    ("SUPPORT", support),
    ("OTHER", other),
    ("BOTH_NO_NONPAD", both_no_nonpad),
    ("BOTH_NO_OBSTACLE", both_no_obstacle),
    ("LIFTED_CLEAN", lifted_clean),
]:
    f = frames(mask)
    print(name, "FRAMES:", len(f))
    print(name, "INTERVALS:", intervals(f))

# 3. Geometry contact statistics

print("\n========== 3. GEOMETRY STATISTICS ==========")

geom_frames = defaultdict(set)
geom_force = defaultdict(float)
geom_distance = defaultdict(float)
geom_points = Counter()

for i, record in enumerate(records):

    for c in record["contacts"]:

        name = c["geom"]

        geom_frames[name].add(i + 1)
        geom_points[name] += 1

        geom_force[name] = max(
            geom_force[name],
            float(c["normal_force_N"])
        )

        geom_distance[name] = min(
            geom_distance[name],
            float(c["distance_mm"])
        )

for name in sorted(
    geom_frames,
    key=lambda x: len(geom_frames[x]),
    reverse=True
):
    print({
        "geom": name,
        "contact_frames": len(geom_frames[name]),
        "contact_points": geom_points[name],
        "max_force_N": geom_force[name],
        "min_distance_mm": geom_distance[name],
    })

# 4. Critical frames

print("\n========== 4. CRITICAL FRAME DETAILS ==========")

for frame in [
    1, 120, 145, 151, 181, 187,
    211, 240, 244, 246, 247,
    248, 249, 259, 271, 359
]:

    x = records[frame - 1]

    print("\nFRAME:", frame)

    print({
        "object_xyz": x["object_xyz"],
        "jaw_gap_mm": x["jaw_gap_mm"],
        "fixed_pad": x["fixed_pad_contact"],
        "moving_pad": x["moving_pad_contact"],
        "nonpad": x["nonpad_jaw_contact"],
        "support": x["support_contact"],
        "other": x["other_contact"],
    })

    for c in x["contacts"]:
        print({
            "geom": c["geom"],
            "body": c["body"],
            "distance_mm": c["distance_mm"],
            "force_N": c["normal_force_N"],
        })

# 5. Final checks

result = {
    "stage": "B386.72.7.1",
    "frames": len(records),
    "object_end_report": r["object_end"],
    "object_end_record": xyz[-1].tolist(),
    "object_end_match": bool(
        np.allclose(xyz[-1], r["object_end"], atol=1e-7)
    ),
    "both_pad_frames": frames(both),
    "both_no_nonpad_frames": frames(both_no_nonpad),
    "both_no_obstacle_frames": frames(both_no_obstacle),
    "lifted_clean_frames": frames(lifted_clean),
    "geometry_contact_frames": {
        k: len(v) for k, v in geom_frames.items()
    },
    "xml_modified": False,
    "mj_step_executed": False,
    "real_robot_connection": False,
    "torque_enable": False,
    "ppo_training": False,
    "active_scale": 0.0,
}

OUT.write_text(
    json.dumps(result, indent=2),
    encoding="utf-8"
)

print("\n========== FINAL VERDICT ==========")
print("SCHEMA: PASS")
print("OBJECT_END_MATCH:", result["object_end_match"])
print("BOTH_PAD_FRAMES:", len(result["both_pad_frames"]))
print("CLEAN_LIFT_FRAMES:", len(result["lifted_clean_frames"]))
print("XML_MODIFIED: NO")
print("MJ_STEP_EXECUTED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("PPO_TRAINING: NO")
print("ACTIVE_SCALE: 0.0")
print("REPORT:", OUT)
print("B386_72_7_1_COMPLETE")
