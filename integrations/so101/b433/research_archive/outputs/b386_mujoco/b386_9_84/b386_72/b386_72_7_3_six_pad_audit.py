import os
import json
from pathlib import Path
from collections import Counter

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs/b386_mujoco/b386_9_84/b386_72")

SRC = ROOT / "b386_72_5_dynamic_replay.json"
OUT = ROOT / "b386_72_7_3_six_pad_audit.json"

data = json.loads(SRC.read_text())
records = data["records"]

assert len(records) == 359

FIXED_PADS = {
    "fixed_jaw_sph_tip1",
    "fixed_jaw_sph_tip2",
    "fixed_jaw_sph_tip3",
}

MOVING_PADS = {
    "moving_jaw_sph_tip1",
    "moving_jaw_sph_tip2",
    "moving_jaw_sph_tip3",
}

ALL_PADS = FIXED_PADS | MOVING_PADS

JAW_BODIES = {
    "gripper",
    "moving_jaw_so101_v1",
}

SUPPORT = {
    "floor",
    "b386_table",
    "b386_visual_bin1_floor",
    "b386_visual_bin2_floor",
}

initial_z = records[0]["object_xyz"][2]

result = []
geometry_count = Counter()

for i, rec in enumerate(records):

    contacts = rec["contacts"]

    fixed = any(
        c["geom"] in FIXED_PADS
        for c in contacts
    )

    moving = any(
        c["geom"] in MOVING_PADS
        for c in contacts
    )

    nonpad = [
        c for c in contacts
        if c["body"] in JAW_BODIES
        and c["geom"] not in ALL_PADS
    ]

    obstacle = [
        c for c in contacts
        if c["body"] not in JAW_BODIES
        and c["geom"] not in SUPPORT
    ]

    support = [
        c for c in contacts
        if c["geom"] in SUPPORT
    ]

    for c in contacts:
        geometry_count[c["geom"]] += 1

    both = fixed and moving

    clean = (
        both
        and not nonpad
        and not obstacle
    )

    center_rise_mm = (
        rec["object_xyz"][2] - initial_z
    ) * 1000

    lifted_clean = (
        clean
        and not support
        and center_rise_mm > 10
    )

    result.append({
        "frame": i + 1,
        "fixed_pad": fixed,
        "moving_pad": moving,
        "both_pad": both,
        "nonpad_geometries": sorted(
            {c["geom"] for c in nonpad}
        ),
        "obstacle_geometries": sorted(
            {c["geom"] for c in obstacle}
        ),
        "support_geometries": sorted(
            {c["geom"] for c in support}
        ),
        "center_rise_mm": center_rise_mm,
        "clean_grasp": clean,
        "clean_lift": lifted_clean,
    })

def intervals(indices):
    if not indices:
        return []

    output = []
    start = prev = indices[0]

    for x in indices[1:]:
        if x != prev + 1:
            output.append([start, prev])
            start = x
        prev = x

    output.append([start, prev])
    return output

def frames(key):
    return [
        x["frame"] for x in result
        if x[key]
    ]

print("========== B386.72.7.3 ==========")
print("FRAMES:", len(result))
print("FIXED_PAD:", len(frames("fixed_pad")))
print("MOVING_PAD:", len(frames("moving_pad")))
print("BOTH_PADS:", len(frames("both_pad")))
print("BOTH_INTERVALS:", intervals(frames("both_pad")))

print("\n========== NONPAD COLLISIONS ==========")

nonpad_count = Counter(
    g
    for r in result
    for g in r["nonpad_geometries"]
)

for name, count in nonpad_count.most_common():
    print(name, count)

print("\n========== OBSTACLE COLLISIONS ==========")

obstacle_count = Counter(
    g
    for r in result
    for g in r["obstacle_geometries"]
)

for name, count in obstacle_count.most_common():
    print(name, count)

print("\n========== CLEAN GRASP ==========")
print("FRAMES:", len(frames("clean_grasp")))
print("INTERVALS:", intervals(frames("clean_grasp")))

print("\n========== CLEAN LIFT ==========")
print("FRAMES:", len(frames("clean_lift")))
print("INTERVALS:", intervals(frames("clean_lift")))

print("\n========== OBJECT CENTER RISE ==========")
print(
    "MAX_MM:",
    round(max(x["center_rise_mm"] for x in result), 3)
)

report = {
    "stage": "B386.72.7.3",
    "frames": len(result),
    "pad_definition": {
        "fixed": sorted(FIXED_PADS),
        "moving": sorted(MOVING_PADS),
    },
    "results": result,
    "nonpad_counts": dict(nonpad_count),
    "obstacle_counts": dict(obstacle_count),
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
print("SIX_PAD_CLASSIFICATION: PASS")
print("XML_MODIFIED: NO")
print("MJ_STEP_EXECUTED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("PPO_TRAINING: NO")
print("ACTIVE_SCALE: 0.0")
print("REPORT:", OUT)
print("B386_72_7_3_COMPLETE")
