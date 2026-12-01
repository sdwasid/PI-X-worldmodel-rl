import os
import json
from pathlib import Path

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs/b386_mujoco/b386_9_84")
SRC = ROOT / "b386_72/b386_72_5_dynamic_replay.json"
OUT = ROOT / "b386_72/b386_72_7_2_pad_definition_audit.json"

r = json.loads(SRC.read_text())
records = r["records"]

assert len(records) == 359

PAIRS = {
    "TIP1": (
        "fixed_jaw_sph_tip1",
        "moving_jaw_sph_tip1"
    ),
    "TIP3": (
        "fixed_jaw_sph_tip3",
        "moving_jaw_sph_tip3"
    ),
}

JAW_BODIES = {
    "gripper",
    "moving_jaw_so101_v1"
}

SUPPORT_GEOMS = {
    "floor",
    "b386_table",
    "b386_visual_bin1_floor",
    "b386_visual_bin2_floor",
}

def intervals(indices):
    if not indices:
        return []

    result = []
    start = prev = indices[0]

    for x in indices[1:]:
        if x != prev + 1:
            result.append([start, prev])
            start = x
        prev = x

    result.append([start, prev])
    return result

results = {}

print("========== B386.72.7.2 ==========")

for label, (fixed_name, moving_name) in PAIRS.items():

    both = []
    fixed_frames = []
    moving_frames = []
    nonpad_frames = []
    obstacle_frames = []
    clean_grasp = []
    clean_lift = []

    for i, rec in enumerate(records):

        contacts = rec["contacts"]

        fixed = any(c["geom"] == fixed_name for c in contacts)
        moving = any(c["geom"] == moving_name for c in contacts)

        jaw_contacts = [
            c for c in contacts
            if c["body"] in JAW_BODIES
        ]

        nonpad = any(
            c["geom"] not in {fixed_name, moving_name}
            for c in jaw_contacts
        )

        obstacle = any(
            c["geom"] not in SUPPORT_GEOMS
            and c["body"] not in JAW_BODIES
            for c in contacts
        )

        if fixed:
            fixed_frames.append(i + 1)

        if moving:
            moving_frames.append(i + 1)

        if fixed and moving:
            both.append(i + 1)

            if nonpad:
                nonpad_frames.append(i + 1)

            if obstacle:
                obstacle_frames.append(i + 1)

            if not nonpad and not obstacle:
                clean_grasp.append(i + 1)

            if (
                not nonpad
                and not obstacle
                and not rec["support_contact"]
            ):
                clean_lift.append(i + 1)

    reported_fixed = [
        i + 1 for i, x in enumerate(records)
        if x["fixed_pad_contact"]
    ]

    reported_moving = [
        i + 1 for i, x in enumerate(records)
        if x["moving_pad_contact"]
    ]

    results[label] = {
        "fixed_frames": fixed_frames,
        "moving_frames": moving_frames,
        "both_frames": both,
        "nonpad_overlap_frames": nonpad_frames,
        "obstacle_overlap_frames": obstacle_frames,
        "clean_grasp_frames": clean_grasp,
        "clean_lift_frames": clean_lift,
        "reported_fixed_matches": fixed_frames == reported_fixed,
        "reported_moving_matches": moving_frames == reported_moving,
    }

    print(f"\n========== {label} ==========")
    print("FIXED:", len(fixed_frames))
    print("MOVING:", len(moving_frames))
    print("BOTH:", len(both))
    print("BOTH INTERVALS:", intervals(both))
    print("NONPAD OVERLAP:", len(nonpad_frames))
    print("OBSTACLE OVERLAP:", len(obstacle_frames))
    print("CLEAN GRASP:", len(clean_grasp))
    print("CLEAN LIFT:", len(clean_lift))
    print("REPORTED FIXED MATCH:",
          results[label]["reported_fixed_matches"])
    print("REPORTED MOVING MATCH:",
          results[label]["reported_moving_matches"])

report = {
    "stage": "B386.72.7.2",
    "frames": len(records),
    "results": results,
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
print("TIP1_TIP3_COMPARISON: COMPLETE")
print("XML_MODIFIED: NO")
print("MJ_STEP_EXECUTED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("PPO_TRAINING: NO")
print("ACTIVE_SCALE: 0.0")
print("REPORT:", OUT)
print("B386_72_7_2_COMPLETE")
