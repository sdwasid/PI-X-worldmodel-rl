import os
import json
import runpy
from collections import defaultdict
from pathlib import Path

import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs/b393_mujoco")
OUT = ROOT / "b393_19_full_collision_audit"
OUT.mkdir(parents=True, exist_ok=True)

SOURCE = ROOT / "b393_18_dynamic_robustness/B/lift.py"

assert SOURCE.exists(), "B39318_B_LIFT_NOT_FOUND"

original_step = mujoco.mj_step

pairs = defaultdict(lambda: {
    "frames": 0,
    "max_pen_mm": 0.0,
    "first_time_s": None,
    "last_time_s": None,
})

samples = 0

def geom_name(m, gid):
    name = mujoco.mj_id2name(
        m, mujoco.mjtObj.mjOBJ_GEOM, gid
    )
    return name if name else f"ID_{gid}"

def body_name(m, bid):
    name = mujoco.mj_id2name(
        m, mujoco.mjtObj.mjOBJ_BODY, bid
    )
    return name if name else f"BODY_{bid}"

def tracked_step(m, d, *args, **kwargs):
    global samples

    result = original_step(m, d, *args, **kwargs)
    samples += 1

    # Count each pair at most once per simulation frame.
    frame_pairs = {}

    for c in d.contact[:d.ncon]:
        if c.dist > 0:
            continue

        a = int(c.geom1)
        b = int(c.geom2)

        key = tuple(sorted((a, b)))

        pen = max(0.0, -float(c.dist) * 1000)

        frame_pairs[key] = max(
            frame_pairs.get(key, 0.0),
            pen
        )

    for key, pen in frame_pairs.items():
        info = pairs[key]

        info["frames"] += 1
        info["max_pen_mm"] = max(
            info["max_pen_mm"], pen
        )

        if info["first_time_s"] is None:
            info["first_time_s"] = float(d.time)

        info["last_time_s"] = float(d.time)

    return result

mujoco.mj_step = tracked_step

try:
    runpy.run_path(str(SOURCE))
finally:
    mujoco.mj_step = original_step

# Reload the same scene for geometry identity lookup.
SCENE = (
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/"
    "scene_b388_1_gap50.xml"
)

m = mujoco.MjModel.from_xml_path(SCENE)

object_body = mujoco.mj_name2id(
    m, mujoco.mjtObj.mjOBJ_BODY,
    "b386_object"
)

table_id = mujoco.mj_name2id(
    m, mujoco.mjtObj.mjOBJ_GEOM,
    "b386_table"
)

assert object_body >= 0
assert table_id >= 0

def classify(a, b):
    ba = int(m.geom_bodyid[a])
    bb = int(m.geom_bodyid[b])

    if ba == object_body or bb == object_body:
        if a == table_id or b == table_id:
            return "OBJECT_TABLE_SUPPORT"
        return "OBJECT_OTHER_CONTACT"

    if ba == 0 or bb == 0:
        return "NON_OBJECT_WORLD_CONTACT"

    return "NON_OBJECT_BODY_CONTACT"

details = []

for (a, b), info in pairs.items():
    ba = int(m.geom_bodyid[a])
    bb = int(m.geom_bodyid[b])

    details.append({
        "geom1_id": a,
        "geom2_id": b,
        "geom1": geom_name(m, a),
        "geom2": geom_name(m, b),
        "body1": body_name(m, ba),
        "body2": body_name(m, bb),
        "category": classify(a, b),
        **info,
    })

details.sort(
    key=lambda x: (
        x["category"],
        -x["frames"],
        -x["max_pen_mm"]
    )
)

non_object = [
    x for x in details
    if x["category"] in (
        "NON_OBJECT_WORLD_CONTACT",
        "NON_OBJECT_BODY_CONTACT",
    )
]

target_pairs = [
    x for x in details
    if {
        x["geom1"], x["geom2"]
    } == {
        "b386_visual_bin2_near", "ID_42"
    }
]

target_contact_frames = sum(
    x["frames"] for x in target_pairs
)

# This is an audit inventory, not a proof that all
# non-object contacts are unintended collisions.
report = {
    "stage": "B393.19",
    "samples": samples,
    "contact_pair_count": len(details),
    "non_object_contact_pair_count": len(non_object),
    "target_contact_frames": target_contact_frames,
    "contact_pairs": details,
    "target_collision_path_pass": target_contact_frames == 0,
    "all_collision_pairs_reviewed": False,
    "full_collision_path_verified": False,
    "force_closure_verified": False,
    "complete_grasp_success_verified": False,
    "original_xml_modified": False,
    "active_scale": 0.0,
    "hardware_connected": False,
    "torque_enable": False,
}

path = OUT / "B393_19_RESULTS.json"
path.write_text(json.dumps(report, indent=2))

print("\n" + "=" * 70)
print("B393.19 FULL COLLISION AUDIT")
print("=" * 70)

print("SAMPLES:", samples)
print("CONTACT_PAIR_COUNT:", len(details))
print("NON_OBJECT_CONTACT_PAIR_COUNT:", len(non_object))
print("TARGET_CONTACT_FRAMES:", target_contact_frames)

print("\n========== CONTACT PAIRS ==========")

for x in details:
    print(
        f"CATEGORY={x['category']} "
        f"FRAMES={x['frames']} "
        f"MAX_PEN={x['max_pen_mm']:.6f}mm "
        f"PAIR={x['geom1']} <-> {x['geom2']} "
        f"BODIES={x['body1']} <-> {x['body2']}"
    )

print("\n========== SUMMARY ==========")
print(
    "TARGET_COLLISION_PATH_PASS:",
    target_contact_frames == 0
)
print("ALL_COLLISION_PAIRS_REVIEWED: False")
print("FULL_COLLISION_PATH_VERIFIED: False")
print("FORCE_CLOSURE_VERIFIED: False")
print("COMPLETE_GRASP_SUCCESS_VERIFIED: False")
print("ORIGINAL_XML_MODIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", path)
print("B393.19 COMPLETE")
