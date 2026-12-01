import os
import json
import runpy
from pathlib import Path
from collections import Counter

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

OUT = Path("outputs/b393_mujoco/b393_10_final_audit")
OUT.mkdir(parents=True, exist_ok=True)

original_step = mujoco.mj_step
samples = []
unexpected = Counter()
model_info = {}

def name(m, kind, idx):
    return mujoco.mj_id2name(m, kind, idx) or f"ID_{idx}"

def box_corners(m, d, gid):
    """World-space corners for a MuJoCo box geom."""
    size = np.asarray(m.geom_size[gid], dtype=float)
    offsets = np.array([
        [sx*size[0], sy*size[1], sz*size[2]]
        for sx in (-1, 1)
        for sy in (-1, 1)
        for sz in (-1, 1)
    ])
    rot = np.asarray(d.geom_xmat[gid]).reshape(3, 3)
    pos = np.asarray(d.geom_xpos[gid])
    return offsets @ rot.T + pos

def tracked_step(m, d, *args, **kwargs):
    result = original_step(m, d, *args, **kwargs)

    if not model_info:
        og = mujoco.mj_name2id(
            m, mujoco.mjtObj.mjOBJ_GEOM,
            "b386_object_geom"
        )
        tg = mujoco.mj_name2id(
            m, mujoco.mjtObj.mjOBJ_GEOM,
            "b386_table"
        )
        assert og >= 0 and tg >= 0
        assert m.geom_type[og] == mujoco.mjtGeom.mjGEOM_BOX
        assert m.geom_type[tg] == mujoco.mjtGeom.mjGEOM_BOX
        model_info.update(object_geom=og, table_geom=tg)

    og = model_info["object_geom"]
    tg = model_info["table_geom"]

    object_corners = box_corners(m, d, og)

    table_pos = np.asarray(d.geom_xpos[tg])
    table_rot = np.asarray(d.geom_xmat[tg]).reshape(3, 3)
    table_normal = table_rot[:, 2]

    table_top_point = (
        table_pos
        + table_normal * float(m.geom_size[tg, 2])
    )

    # Signed clearance from object's lowest corner to
    # the infinite plane of the table's top face.
    signed = (
        object_corners - table_top_point
    ) @ table_normal

    clearance_mm = float(np.min(signed) * 1000)

    table_contacts = 0
    jaw_contacts = 0
    other_object_contacts = 0
    unexpected_this_step = set()

    for c in d.contact[:d.ncon]:
        if float(c.dist) > 0:
            continue

        a = int(c.geom1)
        b = int(c.geom2)

        if og in (a, b):
            other = b if a == og else a

            if other == tg:
                table_contacts += 1
            else:
                gn = name(
                    m, mujoco.mjtObj.mjOBJ_GEOM, other
                )
                bn = name(
                    m, mujoco.mjtObj.mjOBJ_BODY,
                    int(m.geom_bodyid[other])
                )

                if (
                    gn.startswith("fixed_jaw")
                    or "moving_jaw" in gn
                    or "moving_jaw" in bn
                ):
                    jaw_contacts += 1
                else:
                    other_object_contacts += 1
                    unexpected_this_step.add(
                        f"OBJECT:{gn}"
                    )
        else:
            # Preserve every non-object collision for review.
            # Some may be normal resting or structural contacts.
            na = name(
                m, mujoco.mjtObj.mjOBJ_GEOM, a
            )
            nb = name(
                m, mujoco.mjtObj.mjOBJ_GEOM, b
            )
            unexpected_this_step.add(
                f"{na} <-> {nb}"
            )

    for pair in unexpected_this_step:
        unexpected[pair] += 1

    samples.append({
        "time_s": float(d.time),
        "clearance_mm": clearance_mm,
        "table_contacts": table_contacts,
        "jaw_contacts": jaw_contacts,
        "other_object_contacts": other_object_contacts,
        "non_expected_pairs": len(unexpected_this_step),
    })

    return result

mujoco.mj_step = tracked_step

try:
    # Replay the established B393.8 experiment unchanged.
    ctx = runpy.run_path(
        "outputs/b393_mujoco/"
        "b393_8_dynamic_lift/run.py"
    )
finally:
    mujoco.mj_step = original_step

assert samples, "NO_SAMPLES"

# B393.8 begins lifting at simulation time 4 seconds.
lift = [r for r in samples if r["time_s"] > 4.0]
hold = [r for r in samples if r["time_s"] >= 6.0]

assert lift and hold, "INCOMPLETE_LIFT_REPLAY"

min_hold_clearance = min(
    r["clearance_mm"] for r in hold
)

hold_table_free_ratio = sum(
    r["table_contacts"] == 0 for r in hold
) / len(hold)

hold_positive_clearance_ratio = sum(
    r["clearance_mm"] > 0 for r in hold
) / len(hold)

last_table_contact = max(
    (
        r["time_s"] for r in lift
        if r["table_contacts"] > 0
    ),
    default=None
)

report = {
    "stage": "B393.10",
    "samples": len(samples),
    "lift_samples": len(lift),
    "hold_samples": len(hold),
    "final_clearance_mm": samples[-1]["clearance_mm"],
    "min_hold_clearance_mm": min_hold_clearance,
    "hold_table_free_ratio": hold_table_free_ratio,
    "hold_positive_clearance_ratio":
        hold_positive_clearance_ratio,
    "last_table_contact_s": last_table_contact,
    "unexpected_contact_pairs": dict(unexpected),
    "unexpected_contact_pair_count": len(unexpected),
    "other_object_contact_frames": sum(
        r["other_object_contacts"] > 0
        for r in lift
    ),
    "geometry_clearance_screen_pass": (
        min_hold_clearance > 1.0
        and hold_table_free_ratio >= 0.95
        and hold_positive_clearance_ratio >= 0.95
    ),
    "collision_review_required": bool(unexpected),
    "full_collision_path_verified": False,
    "force_closure_verified": False,
    "complete_grasp_success_verified": False,
    "original_xml_modified": False,
    "active_scale": 0.0,
    "hardware_connected": False,
    "torque_enable": False,
}

path = OUT / "B393_10_RESULTS.json"
path.write_text(
    json.dumps(report, indent=2, ensure_ascii=False)
)

print("\n" + "=" * 70)
print("B393.10 FINAL GEOMETRY AND COLLISION AUDIT")
print("=" * 70)

for key in [
    "samples",
    "lift_samples",
    "hold_samples",
    "final_clearance_mm",
    "min_hold_clearance_mm",
    "hold_table_free_ratio",
    "hold_positive_clearance_ratio",
    "last_table_contact_s",
    "unexpected_contact_pair_count",
    "other_object_contact_frames",
    "geometry_clearance_screen_pass",
    "collision_review_required",
]:
    print(f"{key.upper()}: {report[key]}")

print("\n========== CONTACT PAIRS ==========")
for pair, count in unexpected.most_common(20):
    print(f"FRAMES={count} PAIR={pair}")

print("\n========== SUMMARY ==========")
print(
    "GEOMETRY_CLEARANCE_SCREEN_PASS:",
    report["geometry_clearance_screen_pass"]
)
print(
    "COLLISION_REVIEW_REQUIRED:",
    report["collision_review_required"]
)
print("FULL_COLLISION_PATH_VERIFIED: False")
print("FORCE_CLOSURE_VERIFIED: False")
print("COMPLETE_GRASP_SUCCESS_VERIFIED: False")
print("ORIGINAL_XML_MODIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", path)
print("B393.10 COMPLETE")
