import os
import json
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs")
OUT = ROOT / "b392_mujoco/b392_54_closure_scan"
OUT.mkdir(parents=True, exist_ok=True)

SCENE = ROOT / (
    "b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/"
    "scene_b388_1_gap50.xml"
)

SOURCE = ROOT / (
    "b391_mujoco/"
    "b391_21_3_camera_collision_ablation/"
    "EP56_CONTACT_EXCLUDED/"
    "B391_21_3_EP56_CONTACT_EXCLUDED.json"
)

P53 = ROOT / (
    "b392_mujoco/b392_53_center_ik/"
    "B392_53_RESULTS.json"
)

source = json.loads(SOURCE.read_text())
p53 = json.loads(P53.read_text())

q0 = np.asarray(
    p53["candidate_q_deg"], dtype=float
)

record = source["records"][45]

object_xyz = np.asarray(
    record["object_xyz"], dtype=float
)

object_quat = np.asarray(
    record["object_quaternion"], dtype=float
)
object_quat /= np.linalg.norm(object_quat)

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

jids = [
    mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_JOINT, n
    )
    for n in names
]

assert all(j >= 0 for j in jids)

qids = [
    int(m.jnt_qposadr[j])
    for j in jids
]

def gid(name):
    i = mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_GEOM, name
    )
    assert i >= 0, name
    return i

og = gid("b386_object_geom")

ob = int(m.geom_bodyid[og])
oj = int(m.body_jntadr[ob])

assert oj >= 0
assert m.jnt_type[oj] == mujoco.mjtJoint.mjJNT_FREE

oq = int(m.jnt_qposadr[oj])

def geom_name(i):
    return (
        mujoco.mj_id2name(
            m, mujoco.mjtObj.mjOBJ_GEOM, i
        ) or f"GEOM_{i}"
    )

def body_name(i):
    bid = int(m.geom_bodyid[i])
    return (
        mujoco.mj_id2name(
            m, mujoco.mjtObj.mjOBJ_BODY, bid
        ) or ""
    )

def evaluate(angle):
    q = q0.copy()
    q[5] = angle

    d.qpos[:] = m.qpos0
    d.qvel[:] = 0

    d.qpos[qids] = np.deg2rad(q)

    d.qpos[oq:oq+3] = object_xyz
    d.qpos[oq+3:oq+7] = object_quat

    mujoco.mj_forward(m, d)

    fixed = []
    moving = []
    other = []

    for c in d.contact[:d.ncon]:
        a = int(c.geom1)
        b = int(c.geom2)

        if og not in (a, b):
            continue

        g = b if a == og else a

        gn = geom_name(g)
        bn = body_name(g)

        row = {
            "geom": gn,
            "distance_mm": float(c.dist * 1000)
        }

        if gn.startswith("fixed_jaw"):
            fixed.append(row)
        elif "moving_jaw" in gn or "moving_jaw" in bn:
            moving.append(row)
        else:
            other.append(row)

    gripper_contacts = fixed + moving

    gripper_pen = max(
        [0.0] + [
            max(0.0, -c["distance_mm"])
            for c in gripper_contacts
        ]
    )

    other_pen = max(
        [0.0] + [
            max(0.0, -c["distance_mm"])
            for c in other
        ]
    )

    return {
        "angle_deg": float(angle),
        "fixed_count": len(fixed),
        "moving_count": len(moving),
        "other_count": len(other),
        "dual_contact": bool(fixed and moving),
        "max_gripper_pen_mm": float(gripper_pen),
        "max_other_pen_mm": float(other_pen),
        "fixed": fixed,
        "moving": moving,
        "other": other
    }

angles = np.arange(45.0, -0.001, -0.25)

results = [
    evaluate(float(angle))
    for angle in angles
]

open_pose = results[0]

first_fixed = next(
    (r for r in results if r["fixed_count"] > 0),
    None
)

first_moving = next(
    (r for r in results if r["moving_count"] > 0),
    None
)

first_dual = next(
    (r for r in results if r["dual_contact"]),
    None
)

first_blocker = next(
    (
        r for r in results
        if r["max_gripper_pen_mm"] > 0.5
    ),
    None
)

# Validity is deliberately conservative:
# require an initially clear gripper,
# no earlier >0.5 mm penetration,
# and dual contact at the candidate angle.
valid = []

if open_pose["max_gripper_pen_mm"] <= 0.05:
    for r in results:
        if r["max_gripper_pen_mm"] > 0.5:
            break

        if r["dual_contact"]:
            valid.append(r)

print("=" * 72)
print("B392.54 FIXED-POSE CLOSURE SCAN")
print("=" * 72)

print("\n========== KEY EVENTS ==========")

for label, row in [
    ("OPEN_45", open_pose),
    ("FIRST_FIXED", first_fixed),
    ("FIRST_MOVING", first_moving),
    ("FIRST_DUAL", first_dual),
    ("FIRST_BLOCKER", first_blocker),
]:
    if row is None:
        print(label, "NONE")
    else:
        print(
            label,
            "ANGLE=", row["angle_deg"],
            "FIXED=", row["fixed_count"],
            "MOVING=", row["moving_count"],
            "GRIPPER_PEN_MM=",
            round(row["max_gripper_pen_mm"], 5),
            "OTHER_PEN_MM=",
            round(row["max_other_pen_mm"], 5)
        )

print("\n========== ANGLES 20 TO 10 ==========")

for r in results:
    if 10 <= r["angle_deg"] <= 20:
        if (
            abs(r["angle_deg"] - round(r["angle_deg"])) < 1e-8
            or r["dual_contact"]
        ):
            print(
                "ANGLE=", r["angle_deg"],
                "FIXED=", r["fixed_count"],
                "MOVING=", r["moving_count"],
                "DUAL=", r["dual_contact"],
                "GRIPPER_PEN_MM=",
                round(r["max_gripper_pen_mm"], 5)
            )

output = OUT / "B392_54_RESULTS.json"

output.write_text(
    json.dumps({
        "stage": "B392.54",
        "q_base_deg": q0.tolist(),
        "open_pose": open_pose,
        "first_fixed": first_fixed,
        "first_moving": first_moving,
        "first_dual": first_dual,
        "first_blocker": first_blocker,
        "valid_candidates": valid,
        "all_angles": results,
        "static_closure_only": True,
        "contact_normals_verified": False,
        "full_path_verified": False,
        "dynamic_grasp_verified": False,
        "original_xml_modified": False,
        "active_scale": 0.0,
        "hardware_connected": False,
        "torque_enable": False
    }, indent=2, ensure_ascii=False)
)

print("\n========== SUMMARY ==========")
print("TOTAL_ANGLES:", len(results))
print(
    "OPEN_GRIPPER_PEN_MM:",
    round(
        open_pose["max_gripper_pen_mm"], 6
    )
)
print("VALID_CANDIDATE_COUNT:", len(valid))
print("STATIC_CLOSURE_ONLY: True")
print("CONTACT_NORMALS_VERIFIED: False")
print("FULL_PATH_VERIFIED: False")
print("DYNAMIC_GRASP_VERIFIED: False")
print("ORIGINAL_XML_MODIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", output)
print("B392.54 COMPLETE")
