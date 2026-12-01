import os
import json
from pathlib import Path
from collections import Counter

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs")
OUT = ROOT / "b392_mujoco/b392_56_blocker_audit"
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

P55 = ROOT / (
    "b392_mujoco/b392_55_center_search/"
    "B392_55_RESULTS.json"
)

source = json.loads(SOURCE.read_text())
p55 = json.loads(P55.read_text())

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

def evaluate(q):
    d.qpos[:] = m.qpos0
    d.qvel[:] = 0

    d.qpos[qids] = np.deg2rad(q)

    d.qpos[oq:oq+3] = object_xyz
    d.qpos[oq+3:oq+7] = object_quat

    mujoco.mj_forward(m, d)

    rows = []

    for c in d.contact[:d.ncon]:
        a = int(c.geom1)
        b = int(c.geom2)

        if og not in (a, b):
            continue

        g = b if a == og else a

        gn = geom_name(g)
        bn = body_name(g)

        if gn.startswith("fixed_jaw"):
            side = "FIXED"
        elif "moving_jaw" in gn or "moving_jaw" in bn:
            side = "MOVING"
        else:
            continue

        rows.append({
            "side": side,
            "geom": gn,
            "distance_mm": float(c.dist * 1000)
        })

    return rows

def max_pen(rows):
    return max(
        [0.0] + [
            max(0.0, -r["distance_mm"])
            for r in rows
        ]
    )

candidates = [
    r for r in p55["all_candidates"]
    if r.get("status") == "NO_VALID_DUAL"
]

assert len(candidates) == 10, (
    f"Expected 10 open-clear candidates, "
    f"found {len(candidates)}"
)

results = []
blocker_counter = Counter()

print("=" * 72)
print("B392.56 COLLISION BLOCKER ROOT CAUSE")
print("=" * 72)

for candidate in candidates:
    q0 = np.asarray(
        candidate["q_open_deg"], dtype=float
    )

    first_blocker = None
    first_dual = None

    for angle in np.arange(45.0, -0.001, -0.25):
        q = q0.copy()
        q[5] = float(angle)

        rows = evaluate(q)

        fixed = [
            r for r in rows
            if r["side"] == "FIXED"
        ]

        moving = [
            r for r in rows
            if r["side"] == "MOVING"
        ]

        if first_dual is None and fixed and moving:
            first_dual = {
                "angle_deg": float(angle),
                "max_pen_mm": max_pen(rows)
            }

        if first_blocker is None and max_pen(rows) > 0.5:
            worst = min(
                rows,
                key=lambda r: r["distance_mm"]
            )

            first_blocker = {
                "angle_deg": float(angle),
                "side": worst["side"],
                "geom": worst["geom"],
                "penetration_mm": float(
                    -worst["distance_mm"]
                ),
                "fixed_count": len(fixed),
                "moving_count": len(moving),
                "fixed_max_pen_mm": max_pen(fixed),
                "moving_max_pen_mm": max_pen(moving),
                "contacts": rows
            }

            blocker_counter[
                (worst["side"], worst["geom"])
            ] += 1

    result = {
        "dx_mm": candidate["dx_mm"],
        "dy_mm": candidate["dy_mm"],
        "first_blocker": first_blocker,
        "first_dual": first_dual
    }

    results.append(result)

    print(
        f"DX={candidate['dx_mm']:+.1f}",
        f"DY={candidate['dy_mm']:+.1f}",
        "BLOCKER=",
        first_blocker["geom"]
        if first_blocker else None,
        "SIDE=",
        first_blocker["side"]
        if first_blocker else None,
        "ANGLE=",
        first_blocker["angle_deg"]
        if first_blocker else None,
        "PEN_MM=",
        round(
            first_blocker["penetration_mm"], 4
        )
        if first_blocker else None,
        "FIRST_DUAL=",
        first_dual
    )

print("\n========== BLOCKER DISTRIBUTION ==========")

for (side, geom), count in blocker_counter.most_common():
    print(
        "SIDE=", side,
        "GEOM=", geom,
        "COUNT=", count
    )

output = OUT / "B392_56_RESULTS.json"

output.write_text(
    json.dumps({
        "stage": "B392.56",
        "total_candidates": len(results),
        "blocker_distribution": [
            {
                "side": side,
                "geom": geom,
                "count": count
            }
            for (side, geom), count
            in blocker_counter.most_common()
        ],
        "results": results,
        "static_audit_only": True,
        "full_path_verified": False,
        "dynamic_grasp_verified": False,
        "original_xml_modified": False,
        "active_scale": 0.0,
        "hardware_connected": False,
        "torque_enable": False
    }, indent=2, ensure_ascii=False)
)

print("\n========== SUMMARY ==========")
print("CANDIDATES:", len(results))
print(
    "BLOCKER_IDENTIFIED:",
    sum(r["first_blocker"] is not None for r in results)
)
print(
    "DUAL_CONTACT_OBSERVED:",
    sum(r["first_dual"] is not None for r in results)
)
print("STATIC_AUDIT_ONLY: True")
print("FULL_PATH_VERIFIED: False")
print("DYNAMIC_GRASP_VERIFIED: False")
print("ORIGINAL_XML_MODIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", output)
print("B392.56 COMPLETE")
