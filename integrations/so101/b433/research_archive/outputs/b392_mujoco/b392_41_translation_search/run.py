import os
import json
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs")
OUT = ROOT / "b392_mujoco/b392_41_translation_search"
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

P39 = ROOT / (
    "b392_mujoco/b392_39_closure_validation/"
    "B392_39_RESULTS.json"
)

source = json.loads(SOURCE.read_text())
p39 = json.loads(P39.read_text())

q = np.asarray(
    p39["candidate_q_deg"],
    dtype=float
)

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

joint_names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

jids = [
    mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_JOINT, name
    )
    for name in joint_names
]

assert all(j >= 0 for j in jids)

qids = [
    int(m.jnt_qposadr[j])
    for j in jids
]

og = mujoco.mj_name2id(
    m,
    mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom"
)

assert og >= 0

ob = int(m.geom_bodyid[og])

oq = int(
    m.jnt_qposadr[
        int(m.body_jntadr[ob])
    ]
)

record = source["records"][45]

xyz = np.asarray(
    record["object_xyz"],
    dtype=float
)

quat = np.asarray(
    record["object_quaternion"],
    dtype=float
)

quat /= np.linalg.norm(quat)

# Convert object-local translations to world coordinates.
R = np.zeros(9, dtype=float)
mujoco.mju_quat2Mat(R, quat)
R = R.reshape(3, 3)

for name in ("moving_jaw_box2", "moving_jaw_box3"):
    gid = mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_GEOM, name
    )
    assert gid >= 0
    m.geom_contype[gid] = 1
    m.geom_conaffinity[gid] = 1

def geom_name(gid):
    return (
        mujoco.mj_id2name(
            m,
            mujoco.mjtObj.mjOBJ_GEOM,
            gid
        )
        or f"GEOM_{gid}"
    )

def classify(gid):
    bid = int(m.geom_bodyid[gid])

    body = (
        mujoco.mj_id2name(
            m,
            mujoco.mjtObj.mjOBJ_BODY,
            bid
        )
        or ""
    ).lower()

    name = geom_name(gid).lower()

    text = body + " " + name

    if "moving_jaw" in text:
        return "MOVING"

    if "fixed_jaw" in text:
        return "FIXED"

    # Fixed jaw geometries are attached to the
    # gripper body, but not all gripper geometry
    # should be classified as a finger.
    if name.startswith("fixed_jaw"):
        return "FIXED"

    return "OTHER"

def forward(angle, shift_local_mm):
    qq = q.copy()
    qq[5] = float(angle)

    shift = np.asarray(
        shift_local_mm,
        dtype=float
    )

    shift_world = R @ (shift / 1000.0)

    d.qpos[:] = m.qpos0
    d.qvel[:] = 0

    d.qpos[qids] = np.deg2rad(qq)

    d.qpos[oq:oq+3] = xyz + shift_world
    d.qpos[oq+3:oq+7] = quat

    mujoco.mj_forward(m, d)

def contacts():
    found = []

    for c in d.contact[:d.ncon]:
        a = int(c.geom1)
        b = int(c.geom2)

        if og not in (a, b):
            continue

        other = b if a == og else a

        category = classify(other)

        # Only object-jaw/robot contacts.
        if category not in (
            "FIXED", "MOVING", "OTHER"
        ):
            continue

        # Exclude world/table background.
        bid = int(m.geom_bodyid[other])

        if bid == 0:
            continue

        body_name = (
            mujoco.mj_id2name(
                m,
                mujoco.mjtObj.mjOBJ_BODY,
                bid
            )
            or ""
        ).lower()

        if not (
            "jaw" in body_name
            or "gripper" in body_name
            or "jaw" in geom_name(other).lower()
        ):
            continue

        found.append({
            "category": category,
            "geom_id": other,
            "geom_name": geom_name(other),
            "distance_mm": float(
                c.dist * 1000
            )
        })

    return found

def evaluate(shift):
    first_fixed = None
    first_moving = None
    first_both = None
    first_blocker = None

    max_pen = 0.0

    for angle in np.arange(
        45.0, -0.001, -0.5
    ):
        forward(angle, shift)

        cs = contacts()

        fixed = [
            c for c in cs
            if c["category"] == "FIXED"
        ]

        moving = [
            c for c in cs
            if c["category"] == "MOVING"
        ]

        pen = max(
            [0.0] + [
                max(0.0, -c["distance_mm"])
                for c in cs
            ]
        )

        max_pen = max(max_pen, pen)

        if fixed and first_fixed is None:
            first_fixed = float(angle)

        if moving and first_moving is None:
            first_moving = float(angle)

        if (
            fixed
            and moving
            and first_both is None
        ):
            first_both = float(angle)

        if (
            pen > 0.5
            and first_blocker is None
        ):
            first_blocker = {
                "angle_deg": float(angle),
                "max_penetration_mm": pen
            }

        # A feasible candidate must reach
        # dual contact before excessive penetration.
        if first_both is not None:
            break

        if first_blocker is not None:
            break

    return {
        "shift_local_mm": list(shift),
        "first_fixed_deg": first_fixed,
        "first_moving_deg": first_moving,
        "first_both_deg": first_both,
        "first_blocker": first_blocker,
        "max_penetration_mm": max_pen,
        "feasible": (
            first_both is not None
            and first_blocker is None
        )
    }

print("=" * 72)
print("B392.41 LOCAL TRANSLATION SEARCH")
print("=" * 72)

print("WRIST_ROLL_DEG:", q[4])
print("X_RANGE_MM: -10 to +10, step 2")
print("Y_RANGE_MM: -10 to +10, step 2")
print("Z_RANGE_MM: -6 to +6, step 2")
print("GRIPPER_RANGE_DEG: 45 to 0")

results = []

for x in range(-10, 11, 2):
    for y in range(-10, 11, 2):
        for z in range(-6, 7, 2):

            shift = (x, y, z)

            result = evaluate(shift)
            results.append(result)

feasible = [
    r for r in results
    if r["feasible"]
]

feasible.sort(
    key=lambda r: (
        r["max_penetration_mm"],
        np.linalg.norm(
            r["shift_local_mm"]
        )
    )
)

print("\n========== FEASIBLE CANDIDATES ==========")

for i, r in enumerate(feasible[:10], 1):
    print(
        f"CANDIDATE_{i}:",
        r
    )

print("\n========== SUMMARY ==========")

print("CANDIDATES_CHECKED:", len(results))
print("FEASIBLE_COUNT:", len(feasible))

print(
    "BEST_CANDIDATE:",
    feasible[0] if feasible else None
)

output = OUT / "B392_41_RESULTS.json"

output.write_text(
    json.dumps(
        {
            "stage": "B392.41",
            "results": results,
            "feasible_candidates": feasible,
            "geometric_screening_only": True,
            "ik_verified": False,
            "dynamic_grasp_verified": False,
            "hardware_connected": False,
            "active_scale": 0.0
        },
        indent=2,
        ensure_ascii=False
    )
)

print("GEOMETRIC_SCREENING_ONLY: True")
print("IK_VERIFIED: False")
print("DYNAMIC_GRASP_VERIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", output)
print("B392.41 COMPLETE")
