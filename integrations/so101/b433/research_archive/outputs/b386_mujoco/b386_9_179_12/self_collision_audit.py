import json
import math
import hashlib
from pathlib import Path
from itertools import combinations

import numpy as np
import mujoco


ROOT = Path("outputs/b386_mujoco")

SCENE = (
    ROOT / "b386_9_84/scene_v15_shifted_wall/"
    "scene_b386_act70_visual_v15_shifted_wall.xml"
)

PREVIOUS = (
    ROOT / "b386_9_179_11/"
    "full_environment_continuous_audit.json"
)

OUT = (
    ROOT / "b386_9_179_12/"
    "self_collision_discrete_audit.json"
)

EXPECTED_HASH = (
    "903ed4f6790f89b13e3f127903adfe311fd0a3c33"
    "e78c03794eea28c797df772"
)

JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
]

TARGET_DEG = [
    -54.32529088906062,
    -2.1468543014362016,
    14.022946794923113,
    31.581614104367823,
    -130.83918008106775,
]

GRIPPER_DEG = 17.499996040918493

SAMPLES = 321
THRESHOLD_MM = 2.0
DISTMAX_M = 2.0


print("========== B386.9.179.12 ==========")

# ---------------------------------------------------------
# 1. Verify previous acceptance
# ---------------------------------------------------------

assert mujoco.__version__ == "3.12.0"

for p in (SCENE, PREVIOUS):
    assert p.is_file(), f"MISSING: {p}"

scene_hash = hashlib.sha256(
    SCENE.read_bytes()
).hexdigest()

assert scene_hash == EXPECTED_HASH

previous = json.loads(PREVIOUS.read_text())

assert previous["scene_sha256"] == EXPECTED_HASH
assert previous["mujoco_version"] == "3.12.0"
assert previous["total_certified_pairs"] == 390
assert previous["total_unverified_pairs"] == 0
assert previous[
    "all_390_pair_continuous_clearance_verified"
] is True

print("MUJOCO:", mujoco.__version__)
print("SCENE_HASH: PASS")
print("ENVIRONMENT_390: PASS")


# ---------------------------------------------------------
# 2. Compile original model
# ---------------------------------------------------------

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

qpos0 = model.qpos0.copy()

joint_addresses = []

for name, target in zip(JOINTS, TARGET_DEG):

    jid = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        name
    )

    assert jid >= 0, name

    assert int(model.jnt_type[jid]) == int(
        mujoco.mjtJoint.mjJNT_HINGE
    )

    if model.jnt_limited[jid]:
        low, high = model.jnt_range[jid]
        assert low <= 0.0 <= high
        assert low <= math.radians(target) <= high

    joint_addresses.append(
        int(model.jnt_qposadr[jid])
    )

gripper_id = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_JOINT,
    "gripper"
)

assert gripper_id >= 0

assert int(model.jnt_type[gripper_id]) == int(
    mujoco.mjtJoint.mjJNT_HINGE
)

gripper_address = int(
    model.jnt_qposadr[gripper_id]
)

if model.jnt_limited[gripper_id]:
    low, high = model.jnt_range[gripper_id]
    assert low <= math.radians(GRIPPER_DEG) <= high


def geom_name(gid):
    return (
        mujoco.mj_id2name(
            model,
            mujoco.mjtObj.mjOBJ_GEOM,
            int(gid)
        )
        or f"geom_{gid}"
    )


def body_name(bid):
    return (
        mujoco.mj_id2name(
            model,
            mujoco.mjtObj.mjOBJ_BODY,
            int(bid)
        )
        or f"body_{bid}"
    )


# ---------------------------------------------------------
# 3. Identify robot collision geometries
# ---------------------------------------------------------

robot_geoms = []

for gid in range(model.ngeom):

    group = int(model.geom_group[gid])

    contype = int(model.geom_contype[gid])
    conaffinity = int(model.geom_conaffinity[gid])

    if group not in (3, 4):
        continue

    if contype == 0 and conaffinity == 0:
        continue

    robot_geoms.append(gid)

assert len(robot_geoms) == 30, (
    f"UNEXPECTED_ROBOT_GEOM_COUNT: {len(robot_geoms)}"
)

print("\n========== ROBOT GEOMETRIES ==========")
print("ROBOT_GEOM_COUNT:", len(robot_geoms))


# ---------------------------------------------------------
# 4. Classify self-collision pairs
#
# Same-body pairs are structurally fixed.
#
# Direct parent-child pairs may have intentional overlap.
# Exclude them only from this first diagnostic.
# They remain explicitly recorded as not checked.
# ---------------------------------------------------------

checked_pairs = []
excluded_pairs = []

for gid1, gid2 in combinations(robot_geoms, 2):

    body1 = int(model.geom_bodyid[gid1])
    body2 = int(model.geom_bodyid[gid2])

    same_body = body1 == body2

    direct_parent_child = (
        int(model.body_parentid[body1]) == body2
        or int(model.body_parentid[body2]) == body1
    )

    pair = {
        "geom1_id": gid1,
        "geom2_id": gid2,
        "geom1": geom_name(gid1),
        "geom2": geom_name(gid2),
        "body1": body_name(body1),
        "body2": body_name(body2),
    }

    if same_body or direct_parent_child:

        pair["exclusion_reason"] = (
            "SAME_BODY"
            if same_body
            else "DIRECT_PARENT_CHILD"
        )

        excluded_pairs.append(pair)

    else:

        pair.update({
            "minimum_mm": None,
            "minimum_step": None,
            "minimum_alpha": None,
            "below_2mm_samples": 0,
            "api_errors": 0,
            "fromto_mismatches": 0,
            "capped_samples": 0,
        })

        checked_pairs.append(pair)

total_possible = len(robot_geoms) * (
    len(robot_geoms) - 1
) // 2

assert len(checked_pairs) + len(excluded_pairs) == total_possible

print("TOTAL_POSSIBLE_SELF_PAIRS:", total_possible)
print("CHECKED_SELF_PAIRS:", len(checked_pairs))
print("EXCLUDED_STRUCTURAL_PAIRS:", len(excluded_pairs))


# ---------------------------------------------------------
# 5. Offline discrete self-distance audit
# ---------------------------------------------------------

print("\n========== RUNNING SELF-COLLISION AUDIT ==========")

for step in range(SAMPLES):

    alpha = step / (SAMPLES - 1)

    data.qpos[:] = qpos0

    for addr, target in zip(
        joint_addresses,
        TARGET_DEG
    ):
        data.qpos[addr] = (
            alpha * math.radians(target)
        )

    data.qpos[gripper_address] = math.radians(
        GRIPPER_DEG
    )

    # Kinematics only: never call mj_step.
    mujoco.mj_forward(model, data)

    for p in checked_pairs:

        fromto = np.zeros(6, dtype=np.float64)

        try:

            distance_m = float(
                mujoco.mj_geomDistance(
                    model,
                    data,
                    p["geom1_id"],
                    p["geom2_id"],
                    DISTMAX_M,
                    fromto
                )
            )

            if not math.isfinite(distance_m):
                raise ValueError("NONFINITE_DISTANCE")

            if not np.all(np.isfinite(fromto)):
                raise ValueError("NONFINITE_FROMTO")

        except Exception:
            p["api_errors"] += 1
            continue

        distance_mm = distance_m * 1000.0

        if distance_m >= DISTMAX_M - 1e-12:
            p["capped_samples"] += 1
        else:
            segment_mm = float(
                np.linalg.norm(
                    fromto[3:] - fromto[:3]
                ) * 1000.0
            )

            if (
                abs(abs(distance_mm) - segment_mm)
                > 0.02
            ):
                p["fromto_mismatches"] += 1

        if distance_mm < THRESHOLD_MM:
            p["below_2mm_samples"] += 1

        if (
            p["minimum_mm"] is None
            or distance_mm < p["minimum_mm"]
        ):
            p["minimum_mm"] = distance_mm
            p["minimum_step"] = step
            p["minimum_alpha"] = alpha

    if step % 80 == 0 or step == SAMPLES - 1:
        print(
            f"STEP={step:3d}/{SAMPLES-1} "
            f"ALPHA={alpha:.6f}"
        )


# ---------------------------------------------------------
# 6. Verdict
# ---------------------------------------------------------

checked_pairs.sort(
    key=lambda x: (
        float("inf")
        if x["minimum_mm"] is None
        else x["minimum_mm"]
    )
)

api_errors = sum(
    p["api_errors"] for p in checked_pairs
)

mismatches = sum(
    p["fromto_mismatches"] for p in checked_pairs
)

below_threshold = [
    p for p in checked_pairs
    if (
        p["minimum_mm"] is not None
        and p["minimum_mm"] < THRESHOLD_MM
    )
]

discrete_pass = (
    api_errors == 0
    and mismatches == 0
    and len(below_threshold) == 0
    and all(
        p["minimum_mm"] is not None
        for p in checked_pairs
    )
)

report = {
    "stage": "B386.9.179.12",
    "method": "DISCRETE_SELF_GEOMETRY_DISTANCE_AUDIT",
    "mujoco_version": mujoco.__version__,
    "scene_sha256": scene_hash,
    "path_samples": SAMPLES,
    "robot_geom_count": len(robot_geoms),
    "total_possible_self_pairs": total_possible,
    "checked_self_pairs": len(checked_pairs),
    "excluded_structural_pairs": len(excluded_pairs),
    "total_attempted_distance_checks": (
        SAMPLES * len(checked_pairs)
    ),
    "clearance_threshold_mm": THRESHOLD_MM,
    "api_errors": api_errors,
    "fromto_mismatches": mismatches,
    "pairs_below_2mm": len(below_threshold),
    "minimum_pair": (
        checked_pairs[0]
        if checked_pairs
        else None
    ),
    "checked_pairs_discrete_pass": discrete_pass,
    "full_self_collision_verified": False,
    "continuous_self_collision_verified": False,
    "excluded_pairs_verified": False,
    "environment_clearance_verified_from_previous": True,
    "grasp_success_verified": False,
    "real_robot_safety_verified": False,
    "original_xml_modified": False,
    "mj_step_executed": False,
    "real_robot_connection": False,
    "torque_enable": False,
    "ppo_training": False,
    "active_scale": 0.0,
    "checked_pair_results": checked_pairs,
    "excluded_pair_results": excluded_pairs
}

OUT.write_text(
    json.dumps(
        report,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

assert hashlib.sha256(
    SCENE.read_bytes()
).hexdigest() == EXPECTED_HASH

print("\n========== 10 CLOSEST SELF PAIRS ==========")

for p in checked_pairs[:10]:
    print(
        f'{p["geom1"]:<25} '
        f'{p["geom2"]:<25} '
        f'MIN={p["minimum_mm"]}mm '
        f'STEP={p["minimum_step"]}'
    )

print("\n========== FINAL VERDICT ==========")

print("TOTAL_POSSIBLE_SELF_PAIRS:", total_possible)
print("CHECKED_SELF_PAIRS:", len(checked_pairs))
print("EXCLUDED_STRUCTURAL_PAIRS:", len(excluded_pairs))

print(
    "ATTEMPTED_DISTANCE_CHECKS:",
    SAMPLES * len(checked_pairs)
)

print("API_ERRORS:", api_errors)
print("FROMTO_MISMATCHES:", mismatches)
print("PAIRS_BELOW_2MM:", len(below_threshold))

print(
    "CHECKED_PAIRS_DISCRETE:",
    "PASS" if discrete_pass else "NEEDS_REVIEW"
)

print("CONTINUOUS_SELF_COLLISION: NOT_VERIFIED")
print("FULL_SELF_COLLISION: NOT_VERIFIED")
print("REAL_ROBOT_SAFETY: NOT_VERIFIED")

print("\n========== SAFETY ==========")
print("XML_MODIFIED: NO")
print("MJ_STEP_EXECUTED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("PPO_TRAINING: NO")
print("ACTIVE_SCALE: 0.0")

print("\nREPORT:", OUT)
print("B386_9_179_12_COMPLETE")
