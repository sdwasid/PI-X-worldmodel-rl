import json
import math
import hashlib
from pathlib import Path

import numpy as np
import mujoco


# ============================================================
# B386.9.179.10
# Continuous clearance certificate for 55 historical pairs.
#
# Offline only:
# - No mj_step
# - No real robot
# - No torque enable
# - No PPO training
# - No original XML modification
# ============================================================

BASE = Path("outputs/b386_mujoco")

SCENE = (
    BASE
    / "b386_9_84"
    / "scene_v15_shifted_wall"
    / "scene_b386_act70_visual_v15_shifted_wall.xml"
)

DENSE_REPORT = (
    BASE
    / "b386_9_179_9"
    / "dense_55_pair_distance_audit.json"
)

DENSE_SOURCE = (
    BASE
    / "b386_9_179_9"
    / "dense_55_pair_distance_audit.py"
)

B173 = (
    BASE
    / "b386_9_173"
    / "pair_level_unverified_diagnostic.json"
)

OUT = (
    BASE
    / "b386_9_179_10"
    / "continuous_clearance_certificate.json"
)

EXPECTED_HASH = (
    "903ed4f6790f89b13e3f127903adfe311fd0a3c33"
    "e78c03794eea28c797df772"
)

JOINT_NAMES = [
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

SAMPLES = 8193

THRESHOLD_MM = 2.0

# Additional numerical allowance.
EPSILON_MM = 0.02


# ============================================================
# 1. Source validation
# ============================================================

print("========== B386.9.179.10 ==========")

assert mujoco.__version__ == "3.12.0", (
    f"MUJOCO_VERSION_MISMATCH: {mujoco.__version__}"
)

for p in [SCENE, DENSE_REPORT, DENSE_SOURCE, B173]:
    assert p.is_file(), f"MISSING: {p}"

scene_hash = hashlib.sha256(
    SCENE.read_bytes()
).hexdigest()

assert scene_hash == EXPECTED_HASH

dense = json.loads(DENSE_REPORT.read_text())
historical = json.loads(B173.read_text())

assert dense["mujoco_version"] == "3.12.0"
assert dense["scene_sha256"] == EXPECTED_HASH
assert dense["path_samples"] == SAMPLES
assert dense["pair_count"] == 55
assert dense["total_distance_checks"] == 450615
assert dense["total_api_errors"] == 0
assert dense["total_fromto_mismatches"] == 0
assert dense["total_capped_samples"] == 0

assert len(dense["results"]) == 55
assert len(historical["pair_groups"]) == 55

source_text = DENSE_SOURCE.read_text()

# Reject unexpected scan implementations.
assert "np.linspace(0.0, 1.0, SAMPLES)" in source_text
assert "mujoco.mj_geomDistance(" in source_text
assert 'target if name == "gripper" else alpha * target' in source_text
assert "mujoco.mj_forward(model, data)" in source_text

source_hash = hashlib.sha256(
    DENSE_SOURCE.read_bytes()
).hexdigest()

print("MUJOCO:", mujoco.__version__)
print("SCENE_HASH: PASS")
print("DENSE_REPORT: PASS")
print("DENSE_SOURCE_CHECK: PASS")
print("DENSE_SOURCE_SHA256:", source_hash)
print("HISTORICAL_PAIRS:", len(historical["pair_groups"]))


# ============================================================
# 2. Compile original model
# ============================================================

model = mujoco.MjModel.from_xml_path(str(SCENE))

assert model.ngeom == 61

joint_ids = []

for name, target_deg in zip(JOINT_NAMES, TARGET_DEG):

    jid = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        name
    )

    assert jid >= 0, name

    assert int(model.jnt_type[jid]) == int(
        mujoco.mjtJoint.mjJNT_HINGE
    )

    # Check full interpolation range, not just target.
    if bool(model.jnt_limited[jid]):
        low, high = model.jnt_range[jid]

        assert low <= 0.0 <= high, name
        assert low <= math.radians(target_deg) <= high, name

    joint_ids.append(jid)

gripper_jid = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_JOINT,
    "gripper"
)

assert gripper_jid >= 0

if bool(model.jnt_limited[gripper_jid]):
    low, high = model.jnt_range[gripper_jid]
    assert low <= math.radians(GRIPPER_DEG) <= high

assert np.all(np.isfinite(model.geom_rbound))


# ============================================================
# 3. Geometry identification
# ============================================================

def resolve_geom(name):

    gid = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_GEOM,
        name
    )

    if gid < 0 and name.startswith("geom_"):
        gid = int(name.removeprefix("geom_"))

    assert 0 <= gid < model.ngeom, name

    return gid


# ============================================================
# 4. Conservative distance from a joint axis
#
# For each ancestor hinge joint:
#
# radius <=
#   |joint anchor offset|
#   + sum(|downstream body offsets|)
#   + |geom local position|
#   + geom bounding radius
#
# Triangle inequality guarantees this is an upper bound
# on distance from the joint anchor to any point of
# the geometry under the fixed-link kinematic model.
# ============================================================

def ancestor_radius_bound(jid, gid):

    joint_body = int(model.jnt_bodyid[jid])
    geom_body = int(model.geom_bodyid[gid])

    current = geom_body
    downstream_length = 0.0

    while current != joint_body:

        # Reached world without finding ancestor joint.
        if current == 0:
            return None

        downstream_length += float(
            np.linalg.norm(model.body_pos[current])
        )

        parent = int(model.body_parentid[current])

        assert parent != current

        current = parent

    radius = (
        float(np.linalg.norm(model.jnt_pos[jid]))
        + downstream_length
        + float(np.linalg.norm(model.geom_pos[gid]))
        + float(model.geom_rbound[gid])
    )

    assert math.isfinite(radius)
    assert radius >= 0.0

    return radius


# ============================================================
# 5. Conservative geometry motion-speed upper bound
#
# q_j(alpha) = alpha * target_j
#
# Every point of the geometry has speed bounded by:
# sum_j |target_j_rad| * radius_bound_j
#
# The gripper joint is fixed and contributes zero.
# ============================================================

def geom_lipschitz_m(gid):

    total = 0.0
    contributions = []

    for name, jid, deg in zip(
        JOINT_NAMES,
        joint_ids,
        TARGET_DEG
    ):

        radius = ancestor_radius_bound(jid, gid)

        if radius is None:
            continue

        contribution = abs(math.radians(deg)) * radius

        total += contribution

        contributions.append({
            "joint": name,
            "radius_bound_m": radius,
            "speed_contribution_m_per_alpha": contribution
        })

    assert math.isfinite(total)
    assert total >= 0.0

    return total, contributions


# ============================================================
# 6. Continuous interval certification
#
# Dense grid is uniform and includes both endpoints.
#
# For every alpha in [0,1], nearest grid point is at
# most delta_alpha / 2 away.
#
# Distance between sets is Lipschitz continuous under
# bounded rigid-body point velocities.
#
# certified_lower_bound =
#   sampled_minimum
#   - relative_L * delta_alpha / 2
#   - numerical_allowance
#
# This certifies the modeled geometry only, under the
# specified exact joint-linear trajectory.
# ============================================================

delta_alpha = 1.0 / (SAMPLES - 1)

geom_cache = {}

def get_speed(gid):

    if gid not in geom_cache:
        geom_cache[gid] = geom_lipschitz_m(gid)

    return geom_cache[gid]


results = []

print("\n========== CONTINUOUS CERTIFICATION ==========")

for item in dense["results"]:

    robot_name = item["robot"]
    obstacle_name = item["obstacle"]

    rid = resolve_geom(robot_name)
    oid = resolve_geom(obstacle_name)

    robot_speed, robot_contributions = get_speed(rid)
    obstacle_speed, obstacle_contributions = get_speed(oid)

    # Conservative relative motion bound.
    relative_speed = robot_speed + obstacle_speed

    sampled_minimum_mm = float(
        item["minimum"]["distance_mm"]
    )

    motion_allowance_mm = (
        relative_speed
        * delta_alpha
        * 0.5
        * 1000.0
    )

    certified_lower_bound_mm = (
        sampled_minimum_mm
        - motion_allowance_mm
        - EPSILON_MM
    )

    passed = certified_lower_bound_mm >= THRESHOLD_MM

    record = {
        "robot": robot_name,
        "obstacle": obstacle_name,
        "robot_geom_id": rid,
        "obstacle_geom_id": oid,
        "sampled_minimum_mm": sampled_minimum_mm,
        "sampled_minimum_alpha": item["minimum"]["alpha"],
        "robot_speed_bound_m_per_alpha": robot_speed,
        "obstacle_speed_bound_m_per_alpha": obstacle_speed,
        "relative_speed_bound_m_per_alpha": relative_speed,
        "interval_width_alpha": delta_alpha,
        "motion_allowance_mm": motion_allowance_mm,
        "numerical_allowance_mm": EPSILON_MM,
        "certified_lower_bound_mm": certified_lower_bound_mm,
        "certified": bool(passed),
        "robot_joint_contributions": robot_contributions,
        "obstacle_joint_contributions": obstacle_contributions
    }

    results.append(record)


results.sort(
    key=lambda x: x["certified_lower_bound_mm"]
)

for r in results[:15]:

    print(
        f'{r["robot"]:<25} '
        f'{r["obstacle"]:<27} '
        f'SAMPLED={r["sampled_minimum_mm"]:9.5f}mm '
        f'ALLOWANCE={r["motion_allowance_mm"]:8.5f}mm '
        f'LOWER={r["certified_lower_bound_mm"]:9.5f}mm '
        f'{"PASS" if r["certified"] else "UNVERIFIED"}'
    )


# ============================================================
# 7. Report
# ============================================================

certified = sum(r["certified"] for r in results)
unverified = len(results) - certified

global_lower = results[0]["certified_lower_bound_mm"]

report = {
    "stage": "B386.9.179.10",
    "method": "CONSERVATIVE_KINEMATIC_LIPSCHITZ_BOUND",
    "mujoco_version": mujoco.__version__,
    "scene_sha256": scene_hash,
    "dense_source_sha256": source_hash,
    "dense_source_stage": "B386.9.179.9",
    "path_samples": SAMPLES,
    "intervals": SAMPLES - 1,
    "pair_count": len(results),
    "clearance_threshold_mm": THRESHOLD_MM,
    "numerical_allowance_mm": EPSILON_MM,
    "joint_interpolation": "FIVE_ARM_JOINTS_LINEAR",
    "gripper_joint_mode": "FIXED",
    "gripper_joint_deg": GRIPPER_DEG,
    "target_arm_joint_deg": TARGET_DEG,
    "certified_pairs": certified,
    "unverified_pairs": unverified,
    "global_certified_lower_bound_mm": global_lower,
    "selected_55_pair_continuous_clearance_pass": (
        unverified == 0
    ),
    "all_390_pair_continuous_clearance_verified": False,
    "self_collision_verified": False,
    "grasp_success_verified": False,
    "real_robot_safety_verified": False,
    "original_xml_modified": False,
    "mj_step_executed": False,
    "real_robot_connection": False,
    "torque_enable": False,
    "ppo_training": False,
    "active_scale": 0.0,
    "results": results
}

OUT.write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

assert hashlib.sha256(SCENE.read_bytes()).hexdigest() == EXPECTED_HASH

print("\n========== FINAL VERDICT ==========")

print("MUJOCO:", mujoco.__version__)
print("SCENE_HASH: PASS")
print("PAIR_COUNT:", len(results))
print("INTERVAL_COUNT:", SAMPLES - 1)

print("CERTIFIED_PAIRS:", certified)
print("UNVERIFIED_PAIRS:", unverified)

print(
    "GLOBAL_CERTIFIED_LOWER_BOUND_MM:",
    round(global_lower, 6)
)

print(
    "55_PAIR_CONTINUOUS_CLEARANCE:",
    "PASS" if unverified == 0 else "NOT_YET_VERIFIED"
)

print("ALL_390_PAIR_CONTINUOUS_CLEARANCE: NOT_VERIFIED")
print("SELF_COLLISION_VERIFIED: NO")
print("GRASP_SUCCESS_VERIFIED: NO")

print("\n========== SAFETY ==========")
print("ORIGINAL_XML_MODIFIED: NO")
print("MJ_STEP_EXECUTED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("PPO_TRAINING: NO")
print("ACTIVE_SCALE: 0.0")

print("\nREPORT:", OUT)
print("B386_9_179_10_COMPLETE")
