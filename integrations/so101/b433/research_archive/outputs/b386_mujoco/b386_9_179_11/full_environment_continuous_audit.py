import json
import math
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import mujoco


ROOT = Path("outputs/b386_mujoco")

SCENE = (
    ROOT / "b386_9_84/scene_v15_shifted_wall/"
    "scene_b386_act70_visual_v15_shifted_wall.xml"
)

RECORDS = (
    ROOT / "b386_9_178_15/"
    "all_125190_pair_records.jsonl"
)

PREVIOUS = (
    ROOT / "b386_9_179_10/"
    "continuous_clearance_certificate.json"
)

OUT = (
    ROOT / "b386_9_179_11/"
    "full_environment_continuous_audit.json"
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

THRESHOLD_MM = 2.0
EPSILON_MM = 0.02

COARSE_SAMPLES = 321
FINE_SAMPLES = 8193
DISTMAX_M = 2.0


print("========== B386.9.179.11 ==========")

# ------------------------------------------------------------
# 1. Validate environment and previous results
# ------------------------------------------------------------

assert mujoco.__version__ == "3.12.0"

for path in (SCENE, RECORDS, PREVIOUS):
    assert path.is_file(), f"MISSING: {path}"

scene_hash = hashlib.sha256(
    SCENE.read_bytes()
).hexdigest()

assert scene_hash == EXPECTED_HASH

previous = json.loads(PREVIOUS.read_text())

assert previous["scene_sha256"] == scene_hash
assert previous["mujoco_version"] == "3.12.0"
assert previous["certified_pairs"] == 55
assert previous["unverified_pairs"] == 0
assert previous["selected_55_pair_continuous_clearance_pass"] is True

assert previous["clearance_threshold_mm"] == THRESHOLD_MM
assert previous["numerical_allowance_mm"] == EPSILON_MM
assert previous["target_arm_joint_deg"] == TARGET_DEG
assert previous["gripper_joint_deg"] == GRIPPER_DEG

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

assert model.ngeom == 61

qpos0 = model.qpos0.copy()

joint_ids = []
joint_addresses = []

for name, target in zip(JOINTS, TARGET_DEG):
    jid = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        name
    )

    assert jid >= 0, f"JOINT_MISSING: {name}"

    assert int(model.jnt_type[jid]) == int(
        mujoco.mjtJoint.mjJNT_HINGE
    )

    if model.jnt_limited[jid]:
        low, high = model.jnt_range[jid]
        assert low <= 0.0 <= high
        assert low <= math.radians(target) <= high

    joint_ids.append(jid)
    joint_addresses.append(
        int(model.jnt_qposadr[jid])
    )

gripper_id = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_JOINT,
    "gripper"
)

assert gripper_id >= 0

gripper_address = int(
    model.jnt_qposadr[gripper_id]
)

if model.jnt_limited[gripper_id]:
    low, high = model.jnt_range[gripper_id]
    assert low <= math.radians(GRIPPER_DEG) <= high


def geom_name(gid):
    name = mujoco.mj_id2name(
        model,
        mujoco.mjtObj.mjOBJ_GEOM,
        int(gid)
    )
    return name if name else f"geom_{gid}"


geom_ids = {
    geom_name(gid): gid
    for gid in range(model.ngeom)
}

assert len(geom_ids) == model.ngeom

print("MUJOCO:", mujoco.__version__)
print("SCENE_HASH: PASS")
print("PREVIOUS_55_CERTIFICATES: PASS")


# ------------------------------------------------------------
# 2. Reuse 55 previously certified pairs
# ------------------------------------------------------------

certified_55 = {}

for item in previous["results"]:
    key = (item["robot"], item["obstacle"])

    assert key not in certified_55
    assert item["certified"] is True

    assert item["certified_lower_bound_mm"] >= THRESHOLD_MM

    certified_55[key] = item

assert len(certified_55) == 55


# ------------------------------------------------------------
# 3. Recover all 390 pairs from B178.15
# ------------------------------------------------------------

samples = defaultdict(dict)

record_count = 0

with RECORDS.open(encoding="utf-8") as fp:
    for line in fp:
        x = json.loads(line)

        key = (
            x["robot_geom"],
            x["obstacle_geom"]
        )

        assert key[0] in geom_ids
        assert key[1] in geom_ids

        step = int(x["step"])

        assert 0 <= step < COARSE_SAMPLES
        assert step not in samples[key]

        expected_alpha = step / (COARSE_SAMPLES - 1)

        assert abs(
            float(x["alpha"]) - expected_alpha
        ) < 1e-10

        distance = float(x["distance_mm"])
        fromto = float(x["fromto_mm"])

        assert math.isfinite(distance)
        assert math.isfinite(fromto)
        assert x["status"] == "CLEAR"

        # B178.15 was an uncapped distance audit.
        assert abs(distance - fromto) < 0.02

        samples[key][step] = distance

        record_count += 1

assert record_count == 125190
assert len(samples) == 390

for key, values in samples.items():
    assert len(values) == COARSE_SAMPLES
    assert set(values) == set(range(COARSE_SAMPLES))

assert set(certified_55).issubset(samples)

remaining_keys = sorted(
    set(samples) - set(certified_55)
)

assert len(remaining_keys) == 335

print("B178_RECORDS:", record_count)
print("ALL_PAIRS:", len(samples))
print("PREVIOUSLY_CERTIFIED:", len(certified_55))
print("REMAINING_PAIRS:", len(remaining_keys))


# ------------------------------------------------------------
# 4. Conservative kinematic Lipschitz bounds
# ------------------------------------------------------------

assert np.all(np.isfinite(model.geom_rbound))


def ancestor_radius_bound(jid, gid):
    joint_body = int(model.jnt_bodyid[jid])
    geom_body = int(model.geom_bodyid[gid])

    current = geom_body
    downstream = 0.0

    while current != joint_body:
        if current == 0:
            return None

        downstream += float(
            np.linalg.norm(model.body_pos[current])
        )

        parent = int(model.body_parentid[current])
        assert parent != current

        current = parent

    return (
        float(np.linalg.norm(model.jnt_pos[jid]))
        + downstream
        + float(np.linalg.norm(model.geom_pos[gid]))
        + float(model.geom_rbound[gid])
    )


speed_cache = {}


def geom_speed_bound(gid):
    if gid in speed_cache:
        return speed_cache[gid]

    speed = 0.0

    for jid, deg in zip(joint_ids, TARGET_DEG):
        radius = ancestor_radius_bound(jid, gid)

        if radius is not None:
            speed += abs(math.radians(deg)) * radius

    assert math.isfinite(speed)
    assert speed >= 0.0

    speed_cache[gid] = speed
    return speed


def continuous_lower_bound(
    sampled_minimum_mm,
    robot_id,
    obstacle_id,
    sample_count
):
    relative_speed = (
        geom_speed_bound(robot_id)
        + geom_speed_bound(obstacle_id)
    )

    motion_allowance_mm = (
        relative_speed
        * 1000.0
        / (2.0 * (sample_count - 1))
    )

    lower = (
        sampled_minimum_mm
        - motion_allowance_mm
        - EPSILON_MM
    )

    return lower, motion_allowance_mm, relative_speed


# ------------------------------------------------------------
# 5. Initial certification using existing 321 samples
# ------------------------------------------------------------

results_335 = []
needs_refinement = []

for key in remaining_keys:
    robot, obstacle = key

    rid = geom_ids[robot]
    oid = geom_ids[obstacle]

    minimum_mm = min(samples[key].values())

    lower, allowance, speed = continuous_lower_bound(
        minimum_mm,
        rid,
        oid,
        COARSE_SAMPLES
    )

    result = {
        "robot": robot,
        "obstacle": obstacle,
        "robot_geom_id": rid,
        "obstacle_geom_id": oid,
        "sample_count": COARSE_SAMPLES,
        "sampled_minimum_mm": minimum_mm,
        "motion_allowance_mm": allowance,
        "relative_speed_bound_m_per_alpha": speed,
        "numerical_allowance_mm": EPSILON_MM,
        "certified_lower_bound_mm": lower,
        "certified": lower >= THRESHOLD_MM,
        "method": "KINEMATIC_LIPSCHITZ_321"
    }

    results_335.append(result)

    if not result["certified"]:
        needs_refinement.append(result)

coarse_pass = len(results_335) - len(needs_refinement)

print("\n========== INITIAL CONTINUOUS BOUNDS ==========")
print("COARSE_CERTIFIED:", coarse_pass)
print("NEEDS_REFINEMENT:", len(needs_refinement))


# ------------------------------------------------------------
# 6. Fine sampling only for unresolved pairs
# ------------------------------------------------------------

def set_path(alpha):
    data.qpos[:] = qpos0

    for address, target in zip(
        joint_addresses,
        TARGET_DEG
    ):
        data.qpos[address] = (
            alpha * math.radians(target)
        )

    data.qpos[gripper_address] = (
        math.radians(GRIPPER_DEG)
    )

    mujoco.mj_forward(model, data)


if needs_refinement:
    print("\n========== TARGETED REFINEMENT ==========")

    fine_minimum = {
        (r["robot"], r["obstacle"]): float("inf")
        for r in needs_refinement
    }

    for step in range(FINE_SAMPLES):
        alpha = step / (FINE_SAMPLES - 1)

        set_path(alpha)

        for r in needs_refinement:
            key = (r["robot"], r["obstacle"])

            fromto = np.zeros(6, dtype=np.float64)

            distance_m = float(
                mujoco.mj_geomDistance(
                    model,
                    data,
                    r["robot_geom_id"],
                    r["obstacle_geom_id"],
                    DISTMAX_M,
                    fromto
                )
            )

            assert math.isfinite(distance_m)
            assert np.all(np.isfinite(fromto))
            assert distance_m < DISTMAX_M - 1e-10

            segment_mm = float(
                np.linalg.norm(
                    fromto[3:] - fromto[:3]
                ) * 1000.0
            )

            distance_mm = distance_m * 1000.0

            assert abs(
                abs(distance_mm) - segment_mm
            ) < 0.02

            fine_minimum[key] = min(
                fine_minimum[key],
                distance_mm
            )

        if step % 2048 == 0:
            print(
                "REFINE_STEP:",
                step,
                "/",
                FINE_SAMPLES - 1
            )

    for r in needs_refinement:
        key = (r["robot"], r["obstacle"])

        minimum_mm = fine_minimum[key]

        lower, allowance, speed = continuous_lower_bound(
            minimum_mm,
            r["robot_geom_id"],
            r["obstacle_geom_id"],
            FINE_SAMPLES
        )

        r.update({
            "sample_count": FINE_SAMPLES,
            "sampled_minimum_mm": minimum_mm,
            "motion_allowance_mm": allowance,
            "relative_speed_bound_m_per_alpha": speed,
            "certified_lower_bound_mm": lower,
            "certified": lower >= THRESHOLD_MM,
            "method": "KINEMATIC_LIPSCHITZ_8193"
        })


# ------------------------------------------------------------
# 7. Combine all 390 results
# ------------------------------------------------------------

passed_335 = sum(
    r["certified"] for r in results_335
)

unverified_335 = 335 - passed_335

all_lower_bounds = [
    float(r["certified_lower_bound_mm"])
    for r in certified_55.values()
] + [
    float(r["certified_lower_bound_mm"])
    for r in results_335
]

global_lower = min(all_lower_bounds)

all_pass = (
    passed_335 == 335
    and len(certified_55) == 55
    and global_lower >= THRESHOLD_MM
)

results_335.sort(
    key=lambda r: r["certified_lower_bound_mm"]
)

report = {
    "stage": "B386.9.179.11",
    "method": "KINEMATIC_LIPSCHITZ_WITH_TARGETED_REFINEMENT",
    "mujoco_version": mujoco.__version__,
    "scene_sha256": scene_hash,
    "threshold_mm": THRESHOLD_MM,
    "numerical_allowance_mm": EPSILON_MM,
    "total_environment_pairs": 390,
    "previously_certified_pairs": 55,
    "newly_checked_pairs": 335,
    "coarse_certified_pairs": coarse_pass,
    "targeted_refinement_pairs": len(needs_refinement),
    "newly_certified_pairs": passed_335,
    "newly_unverified_pairs": unverified_335,
    "total_certified_pairs": 55 + passed_335,
    "total_unverified_pairs": unverified_335,
    "global_certified_lower_bound_mm": global_lower,
    "all_390_pair_continuous_clearance_verified": all_pass,
    "joint_interpolation": "FIVE_ARM_JOINTS_LINEAR",
    "gripper_joint_mode": "FIXED",
    "gripper_joint_deg": GRIPPER_DEG,
    "target_arm_joint_deg": TARGET_DEG,
    "self_collision_verified": False,
    "grasp_success_verified": False,
    "real_robot_safety_verified": False,
    "original_xml_modified": False,
    "mj_step_executed": False,
    "real_robot_connection": False,
    "torque_enable": False,
    "ppo_training": False,
    "active_scale": 0.0,
    "results_335": results_335
}

OUT.write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

assert hashlib.sha256(
    SCENE.read_bytes()
).hexdigest() == EXPECTED_HASH


# ------------------------------------------------------------
# 8. Final verdict
# ------------------------------------------------------------

print("\n========== FIVE SMALLEST NEW BOUNDS ==========")

for r in results_335[:5]:
    print(
        r["robot"],
        "<->",
        r["obstacle"],
        "LOWER_MM:",
        round(r["certified_lower_bound_mm"], 6),
        "STATUS:",
        "PASS" if r["certified"] else "UNVERIFIED"
    )

print("\n========== FINAL VERDICT ==========")

print("MUJOCO:", mujoco.__version__)
print("SCENE_HASH: PASS")
print("TOTAL_ENVIRONMENT_PAIRS: 390")
print("PREVIOUSLY_CERTIFIED: 55")
print("COARSE_CERTIFIED:", coarse_pass)
print("TARGETED_REFINEMENT_PAIRS:", len(needs_refinement))
print("NEW_CERTIFIED:", passed_335)
print("NEW_UNVERIFIED:", unverified_335)

print("TOTAL_CERTIFIED:", 55 + passed_335)
print("TOTAL_UNVERIFIED:", unverified_335)

print(
    "GLOBAL_CONTINUOUS_LOWER_BOUND_MM:",
    round(global_lower, 6)
)

print(
    "ALL_390_ENVIRONMENT_CLEARANCE:",
    "PASS" if all_pass else "NOT_YET_VERIFIED"
)

print("SELF_COLLISION_VERIFIED: NO")
print("GRASP_SUCCESS_VERIFIED: NO")
print("REAL_ROBOT_SAFETY_VERIFIED: NO")

print("\n========== SAFETY ==========")
print("ORIGINAL_XML_MODIFIED: NO")
print("MJ_STEP_EXECUTED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("PPO_TRAINING: NO")
print("ACTIVE_SCALE: 0.0")

print("\nREPORT:", OUT)
print("B386_9_179_11_COMPLETE")
