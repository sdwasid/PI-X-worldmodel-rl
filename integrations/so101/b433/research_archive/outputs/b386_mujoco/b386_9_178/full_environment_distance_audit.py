import json
import math
import hashlib
import mujoco
import numpy as np

from pathlib import Path

BASE = Path("outputs/b386_mujoco")
OUT = BASE / "b386_9_178"
OUT.mkdir(parents=True, exist_ok=True)

SCENE = BASE / "b386_9_84/scene_v15_shifted_wall/scene_b386_act70_visual_v15_shifted_wall.xml"
R151 = BASE / "b386_9_151/pregrasp_backoff_scan.json"
R154 = BASE / "b386_9_154/pregrasp_minimum_clearance.json"
R170 = BASE / "b386_9_170R/corrected_path_fingerprint.json"
R177 = BASE / "b386_9_177/mesh_distance_threshold_sweep.json"

EXPECTED_HASH = "903ed4f6790f89b13e3f127903adfe311fd0a3c33e78c03794eea28c797df772"

SAMPLES = 321
THRESHOLD_M = 0.002
DISTMAX_M = 2.0

JOINT_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

print("========== B386.9.178.2 FULL AUDIT ==========")

# --------------------------------------------------
# 1. SOURCE VALIDATION
# --------------------------------------------------

for p in [SCENE, R151, R154, R170, R177]:
    assert p.is_file(), f"MISSING: {p}"

scene_hash = hashlib.sha256(SCENE.read_bytes()).hexdigest()
assert scene_hash == EXPECTED_HASH

r151 = json.loads(R151.read_text())
r154 = json.loads(R154.read_text())
r170 = json.loads(R170.read_text())
r177 = json.loads(R177.read_text())

assert r170["path_samples"] == SAMPLES
assert r170["fingerprint_match"] is True
assert r170["mismatch_count"] == 0

target_record = next(
    x for x in r151["results"]
    if x["backoff_mm"] == 80
)

assert target_record["ik_within_tolerance"]

target_deg = target_record["joint_angles_deg"]
target_deg.append(r154["gripper_joint_deg"])

assert len(target_deg) == 6

print("SCENE_HASH: PASS")
print("PATH_FINGERPRINT: PASS")
print("TARGET_JOINTS_DEG:", target_deg)

# --------------------------------------------------
# 2. COMPILE ORIGINAL SCENE
# --------------------------------------------------

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

assert mujoco.__version__ == "3.4.0"

def geom_name(gid):
    name = mujoco.mj_id2name(
        model, mujoco.mjtObj.mjOBJ_GEOM, int(gid)
    )
    return name if name else f"geom_{gid}"

# Robot collision geometries: groups 3 and 4.
robot_ids = [
    i for i in range(model.ngeom)
    if int(model.geom_group[i]) in (3, 4)
    and (
        int(model.geom_contype[i]) != 0
        or int(model.geom_conaffinity[i]) != 0
    )
]

# Environment: all collision-enabled world geoms,
# including the unnamed/default floor, plus the target object.
def collision_enabled(gid):
    return (
        int(model.geom_contype[gid]) != 0
        or int(model.geom_conaffinity[gid]) != 0
    )

world_obstacle_ids = [
    i for i in range(model.ngeom)
    if int(model.geom_bodyid[i]) == 0
    and collision_enabled(i)
]

object_ids = [
    i for i in range(model.ngeom)
    if geom_name(i) == "b386_object_geom"
    and collision_enabled(i)
]

obstacle_ids = world_obstacle_ids + object_ids

assert len(world_obstacle_ids) == 12, (
    f"WORLD_OBSTACLE_COUNT_MISMATCH: "
    f"{len(world_obstacle_ids)}"
)

assert len(object_ids) == 1, (
    f"OBJECT_GEOM_COUNT_MISMATCH: {len(object_ids)}"
)

assert geom_name(0) == "floor", "DEFAULT_FLOOR_MISSING"

assert len(robot_ids) == 30, (
    f"ROBOT_GEOM_COUNT_MISMATCH: {len(robot_ids)}"
)

assert len(obstacle_ids) == 13, (
    f"OBSTACLE_GEOM_COUNT_MISMATCH: {len(obstacle_ids)}"
)

assert not set(robot_ids).intersection(obstacle_ids)

print("\n========== GEOMETRY SETS ==========")
print("ROBOT_GEOMS:", len(robot_ids))
print("OBSTACLE_GEOMS:", len(obstacle_ids))
print("PAIRS_PER_STEP:", len(robot_ids) * len(obstacle_ids))
print("TOTAL_EXPECTED:", SAMPLES * len(robot_ids) * len(obstacle_ids))

# --------------------------------------------------
# 3. JOINT CONFIGURATION
# --------------------------------------------------

qpos0 = model.qpos0.copy()

joint_addresses = {}

for name, deg in zip(JOINT_NAMES, target_deg):
    jid = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, name
    )

    assert jid >= 0, f"JOINT_MISSING: {name}"

    qadr = int(model.jnt_qposadr[jid])

    assert abs(float(qpos0[qadr])) < 1e-8, (
        f"NONZERO_INITIAL_JOINT: {name}"
    )

    value = math.radians(float(deg))

    if model.jnt_limited[jid]:
        low, high = model.jnt_range[jid]
        assert low - 1e-8 <= value <= high + 1e-8, (
            f"JOINT_LIMIT_EXCEEDED: {name}"
        )

    joint_addresses[name] = (qadr, value)

print("\nJOINT_CONFIGURATION: PASS")
print("OBJECT_INITIAL_QPOS:", qpos0[-7:].tolist())

# --------------------------------------------------
# 4. B177 CROSS-VALIDATION REFERENCES
# --------------------------------------------------

cross_specs = [
    (160, 52, "b386_visual_bin1_far", 73.84162417410882),
    (240, 52, "b386_visual_bin2_far", 91.09772281504343),
    (320, 52, "b386_table", 85.72986300202882),
]

cross_results = []

# --------------------------------------------------
# 5. FULL DISTANCE AUDIT
# --------------------------------------------------

pair_file = OUT / "all_125190_pair_records.jsonl"
summary_file = OUT / "full_environment_distance_audit.json"

clear_count = 0
too_close_count = 0
unverified_count = 0
capped_count = 0
api_error_count = 0
max_contacts = 0

global_min = float("inf")
global_min_record = None
step_minima = []

geom_names = {
    i: geom_name(i)
    for i in range(model.ngeom)
}

pair_lookup = {
    (a, b): None
    for a in robot_ids
    for b in obstacle_ids
}

cross_id_specs = []

for step, rid, obstacle_name, expected in cross_specs:
    oid = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_GEOM, obstacle_name
    )

    assert rid in robot_ids
    assert oid in obstacle_ids
    cross_id_specs.append((step, rid, oid, expected))

print("\n========== RUNNING 321 × 390 ==========")

with pair_file.open("w") as fp:

    for step in range(SAMPLES):

        alpha = step / (SAMPLES - 1)

        data.qpos[:] = qpos0

        for name, (qadr, target) in joint_addresses.items():
            data.qpos[qadr] = alpha * target

        # Forward kinematics only. Never advance physics.
        mujoco.mj_forward(model, data)

        max_contacts = max(max_contacts, int(data.ncon))

        step_min = float("inf")
        step_min_record = None

        for rid in robot_ids:
            for oid in obstacle_ids:

                record = {
                    "step": step,
                    "alpha": alpha,
                    "robot_geom_id": rid,
                    "robot_geom": geom_names[rid],
                    "obstacle_geom_id": oid,
                    "obstacle_geom": geom_names[oid],
                }

                try:
                    fromto = np.zeros(6, dtype=np.float64)

                    distance_m = float(
                        mujoco.mj_geomDistance(
                            model,
                            data,
                            rid,
                            oid,
                            DISTMAX_M,
                            fromto,
                        )
                    )

                    if not math.isfinite(distance_m):
                        raise ValueError("NON_FINITE_DISTANCE")

                    distance_mm = distance_m * 1000.0

                    capped = distance_m >= DISTMAX_M - 1e-10

                    if capped:
                        capped_count += 1

                    if distance_m < THRESHOLD_M:
                        status = "TOO_CLOSE"
                        too_close_count += 1

                    else:
                        status = "CLEAR"
                        clear_count += 1

                    record.update({
                        "distance_mm": distance_mm,
                        "status": status,
                        "distmax_capped": capped,
                    })

                    if distance_m < step_min:
                        step_min = distance_m
                        step_min_record = record.copy()

                    if distance_m < global_min:
                        global_min = distance_m
                        global_min_record = record.copy()

                    for cs, crid, coid, expected in cross_id_specs:
                        if step == cs and rid == crid and oid == coid:
                            cross_results.append({
                                "step": step,
                                "alpha": alpha,
                                "actual_mm": distance_mm,
                                "expected_mm": expected,
                                "error_mm": abs(distance_mm - expected),
                            })

                except Exception as exc:
                    unverified_count += 1
                    api_error_count += 1

                    record.update({
                        "status": "UNVERIFIED",
                        "error": str(exc),
                    })

                fp.write(json.dumps(record) + "\n")

        step_minima.append({
            "step": step,
            "alpha": alpha,
            "minimum_distance_mm": step_min * 1000.0,
            "minimum_pair": step_min_record,
            "ncon": int(data.ncon),
        })

        if step % 40 == 0 or step == SAMPLES - 1:
            print(
                f"STEP={step:3d} "
                f"ALPHA={alpha:.5f} "
                f"MIN_MM={step_min * 1000:.4f} "
                f"NCON={data.ncon}"
            )

# --------------------------------------------------
# 6. CROSS-VALIDATION
# --------------------------------------------------

cross_pass = len(cross_results) == 3

for item in cross_results:
    item["pass"] = item["error_mm"] <= 0.05
    cross_pass = cross_pass and item["pass"]

# --------------------------------------------------
# 7. FINAL VERDICT
# --------------------------------------------------

expected_pairs = SAMPLES * len(robot_ids) * len(obstacle_ids)

actual_pairs = (
    clear_count + too_close_count + unverified_count
)

assert actual_pairs == expected_pairs

global_pass = (
    clear_count == expected_pairs
    and too_close_count == 0
    and unverified_count == 0
    and cross_pass
)

report = {
    "stage": "B386.9.178.2",
    "mujoco_version": mujoco.__version__,
    "scene_sha256": scene_hash,
    "path_samples": SAMPLES,
    "robot_geom_count": len(robot_ids),
    "obstacle_geom_count": len(obstacle_ids),
    "pairs_per_step": len(robot_ids) * len(obstacle_ids),
    "expected_pair_checks": expected_pairs,
    "actual_pair_checks": actual_pairs,
    "clear_pairs": clear_count,
    "too_close_pairs": too_close_count,
    "unverified_pairs": unverified_count,
    "distmax_capped_pairs": capped_count,
    "api_error_count": api_error_count,
    "clearance_threshold_mm": 2.0,
    "distmax_m": DISTMAX_M,
    "minimum_distance": global_min_record,
    "step_minima": step_minima,
    "b177_cross_validation": cross_results,
    "cross_validation_pass": cross_pass,
    "max_contact_count": max_contacts,
    "discrete_environment_clearance_pass": global_pass,
    "continuous_path_verified": False,
    "self_collision_verified": False,
    "grasp_success_verified": False,
    "original_xml_modified": False,
    "mj_forward_used": True,
    "mj_step_executed": False,
    "real_robot_connection": False,
    "torque_enable": False,
    "ppo_training": False,
    "active_scale": 0.0,
    "full_pair_records": str(pair_file),
}

summary_file.write_text(
    json.dumps(report, indent=2, ensure_ascii=False)
)

print("\n========== CROSS VALIDATION ==========")

for x in cross_results:
    print(x)

print("\n========== FINAL VERDICT ==========")
print("EXPECTED_PAIR_CHECKS:", expected_pairs)
print("ACTUAL_PAIR_CHECKS:", actual_pairs)
print("CLEAR:", clear_count)
print("TOO_CLOSE:", too_close_count)
print("UNVERIFIED:", unverified_count)
print("DISTMAX_CAPPED:", capped_count)
print("API_ERRORS:", api_error_count)
print("GLOBAL_MINIMUM:", global_min_record)
print("B177_CROSS_VALIDATION:", cross_pass)
print("DISCRETE_ENVIRONMENT_CLEARANCE:",
      "PASS" if global_pass else "FAIL")

print("\n========== SAFETY ==========")
print("ORIGINAL_XML_MODIFIED: NO")
print("MJ_FORWARD_USED: YES")
print("MJ_STEP_EXECUTED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("PPO_TRAINING: NO")
print("ACTIVE_SCALE: 0.0")

print("\nREPORT:", summary_file)
print("PAIR_RECORDS:", pair_file)
print("B386_9_178_2_COMPLETE")
