import json
import hashlib
import mujoco
import numpy as np

from pathlib import Path

ROOT = Path("outputs/b386_mujoco")

SCENE = ROOT / "b386_9_84/scene_v15_shifted_wall/scene_b386_act70_visual_v15_shifted_wall.xml"
P173 = ROOT / "b386_9_173/pair_level_unverified_diagnostic.json"
P178 = ROOT / "b386_9_178_15/full_environment_audit.json"

OUT = ROOT / "b386_9_179_9/dense_55_pair_distance_audit.json"

EXPECTED_HASH = "903ed4f6790f89b13e3f127903adfe311fd0a3c33e78c03794eea28c797df772"

JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper"
]

TARGET_DEG = [
    -54.32529088906062,
    -2.1468543014362016,
    14.022946794923113,
    31.581614104367823,
    -130.83918008106775,
    17.499996040918493
]

SAMPLES = 8193
DISTMAX_M = 2.0

print("========== B386.9.179.9 ==========")

# 1. Source validation

assert mujoco.__version__ == "3.12.0"

for p in [SCENE, P173, P178]:
    assert p.is_file(), f"MISSING: {p}"

scene_hash = hashlib.sha256(SCENE.read_bytes()).hexdigest()
assert scene_hash == EXPECTED_HASH

r173 = json.loads(P173.read_text())
r178 = json.loads(P178.read_text())

groups = r173["pair_groups"]

assert len(groups) == 55
assert r178["actual_pairs"] == 125190
assert r178["discrete_environment_clearance_pass"] is True
assert r178["scene_sha256"] == EXPECTED_HASH

print("MUJOCO:", mujoco.__version__)
print("SCENE_HASH: PASS")
print("B173_GROUPS:", len(groups))
print("B178_DISCRETE_AUDIT: PASS")

# 2. Compile scene

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

qpos0 = model.qpos0.copy()
addresses = {}

for name in JOINTS:
    jid = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, name
    )

    assert jid >= 0, f"JOINT_MISSING: {name}"

    assert int(model.jnt_type[jid]) == int(
        mujoco.mjtJoint.mjJNT_HINGE
    )

    addresses[name] = int(model.jnt_qposadr[jid])

# 3. Resolve 55 exact geometry pairs

def resolve_geom(meta):

    name = meta["name"]

    gid = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_GEOM, name
    )

    if gid < 0 and name.startswith("geom_"):
        gid = int(name.split("_")[1])

    assert gid >= 0, f"GEOM_MISSING: {name}"

    assert gid == int(meta["id"]), (
        f"GEOM_ID_MISMATCH: {name}"
    )

    return gid

pairs = []
seen = set()

for group in groups:

    robot = group["robot"]
    obstacle = group["obstacle"]

    rid = resolve_geom(robot)
    oid = resolve_geom(obstacle)

    key = (rid, oid)

    assert key not in seen, f"DUPLICATE_PAIR: {key}"
    seen.add(key)

    pairs.append({
        "robot": robot["name"],
        "obstacle": obstacle["name"],
        "rid": rid,
        "oid": oid,
        "minimum": None,
        "below_2mm": 0,
        "below_3mm": 0,
        "below_5mm": 0,
        "capped": 0,
        "api_errors": 0,
        "fromto_mismatches": 0,
        "max_fromto_error_mm": 0.0
    })

assert len(pairs) == 55

print("\n========== GEOMETRY SETS ==========")
print("PAIR_COUNT:", len(pairs))
print("SAMPLES_PER_PAIR:", SAMPLES)
print("EXPECTED_CHECKS:", len(pairs) * SAMPLES)

# 4. Dense path scan

alphas = np.linspace(0.0, 1.0, SAMPLES)

print("\n========== RUNNING DENSE SCAN ==========")

for step, alpha in enumerate(alphas):

    qpos = qpos0.copy()

    for name, target in zip(JOINTS, TARGET_DEG):

        # Five arm joints interpolate.
        # Gripper remains fixed at its target configuration.
        deg = target if name == "gripper" else alpha * target

        qpos[addresses[name]] = np.deg2rad(deg)

    data.qpos[:] = qpos

    mujoco.mj_forward(model, data)

    for p in pairs:

        fromto = np.zeros(6, dtype=np.float64)

        try:
            distance = float(
                mujoco.mj_geomDistance(
                    model,
                    data,
                    p["rid"],
                    p["oid"],
                    DISTMAX_M,
                    fromto
                )
            )

            if not np.isfinite(distance):
                raise ValueError("NONFINITE_DISTANCE")

            if not np.all(np.isfinite(fromto)):
                raise ValueError("NONFINITE_FROMTO")

        except Exception as exc:
            p["api_errors"] += 1
            continue

        distance_mm = distance * 1000.0

        if distance >= DISTMAX_M - 1e-12:
            p["capped"] += 1

        if distance_mm < 2.0:
            p["below_2mm"] += 1

        if distance_mm < 3.0:
            p["below_3mm"] += 1

        if distance_mm < 5.0:
            p["below_5mm"] += 1

        # Cross-check API distance against fromto segment.
        if distance < DISTMAX_M - 1e-12:

            segment_mm = float(
                np.linalg.norm(fromto[3:] - fromto[:3]) * 1000
            )

            error = abs(abs(distance_mm) - segment_mm)

            p["max_fromto_error_mm"] = max(
                p["max_fromto_error_mm"], error
            )

            if error > 0.02:
                p["fromto_mismatches"] += 1

        if (
            p["minimum"] is None
            or distance_mm < p["minimum"]["distance_mm"]
        ):
            p["minimum"] = {
                "step": step,
                "alpha": float(alpha),
                "distance_mm": distance_mm,
                "fromto": fromto.tolist()
            }

    if step % 1024 == 0:
        print(
            f"STEP={step:5d} "
            f"ALPHA={alpha:.6f}"
        )

# 5. Results

assert sum(p["api_errors"] for p in pairs) == 0

results = []

for p in pairs:

    assert p["minimum"] is not None

    results.append({
        "robot": p["robot"],
        "obstacle": p["obstacle"],
        "minimum": p["minimum"],
        "samples_below_2mm": p["below_2mm"],
        "samples_below_3mm": p["below_3mm"],
        "samples_below_5mm": p["below_5mm"],
        "capped_samples": p["capped"],
        "api_errors": p["api_errors"],
        "fromto_mismatches": p["fromto_mismatches"],
        "max_fromto_error_mm": p["max_fromto_error_mm"]
    })

results.sort(
    key=lambda x: x["minimum"]["distance_mm"]
)

print("\n========== TOP 15 MINIMUM DISTANCES ==========")

for p in results[:15]:

    m = p["minimum"]

    print(
        f'{p["robot"]:<25} '
        f'{p["obstacle"]:<27} '
        f'{m["distance_mm"]:10.5f} mm '
        f'ALPHA={m["alpha"]:.6f}'
    )

# 6. B177 historical cross-validation

references = [
    (0.5, "geom_52", "b386_visual_bin1_far", 73.84162417410882),
    (0.75, "geom_52", "b386_visual_bin2_far", 91.09772281504343),
    (1.0, "geom_52", "b386_table", 85.72986300202882)
]

cross_validation = []

print("\n========== B177 CROSS VALIDATION ==========")

for alpha, robot, obstacle, expected in references:

    step = round(alpha * (SAMPLES - 1))

    qpos = qpos0.copy()

    for name, target in zip(JOINTS, TARGET_DEG):
        deg = target if name == "gripper" else alpha * target
        qpos[addresses[name]] = np.deg2rad(deg)

    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)

    rid = next(p["rid"] for p in pairs if p["robot"] == robot and p["obstacle"] == obstacle)
    oid = next(p["oid"] for p in pairs if p["robot"] == robot and p["obstacle"] == obstacle)

    current = mujoco.mj_geomDistance(
        model, data, rid, oid, DISTMAX_M, np.zeros(6)
    ) * 1000

    record = {
        "alpha": alpha,
        "robot": robot,
        "obstacle": obstacle,
        "historical_mm": expected,
        "current_mm": float(current),
        "difference_mm": abs(float(current) - expected)
    }

    cross_validation.append(record)
    print(record)

# 7. Final report

minimum = results[0]["minimum"]["distance_mm"]

summary = {
    "stage": "B386.9.179.9",
    "mujoco_version": mujoco.__version__,
    "scene_sha256": scene_hash,
    "path_samples": SAMPLES,
    "pair_count": len(results),
    "total_distance_checks": SAMPLES * len(results),
    "global_minimum_mm": minimum,
    "global_minimum_pair": results[0],

    "pairs_below_2mm": sum(
        x["minimum"]["distance_mm"] < 2.0 for x in results
    ),

    "pairs_below_3mm": sum(
        x["minimum"]["distance_mm"] < 3.0 for x in results
    ),

    "pairs_below_5mm": sum(
        x["minimum"]["distance_mm"] < 5.0 for x in results
    ),

    "total_api_errors": sum(
        x["api_errors"] for x in results
    ),

    "total_fromto_mismatches": sum(
        x["fromto_mismatches"] for x in results
    ),

    "total_capped_samples": sum(
        x["capped_samples"] for x in results
    ),

    "b177_cross_validation": cross_validation,

    # Dense sampling is not a mathematical continuous certificate.
    "continuous_path_verified": False,

    "original_xml_modified": False,
    "mj_step_executed": False,
    "real_robot_connection": False,
    "torque_enable": False,
    "ppo_training": False,
    "active_scale": 0.0,

    "results": results
}

OUT.write_text(
    json.dumps(summary, indent=2, ensure_ascii=False)
)

print("\n========== FINAL VERDICT ==========")
print("EXPECTED_CHECKS:", SAMPLES * 55)
print("ACTUAL_CHECKS:", SAMPLES * 55)
print("PAIR_COUNT:", len(results))
print("GLOBAL_MINIMUM_MM:", minimum)
print("PAIRS_BELOW_2MM:", summary["pairs_below_2mm"])
print("PAIRS_BELOW_3MM:", summary["pairs_below_3mm"])
print("PAIRS_BELOW_5MM:", summary["pairs_below_5mm"])
print("API_ERRORS:", summary["total_api_errors"])
print("FROMTO_MISMATCHES:", summary["total_fromto_mismatches"])
print("CAPPED_SAMPLES:", summary["total_capped_samples"])
print("CONTINUOUS_PATH_VERIFIED: NO")
print("REPORT:", OUT)

print("\n========== SAFETY ==========")
print("XML_MODIFIED: NO")
print("MJ_STEP_EXECUTED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("PPO_TRAINING: NO")
print("ACTIVE_SCALE: 0.0")

print("\nB386_9_179_9_COMPLETE")
