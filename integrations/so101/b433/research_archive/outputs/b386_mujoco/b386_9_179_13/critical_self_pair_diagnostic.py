import json
import math
import hashlib
from pathlib import Path

import numpy as np
import mujoco

ROOT = Path("outputs/b386_mujoco")

SCENE = ROOT / (
    "b386_9_84/scene_v15_shifted_wall/"
    "scene_b386_act70_visual_v15_shifted_wall.xml"
)

PREVIOUS = ROOT / (
    "b386_9_179_12/self_collision_discrete_audit.json"
)

OUT = ROOT / (
    "b386_9_179_13/critical_self_pair_diagnostic.json"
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
    "wrist_roll"
]

TARGET_DEG = [
    -54.32529088906062,
    -2.1468543014362016,
    14.022946794923113,
    31.581614104367823,
    -130.83918008106775
]

GRIPPER_DEG = 17.499996040918493

PAIR_NAMES = ("camera_box1", "moving_jaw_box1")

print("========== B386.9.179.13 ==========")

assert mujoco.__version__ == "3.12.0"

assert SCENE.is_file()
assert PREVIOUS.is_file()

scene_hash = hashlib.sha256(
    SCENE.read_bytes()
).hexdigest()

assert scene_hash == EXPECTED_HASH

previous = json.loads(PREVIOUS.read_text())

assert previous["scene_sha256"] == EXPECTED_HASH
assert previous["pairs_below_2mm"] == 1

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

print("MUJOCO:", mujoco.__version__)
print("SCENE_HASH: PASS")

def obj_name(objtype, index):
    return (
        mujoco.mj_id2name(model, objtype, int(index))
        or f"id_{index}"
    )

def body_chain(body_id):
    chain = []
    current = int(body_id)

    while True:
        chain.append({
            "id": current,
            "name": obj_name(
                mujoco.mjtObj.mjOBJ_BODY,
                current
            )
        })

        if current == 0:
            break

        parent = int(model.body_parentid[current])
        assert parent != current

        current = parent

    return chain


# --------------------------------------------------
# 1. Geometry metadata
# --------------------------------------------------

geom_ids = []

geometries = []

print("\n========== GEOMETRY METADATA ==========")

for name in PAIR_NAMES:
    gid = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_GEOM,
        name
    )

    assert gid >= 0, f"GEOM_MISSING: {name}"

    geom_ids.append(gid)

    bid = int(model.geom_bodyid[gid])

    info = {
        "name": name,
        "geom_id": gid,
        "body_id": bid,
        "body_name": obj_name(
            mujoco.mjtObj.mjOBJ_BODY,
            bid
        ),
        "geom_type": int(model.geom_type[gid]),
        "geom_group": int(model.geom_group[gid]),
        "contype": int(model.geom_contype[gid]),
        "conaffinity": int(model.geom_conaffinity[gid]),
        "geom_size": model.geom_size[gid].tolist(),
        "geom_pos": model.geom_pos[gid].tolist(),
        "geom_rbound": float(model.geom_rbound[gid]),
        "body_chain": body_chain(bid)
    }

    geometries.append(info)

    print(json.dumps(
        info,
        indent=2,
        ensure_ascii=False
    ))

a, b = geometries

same_body = a["body_id"] == b["body_id"]

direct_parent_child = (
    int(model.body_parentid[a["body_id"]]) == b["body_id"]
    or
    int(model.body_parentid[b["body_id"]]) == a["body_id"]
)

print("\n========== BODY RELATION ==========")
print("SAME_BODY:", same_body)
print("DIRECT_PARENT_CHILD:", direct_parent_child)

print("BODY_CHAIN_A:",
      " -> ".join(x["name"] for x in a["body_chain"]))

print("BODY_CHAIN_B:",
      " -> ".join(x["name"] for x in b["body_chain"]))


# --------------------------------------------------
# 2. Collision filtering
# --------------------------------------------------

mask_enabled = (
    (a["contype"] & b["conaffinity"]) != 0
    or
    (b["contype"] & a["conaffinity"]) != 0
)

explicit_exclusions = []

if hasattr(model, "nexclude"):
    for i in range(int(model.nexclude)):
        body1 = int(model.exclude_body1[i])
        body2 = int(model.exclude_body2[i])

        if {body1, body2} == {
            a["body_id"], b["body_id"]
        }:
            explicit_exclusions.append(i)

print("\n========== COLLISION CONFIG ==========")
print("COLLISION_MASK_ENABLED:", mask_enabled)
print("EXPLICIT_BODY_EXCLUSIONS:", explicit_exclusions)

# Mask and exclusions are diagnostic information.
# We do not bypass geometric-distance checks.


# --------------------------------------------------
# 3. Joint path setup
# --------------------------------------------------

qpos0 = model.qpos0.copy()

addresses = []

for name in JOINTS:
    jid = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        name
    )

    assert jid >= 0
    assert int(model.jnt_type[jid]) == int(
        mujoco.mjtJoint.mjJNT_HINGE
    )

    addresses.append(int(model.jnt_qposadr[jid]))

gripper_id = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_JOINT,
    "gripper"
)

assert gripper_id >= 0

gripper_address = int(
    model.jnt_qposadr[gripper_id]
)


# --------------------------------------------------
# 4. Critical pair trajectory
# --------------------------------------------------

records = []

for step in range(321):
    alpha = step / 320

    data.qpos[:] = qpos0

    for address, deg in zip(addresses, TARGET_DEG):
        data.qpos[address] = (
            alpha * math.radians(deg)
        )

    data.qpos[gripper_address] = math.radians(
        GRIPPER_DEG
    )

    mujoco.mj_forward(model, data)

    fromto = np.zeros(6, dtype=np.float64)

    distance_m = float(
        mujoco.mj_geomDistance(
            model,
            data,
            geom_ids[0],
            geom_ids[1],
            2.0,
            fromto
        )
    )

    assert math.isfinite(distance_m)
    assert np.all(np.isfinite(fromto))

    distance_mm = distance_m * 1000

    if distance_m < 2.0 - 1e-12:
        segment_mm = float(
            np.linalg.norm(
                fromto[3:] - fromto[:3]
            ) * 1000
        )
        assert abs(
            abs(distance_mm) - segment_mm
        ) < 0.02

    records.append({
        "step": step,
        "alpha": alpha,
        "distance_mm": distance_mm,
        "fromto": fromto.tolist()
    })


minimum = min(records, key=lambda x: x["distance_mm"])
maximum = max(records, key=lambda x: x["distance_mm"])

below_2mm = [
    x for x in records
    if x["distance_mm"] < 2.0
]

print("\n========== CRITICAL PAIR PATH ==========")

print("MINIMUM_MM:", minimum["distance_mm"])
print("MINIMUM_STEP:", minimum["step"])
print("MINIMUM_ALPHA:", minimum["alpha"])

print("MAXIMUM_MM:", maximum["distance_mm"])

print("SAMPLES_BELOW_2MM:", len(below_2mm))

print(
    "FIRST_BELOW_2MM_STEP:",
    below_2mm[0]["step"] if below_2mm else None
)

print(
    "LAST_BELOW_2MM_STEP:",
    below_2mm[-1]["step"] if below_2mm else None
)

print("\n========== SELECTED PATH POINTS ==========")

selected = {0, 40, 80, 120, 160, 200, 229, 240, 280, 320}

for x in records:
    if x["step"] in selected:
        print(
            f'STEP={x["step"]:3d} '
            f'ALPHA={x["alpha"]:.6f} '
            f'DISTANCE={x["distance_mm"]:.6f}mm'
        )


# --------------------------------------------------
# 5. Save report
# --------------------------------------------------

report = {
    "stage": "B386.9.179.13",
    "mujoco_version": mujoco.__version__,
    "scene_sha256": scene_hash,
    "geometries": geometries,
    "same_body": same_body,
    "direct_parent_child": direct_parent_child,
    "collision_mask_enabled": mask_enabled,
    "explicit_body_exclusions": explicit_exclusions,
    "minimum": minimum,
    "maximum": maximum,
    "samples_below_2mm": len(below_2mm),
    "discrete_clearance_pass": len(below_2mm) == 0,
    "continuous_self_collision_verified": False,
    "full_self_collision_verified": False,
    "real_robot_safety_verified": False,
    "original_xml_modified": False,
    "mj_step_executed": False,
    "real_robot_connection": False,
    "torque_enable": False,
    "ppo_training": False,
    "active_scale": 0.0,
    "records": records
}

OUT.write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

assert hashlib.sha256(
    SCENE.read_bytes()
).hexdigest() == EXPECTED_HASH

print("\n========== FINAL VERDICT ==========")

print("CRITICAL_PAIR:", " <-> ".join(PAIR_NAMES))

print("SAME_BODY:", same_body)
print("DIRECT_PARENT_CHILD:", direct_parent_child)
print("COLLISION_MASK_ENABLED:", mask_enabled)

print("MINIMUM_DISTANCE_MM:", minimum["distance_mm"])
print("SAMPLES_BELOW_2MM:", len(below_2mm))

print("SELF_COLLISION_CLEARANCE: NEEDS_REVIEW")
print("FULL_SELF_COLLISION_VERIFIED: NO")
print("REAL_ROBOT_SAFETY_VERIFIED: NO")

print("XML_MODIFIED: NO")
print("MJ_STEP_EXECUTED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("PPO_TRAINING: NO")
print("ACTIVE_SCALE: 0.0")

print("REPORT:", OUT)
print("\nB386_9_179_13_COMPLETE")
