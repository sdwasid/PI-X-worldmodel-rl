import os
import json
import hashlib
from pathlib import Path

import numpy as np
import mujoco

ROOT = Path("outputs/b386_mujoco")
OUT = ROOT / "b386_9_181_11"

SCENE = (
    ROOT / "b386_9_84/scene_v15_shifted_wall"
    / "scene_b386_act70_visual_v15_shifted_wall.xml"
)

EXPECTED = (
    "903ed4f6790f89b13e3f127903adfe311"
    "fd0a3c33e78c03794eea28c797df772"
)

assert os.environ.get("ACTIVE_SCALE") == "0.0"
assert mujoco.__version__ == "3.12.0"
assert hashlib.sha256(SCENE.read_bytes()).hexdigest() == EXPECTED

for key in (
    "SO101_HARDWARE_CONNECT_APPROVED",
    "SO101_HARDWARE_SETUP_APPROVED",
    "SO101_HARDWARE_TORQUE_APPROVED",
    "SO101_HARDWARE_APPROVED",
):
    assert not os.environ.get(key), key

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

assert m.ngeom == 61
assert m.nu == 6

BODY = mujoco.mjtObj.mjOBJ_BODY
GEOM = mujoco.mjtObj.mjOBJ_GEOM
JOINT = mujoco.mjtObj.mjOBJ_JOINT
ACT = mujoco.mjtObj.mjOBJ_ACTUATOR

def get(kind, name):
    value = int(mujoco.mj_name2id(m, kind, name))
    assert value >= 0, name
    return value

def geom_name(i):
    return mujoco.mj_id2name(m, GEOM, int(i)) or ""

obj_body = get(BODY, "b386_object")
obj_geom = get(GEOM, "b386_object_geom")
bin1_floor = get(GEOM, "b386_visual_bin1_floor")
bin2_floor = get(GEOM, "b386_visual_bin2_floor")

# 物体必须是独立的 free joint。
assert m.body_jntnum[obj_body] == 1

free_jid = int(m.body_jntadr[obj_body])

assert m.jnt_type[free_jid] == mujoco.mjtJoint.mjJNT_FREE

free_adr = int(m.jnt_qposadr[free_jid])

joint_names = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)

def classify():
    flags = {
        "bin1_support": False,
        "bin2_support": False,
        "table_support": False,
        "floor_support": False,
        "object_wall": False,
        "fixed_jaw": False,
        "moving_jaw": False,
    }

    names = set()

    for i in range(d.ncon):
        contact = d.contact[i]

        if not np.isfinite(contact.dist):
            raise RuntimeError("NONFINITE_CONTACT")

        # 只统计实际接触或穿透，排除正间隙的近接触。
        if contact.dist > 0:
            continue

        a = int(contact.geom1)
        b = int(contact.geom2)

        if obj_geom not in (a, b):
            continue

        other = b if a == obj_geom else a
        name = geom_name(other)
        names.add(name)

        if other == bin1_floor:
            flags["bin1_support"] = True

        if other == bin2_floor:
            flags["bin2_support"] = True

        if name == "b386_table":
            flags["table_support"] = True

        if name == "floor":
            flags["floor_support"] = True

        if (
            name.startswith("b386_visual_bin")
            and not name.endswith("_floor")
        ):
            flags["object_wall"] = True

        if name.startswith("fixed_jaw_"):
            flags["fixed_jaw"] = True

        if name.startswith("moving_jaw_"):
            flags["moving_jaw"] = True

    flags["dual_contact"] = (
        flags["fixed_jaw"]
        and flags["moving_jaw"]
    )

    return {
        "flags": flags,
        "object_contact_names": sorted(names),
    }

def initialize(xyz):
    mujoco.mj_resetData(m, d)

    # 保持机械臂初始位置，防止控制器自行追踪零位置。
    for name in joint_names:
        jid = get(JOINT, name)
        aid = get(ACT, name)

        qadr = int(m.jnt_qposadr[jid])
        lo, hi = m.actuator_ctrlrange[aid]

        d.ctrl[aid] = np.clip(
            d.qpos[qadr], lo, hi
        )

    # 仅修改本次仿真 Data，不修改模型及 XML。
    d.qpos[free_adr:free_adr + 3] = xyz

    mujoco.mj_forward(m, d)

def run_case(name, xyz):
    initialize(np.asarray(xyz, dtype=float))

    initial_contact = classify()

    seen = {
        key: False
        for key in initial_contact["flags"]
    }

    # 允许物体在仿真中受重力和接触力影响。
    for _ in range(100):
        mujoco.mj_step(m, d)

        if (
            not np.isfinite(d.qpos).all()
            or not np.isfinite(d.qvel).all()
        ):
            raise RuntimeError("NONFINITE_" + name)

        contact = classify()

        for key, value in contact["flags"].items():
            seen[key] |= value

    settled = classify()

    record = {
        "name": name,
        "requested_xyz": list(map(float, xyz)),
        "actual_object_xyz": d.xpos[obj_body].tolist(),
        "initial_contacts": initial_contact,
        "contacts_seen_during_settling": seen,
        "settled_contacts": settled,
        "physics_steps": 100,
    }

    print("\n==========", name, "==========")
    print("REQUESTED_XYZ:", record["requested_xyz"])
    print("ACTUAL_OBJECT_XYZ:", record["actual_object_xyz"])
    print("INITIAL_FLAGS:", initial_contact["flags"])
    print("SEEN_FLAGS:", seen)
    print("SETTLED_FLAGS:", settled["flags"])
    print(
        "OBJECT_CONTACTS:",
        settled["object_contact_names"]
    )

    return record

scenarios = {
    "ORIGINAL_POSITION": [0.2728, 0.1656, 0.053],
    "BIN1_CENTER": [0.32, 0.0, 0.053],
    "BIN2_CENTER": [0.32, 0.19, 0.053],
    "BIN2_AIRBORNE": [0.32, 0.19, 0.18],
}

print("========== B386.9.181.11 ==========")
print("MUJOCO:", mujoco.__version__)
print("SCENE_HASH: PASS")
print("SCENE_GEOMS:", m.ngeom)

records = [
    run_case(name, xyz)
    for name, xyz in scenarios.items()
]

# 初始物体就在 Bin2 的 XY 覆盖范围内。
initial_xy = np.array(scenarios["ORIGINAL_POSITION"][:2])
floor_xy = m.geom_pos[bin2_floor][:2]
floor_half_xy = m.geom_size[bin2_floor][:2]

initial_inside_bin2 = bool(np.all(
    np.abs(initial_xy - floor_xy) <= floor_half_xy
))

assert initial_inside_bin2

# 所有场景必须保持有限的仿真状态。
for record in records:
    assert np.isfinite(
        record["actual_object_xyz"]
    ).all()

report = {
    "stage": "B386.9.181.11",
    "mujoco_version": mujoco.__version__,
    "scene_sha256": EXPECTED,
    "scenario_count": len(records),
    "total_physics_steps": 400,
    "original_object_xy_inside_bin2": initial_inside_bin2,
    "records": records,
    "contact_categories_exercised": sorted({
        key
        for record in records
        for key, value in record[
            "contacts_seen_during_settling"
        ].items()
        if value
    }),
    "all_contact_classes_verified": False,
    "grasp_lift_transport_place_verified": False,
    "full_collision_safety_verified": False,
    "ppo_training_ready": False,
    "original_xml_modified": False,
    "real_robot_connection": False,
    "torque_enable": False,
    "active_scale": 0.0,
}

path = OUT / "contact_scenarios_report.json"

path.write_text(
    json.dumps(
        report,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)

assert hashlib.sha256(
    SCENE.read_bytes()
).hexdigest() == EXPECTED

print("\n========== FINAL VERDICT ==========")
print("SCENE_IDENTITY: PASS")
print("FOUR_DYNAMIC_SCENARIOS: COMPLETE")
print("ORIGINAL_OBJECT_INSIDE_BIN2:", initial_inside_bin2)
print(
    "CONTACT_CATEGORIES_EXERCISED:",
    report["contact_categories_exercised"]
)
print("FULL_TASK_SUCCESS_VERIFIED: NO")
print("PPO_TRAINING_READY: NO")
print("ORIGINAL_XML_MODIFIED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")
print("REPORT:", path)
print("B386_9_181_11_COMPLETE")
