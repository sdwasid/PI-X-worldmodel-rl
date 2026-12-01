import os
import sys
import json
import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import mujoco

ROOT = Path("outputs/b386_mujoco")
OUT = ROOT / "b386_9_181_10"

SCENE = (
    ROOT / "b386_9_84/scene_v15_shifted_wall"
    / "scene_b386_act70_visual_v15_shifted_wall.xml"
)

SAFE_REWARD = ROOT / "b386_9_181_9/reward_v3_safe.py"

EXPECTED_HASH = (
    "903ed4f6790f89b13e3f127903adfe311"
    "fd0a3c33e78c03794eea28c797df772"
)

assert os.getenv("ACTIVE_SCALE") == "0.0"
assert mujoco.__version__ == "3.12.0"
assert hashlib.sha256(SCENE.read_bytes()).hexdigest() == EXPECTED_HASH

for key in (
    "SO101_HARDWARE_CONNECT_APPROVED",
    "SO101_HARDWARE_SETUP_APPROVED",
    "SO101_HARDWARE_TORQUE_APPROVED",
    "SO101_HARDWARE_APPROVED",
):
    assert not os.getenv(key), key

spec = importlib.util.spec_from_file_location(
    "reward_v3_safe_b18110", SAFE_REWARD
)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)

RewardV3 = module.SO101RewardV3

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

assert model.ngeom == 61
assert model.nu == 6

BODY = mujoco.mjtObj.mjOBJ_BODY
GEOM = mujoco.mjtObj.mjOBJ_GEOM
SITE = mujoco.mjtObj.mjOBJ_SITE
JOINT = mujoco.mjtObj.mjOBJ_JOINT
ACT = mujoco.mjtObj.mjOBJ_ACTUATOR

def get(kind, name):
    result = mujoco.mj_name2id(model, kind, name)
    if result < 0:
        raise RuntimeError("MISSING_MODEL_NAME: " + name)
    return int(result)

def geom_name(i):
    return mujoco.mj_id2name(model, GEOM, int(i)) or ""

object_body = get(BODY, "b386_object")
object_geom = get(GEOM, "b386_object_geom")
bin2_floor = get(GEOM, "b386_visual_bin2_floor")
bin1_floor = get(GEOM, "b386_visual_bin1_floor")
gripper_site = get(SITE, "gripperframe")
target_site = get(SITE, "b386_target")

fixed_jaw = {
    i for i in range(model.ngeom)
    if geom_name(i).startswith("fixed_jaw_")
}

moving_jaw = {
    i for i in range(model.ngeom)
    if geom_name(i).startswith("moving_jaw_")
}

assert fixed_jaw and moving_jaw

def classify_contacts():
    flags = {
        "bin2_support": False,
        "bin1_support": False,
        "table_support": False,
        "floor_support": False,
        "fixed_jaw_contact": False,
        "moving_jaw_contact": False,
        "object_wall": False,
        "robot_bin": False,
    }

    object_contacts = set()
    all_contacts = 0

    for i in range(data.ncon):
        c = data.contact[i]

        if not np.isfinite(c.dist):
            raise RuntimeError("NONFINITE_CONTACT_DISTANCE")

        if c.dist > 0:
            continue

        all_contacts += 1
        a = int(c.geom1)
        b = int(c.geom2)

        na = geom_name(a)
        nb = geom_name(b)

        if object_geom in (a, b):
            other = b if a == object_geom else a
            other_name = geom_name(other)
            object_contacts.add(other_name)

            if other == bin2_floor:
                flags["bin2_support"] = True
            elif other == bin1_floor:
                flags["bin1_support"] = True
            elif other_name == "b386_table":
                flags["table_support"] = True
            elif other_name == "floor":
                flags["floor_support"] = True

            if other in fixed_jaw:
                flags["fixed_jaw_contact"] = True

            if other in moving_jaw:
                flags["moving_jaw_contact"] = True

            if (
                other_name.startswith("b386_visual_bin")
                and not other_name.endswith("_floor")
            ):
                flags["object_wall"] = True

        bin_geoms = [
            x for x in (a, b)
            if geom_name(x).startswith("b386_visual_bin")
        ]

        if bin_geoms:
            for bin_geom in bin_geoms:
                other = b if bin_geom == a else a

                if other == object_geom:
                    continue

                # World-to-world contacts are not robot-bin collisions.
                body_id = int(model.geom_bodyid[other])

                if body_id != 0:
                    flags["robot_bin"] = True

    flags["dual_contact"] = (
        flags["fixed_jaw_contact"]
        and flags["moving_jaw_contact"]
    )

    flags["object_contacts"] = sorted(object_contacts)
    flags["penetrating_contact_count"] = all_contacts

    return flags

def object_speed():
    velocity = np.zeros(6)

    mujoco.mj_objectVelocity(
        model, data, BODY, object_body, velocity, 0
    )

    speed = float(np.linalg.norm(velocity[3:]))
    assert np.isfinite(speed)
    return speed

def state():
    obj = data.xpos[object_body].copy()
    tip = data.site_xpos[gripper_site].copy()

    assert np.isfinite(obj).all()
    assert np.isfinite(tip).all()

    return obj, tip

# Initialize only the simulation position controllers.
mujoco.mj_resetData(model, data)

joint_names = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)

for name in joint_names:
    jid = get(JOINT, name)
    aid = get(ACT, name)
    qadr = int(model.jnt_qposadr[jid])
    low, high = model.actuator_ctrlrange[aid]

    data.ctrl[aid] = np.clip(
        data.qpos[qadr], low, high
    )

mujoco.mj_forward(model, data)

marker = data.site_xpos[target_site].copy()

# Target contract: upright object resting on Bin2 floor.
object_rotation = data.geom_xmat[
    object_geom
].reshape(3, 3)

floor_rotation = data.geom_xmat[
    bin2_floor
].reshape(3, 3)

object_half_z = float(np.sum(
    np.abs(object_rotation[2, :])
    * model.geom_size[object_geom]
))

floor_half_z = float(np.sum(
    np.abs(floor_rotation[2, :])
    * model.geom_size[bin2_floor]
))

floor_top = (
    float(data.geom_xpos[bin2_floor][2])
    + floor_half_z
)

target_center = np.array([
    marker[0],
    marker[1],
    floor_top + object_half_z,
])

assert abs(target_center[2] - 0.0525) < 1e-8

# Settle the object without commanding robot movement.
for _ in range(100):
    mujoco.mj_step(model, data)

    if (
        not np.isfinite(data.qpos).all()
        or not np.isfinite(data.qvel).all()
    ):
        raise RuntimeError("NONFINITE_SETTLING_STATE")

initial_obj, initial_tip = state()
reward = RewardV3(initial_obj, target_center)

print("========== B386.9.181.10 ==========")
print("MUJOCO:", mujoco.__version__)
print("SCENE_HASH: PASS")
print("GEOMS:", model.ngeom)
print("TARGET_CENTER:", target_center.tolist())
print("INITIAL_OBJECT:", initial_obj.tolist())

records = []
counts = {
    "bin2_support": 0,
    "bin1_support": 0,
    "object_wall": 0,
    "robot_bin": 0,
    "dual_contact": 0,
}

for step in range(1, 11):
    contact_flags_seen = {
        key: False for key in counts
    }

    # 10 actual physics steps per decision.
    for _ in range(10):
        mujoco.mj_step(model, data)

        if (
            not np.isfinite(data.qpos).all()
            or not np.isfinite(data.qvel).all()
        ):
            raise RuntimeError(
                f"NONFINITE_PHYSICS_STEP_{step}"
            )

        step_flags = classify_contacts()

        for key in counts:
            contact_flags_seen[key] |= bool(
                step_flags[key]
            )

    obj, tip = state()
    contacts = classify_contacts()

    for key in counts:
        if contact_flags_seen[key]:
            counts[key] += 1

    observed_forbidden_collision = bool(
        contact_flags_seen["object_wall"]
        or contact_flags_seen["robot_bin"]
    )

    # Incomplete full self-collision acceptance:
    # False is NOT permitted as a verified safety claim.
    collision = (
        True if observed_forbidden_collision else None
    )

    # Release cannot be verified from absent contacts alone.
    gripper_released = False

    result = reward.step(
        object_xyz=obj,
        gripper_xyz=tip,
        dual_contact=contacts["dual_contact"],
        object_supported=contacts["bin2_support"],
        object_speed_mps=object_speed(),
        collision=collision,
        residual_action=np.zeros(6),
        gripper_released=gripper_released,
    )

    assert np.isfinite(result["known_reward"])
    assert not result["success"]

    if collision is None:
        assert not result["complete_reward_available"]

    row = {
        "decision_step": step,
        "time_s": float(data.time),
        "object_xyz": obj.tolist(),
        "gripper_xyz": tip.tolist(),
        "object_speed_mps": object_speed(),
        "contacts": contacts,
        "contact_flags_seen_in_interval": contact_flags_seen,
        "collision_status": (
            "DETECTED"
            if collision is True else "UNKNOWN"
        ),
        "gripper_release_verified": False,
        "reward_v3": result,
    }

    records.append(row)

    print(
        f"STEP={step:02d}",
        f"BIN2={contacts['bin2_support']}",
        f"BIN1={contacts['bin1_support']}",
        f"TABLE={contacts['table_support']}",
        f"WALL={contact_flags_seen['object_wall']}",
        f"ROBOT_BIN={contact_flags_seen['robot_bin']}",
        f"DUAL={contacts['dual_contact']}",
        f"V3={result['known_reward']:+.6f}",
        f"SUCCESS={result['success']}"
    )

report = {
    "stage": "B386.9.181.10",
    "mujoco_version": mujoco.__version__,
    "scene_sha256": EXPECTED_HASH,
    "reward_version": "V3_SAFE",
    "model_geom_count": model.ngeom,
    "target_center_xyz": target_center.tolist(),
    "initial_object_xyz": initial_obj.tolist(),
    "physics_steps": 200,
    "action": "ZERO",
    "contact_interval_counts": counts,
    "records": records,
    "reward_total_known": float(sum(
        x["reward_v3"]["known_reward"]
        for x in records
    )),
    "full_collision_safety_verified": False,
    "gripper_release_verified": False,
    "physical_task_success_verified": False,
    "ppo_training_ready": False,
    "original_scene_modified": False,
    "original_reward_modified": False,
    "real_robot_connection": False,
    "torque_enable": False,
    "active_scale": 0.0,
}

path = OUT / "contact_reward_adapter_report.json"

path.write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

assert hashlib.sha256(
    SCENE.read_bytes()
).hexdigest() == EXPECTED_HASH

print("\n========== FINAL VERDICT ==========")
print("MUJOCO_CONTACT_ADAPTER: PASS")
print("BIN2_SUPPORT_DETECTION: IMPLEMENTED")
print("BIN1_SUPPORT_SEPARATION: IMPLEMENTED")
print("OBJECT_WALL_DETECTION: IMPLEMENTED")
print("ROBOT_BIN_DETECTION: IMPLEMENTED")
print("DUAL_CONTACT_DETECTION: IMPLEMENTED")
print("DYNAMIC_REWARD_V3_SAFE: PASS")
print("CONTACT_INTERVAL_COUNTS:", counts)
print("REWARD_TOTAL_KNOWN:", report["reward_total_known"])
print("FULL_COLLISION_SAFETY_VERIFIED: NO")
print("PHYSICAL_TASK_SUCCESS_VERIFIED: NO")
print("PPO_TRAINING_READY: NO")
print("ORIGINAL_XML_MODIFIED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")
print("REPORT:", path)
print("B386_9_181_10_COMPLETE")
