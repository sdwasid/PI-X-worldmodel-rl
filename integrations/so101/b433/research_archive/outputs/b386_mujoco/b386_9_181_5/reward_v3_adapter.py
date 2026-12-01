import hashlib
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

import mujoco
import numpy as np


ROOT = Path("outputs/b386_mujoco")
OUT = ROOT / "b386_9_181_5"

SCENE = (
    ROOT
    / "b386_9_84/scene_v15_shifted_wall"
    / "scene_b386_act70_visual_v15_shifted_wall.xml"
)

REWARD_FILE = ROOT / "b386_9_181_3/reward_v3.py"

EXPECTED_HASH = (
    "903ed4f6790f89b13e3f127903adfe311fd0a3c33"
    "e78c03794eea28c797df772"
)

OUT.mkdir(parents=True, exist_ok=True)

print("========== B386.9.181.5 ==========")

assert os.environ.get("ACTIVE_SCALE") == "0.0"

for name in (
    "SO101_HARDWARE_CONNECT_APPROVED",
    "SO101_HARDWARE_SETUP_APPROVED",
    "SO101_HARDWARE_TORQUE_APPROVED",
    "SO101_HARDWARE_APPROVED",
):
    assert not os.environ.get(name), name

assert mujoco.__version__ == "3.12.0"

assert SCENE.is_file()
assert REWARD_FILE.is_file()

scene_hash = hashlib.sha256(
    SCENE.read_bytes()
).hexdigest()

assert scene_hash == EXPECTED_HASH

print("MUJOCO_VERSION:", mujoco.__version__)
print("SCENE_HASH: PASS")

# Import Reward V3 without changing its original source.

spec = importlib.util.spec_from_file_location(
    "b386_reward_v3",
    REWARD_FILE,
)

module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)

RewardV3 = module.SO101RewardV3

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)


def obj_id(kind, name):
    idx = int(mujoco.mj_name2id(model, kind, name))
    if idx < 0:
        raise RuntimeError(f"MISSING_ENTITY: {name}")
    return idx


object_body = obj_id(
    mujoco.mjtObj.mjOBJ_BODY,
    "b386_object",
)

object_geom = obj_id(
    mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom",
)

gripper_site = obj_id(
    mujoco.mjtObj.mjOBJ_SITE,
    "gripperframe",
)

target_site = obj_id(
    mujoco.mjtObj.mjOBJ_SITE,
    "b386_target",
)

object_joints = [
    j
    for j in range(model.njnt)
    if int(model.jnt_bodyid[j]) == object_body
]

assert len(object_joints) == 1

free_joint = object_joints[0]

assert int(model.jnt_type[free_joint]) == int(
    mujoco.mjtJoint.mjJNT_FREE
)

free_qvel = int(model.jnt_dofadr[free_joint])


def geom_name(idx):
    return (
        mujoco.mj_id2name(
            model,
            mujoco.mjtObj.mjOBJ_GEOM,
            int(idx),
        )
        or f"unnamed_geom_{idx}"
    )


fixed_geoms = {
    i
    for i in range(model.ngeom)
    if geom_name(i).startswith("fixed_jaw_")
}

moving_geoms = {
    i
    for i in range(model.ngeom)
    if geom_name(i).startswith("moving_jaw_")
}

support_names = {
    "floor",
    "b386_table",
    "b386_visual_bin1_floor",
    "b386_visual_bin2_floor",
}

support_geoms = {
    i
    for i in range(model.ngeom)
    if geom_name(i) in support_names
}

assert fixed_geoms
assert moving_geoms
assert support_geoms

print("\n========== GEOMETRY GROUPS ==========")
print("FIXED_JAW_GEOMS:", len(fixed_geoms))
print("MOVING_JAW_GEOMS:", len(moving_geoms))
print("SUPPORT_GEOMS:", len(support_geoms))


def read_state():
    """Read simulator state; do not fabricate success signals."""

    obj_xyz = np.asarray(
        data.xpos[object_body], dtype=float
    ).copy()

    grip_xyz = np.asarray(
        data.site_xpos[gripper_site], dtype=float
    ).copy()

    target_xyz = np.asarray(
        data.site_xpos[target_site], dtype=float
    ).copy()

    # MuJoCo free-joint linear generalized velocity.
    # At this static reset configuration qvel is zero.
    linear_velocity = np.asarray(
        data.qvel[free_qvel:free_qvel + 3],
        dtype=float,
    ).copy()

    speed = float(np.linalg.norm(linear_velocity))

    for value in (obj_xyz, grip_xyz, target_xyz):
        assert value.shape == (3,)
        assert np.isfinite(value).all()

    assert math.isfinite(speed)

    fixed_contact = False
    moving_contact = False
    object_supported = False

    object_contacts = []

    for i in range(data.ncon):
        contact = data.contact[i]

        g1 = int(contact.geom1)
        g2 = int(contact.geom2)

        if not math.isfinite(float(contact.dist)):
            raise RuntimeError("NONFINITE_CONTACT_DISTANCE")

        if object_geom not in (g1, g2):
            continue

        other = g2 if g1 == object_geom else g1

        # Nonpenetrating contacts may have a positive
        # geometric margin. Require dist <= 0 here.
        if float(contact.dist) > 0:
            continue

        if other in fixed_geoms:
            fixed_contact = True

        if other in moving_geoms:
            moving_contact = True

        if other in support_geoms:
            object_supported = True

        object_contacts.append({
            "other_geom": geom_name(other),
            "distance_mm": float(contact.dist) * 1000,
        })

    return {
        "object_xyz": obj_xyz.tolist(),
        "gripper_xyz": grip_xyz.tolist(),
        "target_xyz": target_xyz.tolist(),
        "object_speed_mps": speed,
        "fixed_contact": fixed_contact,
        "moving_contact": moving_contact,
        "dual_contact": fixed_contact and moving_contact,
        "object_supported": object_supported,
        "object_contacts": object_contacts,
        "all_model_contacts": int(data.ncon),
    }


print("\n========== STATIC MUJOCO STATE ==========")

mujoco.mj_resetData(model, data)
mujoco.mj_forward(model, data)

state = read_state()

for key, value in state.items():
    print(key.upper(), ":", value)

reward = RewardV3(
    initial_xyz=state["object_xyz"],
    target_xyz=state["target_xyz"],
)

# No action was applied.
residual_action = [0.0] * 6

# Fail closed:
# - Collision audit remains incomplete.
# - Gripper release is not established.
# - These values must not be represented as verified safe.
collision = None
gripper_released = False

result = reward.step(
    object_xyz=state["object_xyz"],
    gripper_xyz=state["gripper_xyz"],
    dual_contact=state["dual_contact"],
    object_supported=state["object_supported"],
    object_speed_mps=state["object_speed_mps"],
    collision=collision,
    residual_action=residual_action,
    gripper_released=gripper_released,
)

assert result["success"] is False
assert result["done"] is False
assert result["complete_reward_available"] is False
assert result["components"]["collision"] is None

print("\n========== REWARD V3 ==========")

for key, value in result["components"].items():
    print(key.upper(), ":", value)

print("KNOWN_REWARD:", result["known_reward"])
print("SUCCESS:", result["success"])
print(
    "COMPLETE_REWARD_AVAILABLE:",
    result["complete_reward_available"],
)

# Ensure the source scene was not modified.
assert hashlib.sha256(
    SCENE.read_bytes()
).hexdigest() == EXPECTED_HASH

report = {
    "stage": "B386.9.181.5",
    "mujoco_version": mujoco.__version__,
    "scene_sha256": scene_hash,
    "state": state,
    "reward_result": result,
    "collision_status": "UNKNOWN",
    "gripper_release_verified": False,
    "adapter_static_test": "PASS",
    "dynamic_simulation_test": "NOT_RUN",
    "full_self_collision": "BLOCKED",
    "physical_success_verified": False,
    "ppo_training_ready": False,
    "mj_step_executed": False,
    "real_robot_connection": False,
    "active_scale": 0.0,
}

dest = OUT / "reward_v3_adapter_static_report.json"

dest.write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8",
)

print("\n========== FINAL VERDICT ==========")
print("MODEL_STATE_READ: PASS")
print("CONTACT_CLASSIFICATION: PASS_STATIC_INTERFACE")
print("OBJECT_VELOCITY_READ: PASS")
print("REWARD_V3_CALL: PASS")
print("DYNAMIC_SIMULATION: NOT_TESTED")
print("COMPLETE_REWARD: UNAVAILABLE")
print("SUCCESS_VERIFIED: NO")
print("PPO_TRAINING_READY: NO")
print("ORIGINAL_XML_MODIFIED: NO")
print("MJ_STEP_EXECUTED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")
print("REPORT:", dest)
print("B386_9_181_5_COMPLETE")
