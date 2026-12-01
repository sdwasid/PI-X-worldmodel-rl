import os
import sys
import json
import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import mujoco

ROOT = Path("outputs/b386_mujoco")
OUT = ROOT / "b386_9_181_12"

SCENE = (
    ROOT / "b386_9_84/scene_v15_shifted_wall"
    / "scene_b386_act70_visual_v15_shifted_wall.xml"
)

REWARD_PATH = ROOT / "b386_9_181_9/reward_v3_safe.py"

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
    "reward_v3_safe_b18112",
    REWARD_PATH
)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)

RewardV3 = mod.SO101RewardV3

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

assert m.ngeom == 61
assert m.nu == 6

BODY = mujoco.mjtObj.mjOBJ_BODY
GEOM = mujoco.mjtObj.mjOBJ_GEOM
SITE = mujoco.mjtObj.mjOBJ_SITE
JOINT = mujoco.mjtObj.mjOBJ_JOINT
ACT = mujoco.mjtObj.mjOBJ_ACTUATOR

def idx(kind, name):
    value = int(mujoco.mj_name2id(m, kind, name))
    assert value >= 0, name
    return value

obj_body = idx(BODY, "b386_object")
obj_geom = idx(GEOM, "b386_object_geom")

bin1 = idx(GEOM, "b386_visual_bin1_floor")
bin2 = idx(GEOM, "b386_visual_bin2_floor")

target_site = idx(SITE, "b386_target")
gripper_site = idx(SITE, "gripperframe")

jid = int(m.body_jntadr[obj_body])
assert m.body_jntnum[obj_body] == 1
assert m.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE

qadr = int(m.jnt_qposadr[jid])
vadr = int(m.jnt_dofadr[jid])

mujoco.mj_resetData(m, d)

# 保持机械臂初始关节位置。
names = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)

for name in names:
    j = idx(JOINT, name)
    a = idx(ACT, name)

    lo, hi = m.actuator_ctrlrange[a]

    d.ctrl[a] = np.clip(
        d.qpos[int(m.jnt_qposadr[j])],
        lo,
        hi,
    )

mujoco.mj_forward(m, d)

# 根据 Bin1 地板和物体姿态计算初始位置。
floor_rot = d.geom_xmat[bin1].reshape(3, 3)
obj_rot = d.geom_xmat[obj_geom].reshape(3, 3)

floor_half_z = float(
    np.sum(np.abs(floor_rot[2]) * m.geom_size[bin1])
)

obj_half_z = float(
    np.sum(np.abs(obj_rot[2]) * m.geom_size[obj_geom])
)

bin1_floor_top = (
    float(d.geom_xpos[bin1][2]) + floor_half_z
)

source_xyz = np.array([
    0.32,
    0.0,
    bin1_floor_top + obj_half_z + 0.0005,
])

target_marker = d.site_xpos[target_site].copy()

target_xyz = np.array([
    target_marker[0],
    target_marker[1],
    0.0525,
])

# 只修改 MuJoCo Data，XML 不变。
d.qpos[qadr:qadr+3] = source_xyz
d.qpos[qadr+3:qadr+7] = [1.0, 0.0, 0.0, 0.0]
d.qvel[vadr:vadr+6] = 0.0

mujoco.mj_forward(m, d)

# 让物体稳定到 Bin1 底部。
for _ in range(100):
    mujoco.mj_step(m, d)

    assert np.isfinite(d.qpos).all()
    assert np.isfinite(d.qvel).all()

initial_obj = d.xpos[obj_body].copy()
initial_grip = d.site_xpos[gripper_site].copy()

def detect_support():
    flags = {
        "bin1": False,
        "bin2": False,
        "table": False,
        "floor": False,
    }

    for i in range(d.ncon):
        c = d.contact[i]

        if c.dist > 0:
            continue

        a, b = int(c.geom1), int(c.geom2)

        if obj_geom not in (a, b):
            continue

        other = b if a == obj_geom else a

        if other == bin1:
            flags["bin1"] = True

        if other == bin2:
            flags["bin2"] = True

        name = mujoco.mj_id2name(m, GEOM, other) or ""

        if name == "b386_table":
            flags["table"] = True

        if name == "floor":
            flags["floor"] = True

    return flags

support = detect_support()

source_distance = float(np.linalg.norm(
    initial_obj[:2] - target_xyz[:2]
))

assert support["bin1"]
assert not support["bin2"]
assert source_distance > 0.10

reward = RewardV3(initial_obj, target_xyz)

records = []

for step in range(1, 11):
    for _ in range(10):
        mujoco.mj_step(m, d)

        assert np.isfinite(d.qpos).all()
        assert np.isfinite(d.qvel).all()

    obj = d.xpos[obj_body].copy()
    grip = d.site_xpos[gripper_site].copy()
    current_support = detect_support()

    velocity = np.zeros(6)
    mujoco.mj_objectVelocity(
        m, d, BODY, obj_body, velocity, 0
    )

    speed = float(np.linalg.norm(velocity[3:]))

    # 未完成整体自碰撞审计，不能宣称 collision=False。
    result = reward.step(
        object_xyz=obj,
        gripper_xyz=grip,
        dual_contact=False,
        object_supported=current_support["bin2"],
        object_speed_mps=speed,
        collision=None,
        residual_action=np.zeros(6),
        gripper_released=False,
    )

    assert not result["success"]
    assert not result["inside_target"]
    assert not result["complete_reward_available"]
    assert abs(result["known_reward"]) < 1e-4

    records.append({
        "step": step,
        "object_xyz": obj.tolist(),
        "support": current_support,
        "speed_mps": speed,
        "reward_v3": result,
    })

print("========== B386.9.181.12 ==========")
print("MUJOCO:", mujoco.__version__)
print("SCENE_HASH: PASS")
print("SOURCE_XYZ:", source_xyz.tolist())
print("SETTLED_OBJECT_XYZ:", initial_obj.tolist())
print("TARGET_XYZ:", target_xyz.tolist())
print("SOURCE_TARGET_DISTANCE_MM:", source_distance * 1000)
print("INITIAL_SUPPORT:", support)

report = {
    "stage": "B386.9.181.12",
    "scene_sha256": EXPECTED_HASH,
    "mujoco_version": mujoco.__version__,
    "task": "Bin1_to_Bin2",
    "source_xyz": source_xyz.tolist(),
    "settled_initial_object_xyz": initial_obj.tolist(),
    "target_xyz": target_xyz.tolist(),
    "initial_support": support,
    "source_target_distance_mm": source_distance * 1000,
    "records": records,
    "reward_total_known": sum(
        row["reward_v3"]["known_reward"]
        for row in records
    ),
    "physics_steps": 200,
    "real_contact_support_verified": True,
    "dynamic_pick_place_verified": False,
    "collision_safety_verified": False,
    "ppo_training_ready": False,
    "original_xml_modified": False,
    "active_scale": 0.0,
}

path = OUT / "task_initialization_report.json"

path.write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

assert hashlib.sha256(
    SCENE.read_bytes()
).hexdigest() == EXPECTED_HASH

print("\n========== FINAL VERDICT ==========")
print("BIN1_SOURCE_SUPPORT: PASS")
print("BIN2_INITIAL_SUPPORT: FALSE")
print("SOURCE_TARGET_DISTANCE_MM:", round(source_distance * 1000, 3))
print("REWARD_V3_ZERO_ACTION_BASELINE: PASS")
print("ORIGINAL_XML_MODIFIED: NO")
print("DYNAMIC_PICK_PLACE_VERIFIED: NO")
print("PPO_TRAINING_READY: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")
print("REPORT:", path)
print("B386_9_181_12_COMPLETE")
