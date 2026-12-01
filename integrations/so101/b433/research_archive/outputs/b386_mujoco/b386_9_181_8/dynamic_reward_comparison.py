import os
import sys
import json
import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import mujoco

ROOT = Path("outputs/b386_mujoco")
OUT = ROOT / "b386_9_181_8"
SCENE = (
    ROOT / "b386_9_84/scene_v15_shifted_wall"
    / "scene_b386_act70_visual_v15_shifted_wall.xml"
)

EXPECTED = (
    "903ed4f6790f89b13e3f127903adfe311"
    "fd0a3c33e78c03794eea28c797df772"
)

assert os.getenv("ACTIVE_SCALE") == "0.0"
assert mujoco.__version__ == "3.12.0"

for key in (
    "SO101_HARDWARE_CONNECT_APPROVED",
    "SO101_HARDWARE_SETUP_APPROVED",
    "SO101_HARDWARE_TORQUE_APPROVED",
    "SO101_HARDWARE_APPROVED",
):
    assert not os.getenv(key), key

assert hashlib.sha256(SCENE.read_bytes()).hexdigest() == EXPECTED

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

V2 = load(
    "reward_v2_b181",
    ROOT / "b386_9_94/reward_v2.py"
).SO101RewardV2

V3 = load(
    "reward_v3_b181",
    ROOT / "b386_9_181_3/reward_v3.py"
).SO101RewardV3

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

def get(kind, name):
    idx = int(mujoco.mj_name2id(m, kind, name))
    assert idx >= 0, name
    return idx

BODY = mujoco.mjtObj.mjOBJ_BODY
GEOM = mujoco.mjtObj.mjOBJ_GEOM
SITE = mujoco.mjtObj.mjOBJ_SITE
JOINT = mujoco.mjtObj.mjOBJ_JOINT
ACT = mujoco.mjtObj.mjOBJ_ACTUATOR

oid = get(BODY, "b386_object")
ogid = get(GEOM, "b386_object_geom")
floor = get(GEOM, "b386_visual_bin2_floor")
target_sid = get(SITE, "b386_target")
grip_sid = get(SITE, "gripperframe")

def gname(i):
    return mujoco.mj_id2name(m, GEOM, int(i)) or ""

fixed = {
    i for i in range(m.ngeom)
    if gname(i).startswith("fixed_jaw_")
}
moving = {
    i for i in range(m.ngeom)
    if gname(i).startswith("moving_jaw_")
}

assert fixed and moving

# Robot actuators hold the initial joint positions.
joint_names = (
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper"
)

mujoco.mj_resetData(m, d)

for name in joint_names:
    jid = get(JOINT, name)
    aid = get(ACT, name)
    adr = int(m.jnt_qposadr[jid])
    q = float(d.qpos[adr])
    lo, hi = m.actuator_ctrlrange[aid]
    d.ctrl[aid] = np.clip(q, lo, hi)

mujoco.mj_forward(m, d)

# Target marker Z is not the resting object center height.
marker = d.site_xpos[target_sid].copy()
floor_rot = d.geom_xmat[floor].reshape(3, 3).copy()
obj_rot = d.geom_xmat[ogid].reshape(3, 3).copy()

floor_half_z = float(
    np.sum(np.abs(floor_rot[2, :]) * m.geom_size[floor])
)
obj_half_z = float(
    np.sum(np.abs(obj_rot[2, :]) * m.geom_size[ogid])
)

floor_top = float(d.geom_xpos[floor][2] + floor_half_z)

target_center = np.array([
    marker[0],
    marker[1],
    floor_top + obj_half_z
], dtype=float)

assert abs(target_center[2] - 0.0525) < 1e-8

def read_state():
    obj = d.xpos[oid].copy()
    grip = d.site_xpos[grip_sid].copy()

    velocity = np.zeros(6)
    mujoco.mj_objectVelocity(
        m, d, BODY, oid, velocity, 0
    )
    speed = float(np.linalg.norm(velocity[3:]))

    fc = mc = support = False
    contact_names = set()

    for i in range(d.ncon):
        c = d.contact[i]
        assert np.isfinite(c.dist)

        if c.dist > 0:
            continue

        a, b = int(c.geom1), int(c.geom2)

        if ogid not in (a, b):
            continue

        other = b if a == ogid else a
        contact_names.add(gname(other))

        if other in fixed:
            fc = True
        if other in moving:
            mc = True
        if other == floor:
            support = True

    assert np.isfinite(obj).all()
    assert np.isfinite(grip).all()
    assert np.isfinite(speed)

    return {
        "object_xyz": obj.tolist(),
        "gripper_xyz": grip.tolist(),
        "object_speed_mps": speed,
        "fixed_contact": bool(fc),
        "moving_contact": bool(mc),
        "dual_contact": bool(fc and mc),
        "bin2_support": bool(support),
        "object_contact_names": sorted(contact_names),
        "total_contacts": int(d.ncon),
    }

print("========== B386.9.181.8 ==========")
print("MUJOCO_VERSION:", mujoco.__version__)
print("SCENE_HASH: PASS")
print("GEOMS:", m.ngeom)
print("MARKER_XYZ:", marker.tolist())
print("PHYSICAL_TARGET_CENTER:", target_center.tolist())

# Baseline: let the object settle in the certified scene.
# This is MuJoCo-only physics, not real-robot actuation.
for _ in range(100):
    mujoco.mj_step(m, d)

    if (
        not np.isfinite(d.qpos).all()
        or not np.isfinite(d.qvel).all()
    ):
        raise RuntimeError("NONFINITE_SIMULATION_BASELINE")

initial = read_state()

v2 = V2(initial["object_xyz"], target_xy=target_center[:2])
v3 = V3(initial["object_xyz"], target_center)

print("\n========== SETTLED BASELINE ==========")
print(json.dumps(initial, indent=2, ensure_ascii=False))

records = []
zero = np.zeros(6)

print("\n========== ZERO-ACTION DYNAMIC COMPARISON ==========")

for step in range(1, 11):
    for _ in range(10):
        mujoco.mj_step(m, d)

    if (
        not np.isfinite(d.qpos).all()
        or not np.isfinite(d.qvel).all()
    ):
        raise RuntimeError(f"NONFINITE_SIMULATION_STEP_{step}")

    s = read_state()

    # Current full self-collision certification is blocked.
    # Do not claim collision-free or release-confirmed.
    collision = None
    released = False

    r2 = v2.step(
        object_xyz=s["object_xyz"],
        dual_contact=s["dual_contact"],
        collision=collision,
    )

    r3 = v3.step(
        object_xyz=s["object_xyz"],
        gripper_xyz=s["gripper_xyz"],
        dual_contact=s["dual_contact"],
        object_supported=s["bin2_support"],
        object_speed_mps=s["object_speed_mps"],
        collision=collision,
        residual_action=zero,
        gripper_released=released,
    )

    assert np.isfinite(r2["known_reward"])
    assert np.isfinite(r3["known_reward"])
    assert not r3["complete_reward_available"]
    assert not r3["success"]

    row = {
        "step": step,
        "time_s": float(d.time),
        "state": s,
        "reward_v2": r2,
        "reward_v3": r3,
    }
    records.append(row)

    print(
        f"STEP={step:02d}",
        f"V2={r2['known_reward']:+.6f}",
        f"V3={r3['known_reward']:+.6f}",
        f"DUAL={s['dual_contact']}",
        f"BIN2_SUPPORT={s['bin2_support']}",
        f"SPEED={s['object_speed_mps']:.6f}",
        f"OBJECT_Z={s['object_xyz'][2]:.6f}"
    )

report = {
    "stage": "B386.9.181.8",
    "scene_sha256": EXPECTED,
    "mujoco_version": mujoco.__version__,
    "geom_count": int(m.ngeom),
    "target_marker_xyz": marker.tolist(),
    "candidate_physical_target_center": target_center.tolist(),
    "baseline": initial,
    "records": records,
    "physics_steps": 200,
    "action": "ZERO",
    "reward_v2_total_known": sum(
        x["reward_v2"]["known_reward"] for x in records
    ),
    "reward_v3_total_known": sum(
        x["reward_v3"]["known_reward"] for x in records
    ),
    "collision_status": "UNKNOWN",
    "release_verified": False,
    "complete_reward_available": False,
    "task_success_verified": False,
    "ppo_training_ready": False,
    "original_xml_modified": False,
    "real_robot_connection": False,
    "torque_enable": False,
    "active_scale": 0.0,
}

path = OUT / "dynamic_reward_comparison.json"
path.write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

assert hashlib.sha256(SCENE.read_bytes()).hexdigest() == EXPECTED

print("\n========== FINAL VERDICT ==========")
print("CERTIFIED_SCENE_LOADED: PASS")
print("PHYSICAL_TARGET_CONTRACT: APPLIED")
print("DYNAMIC_MUJOCO_STEPS: 200")
print("REWARD_V2_DYNAMIC_EVALUATION: PASS")
print("REWARD_V3_DYNAMIC_EVALUATION: PASS")
print("FULL_COLLISION_STATUS: UNKNOWN")
print("TASK_SUCCESS_VERIFIED: NO")
print("PPO_TRAINING_READY: NO")
print("ORIGINAL_XML_MODIFIED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")
print("REPORT:", path)
print("B386_9_181_8_COMPLETE")
