import os
import sys
import json
import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import mujoco

os.environ["ACTIVE_SCALE"] = "0.0"

assert os.environ["ACTIVE_SCALE"] == "0.0"

for key in (
    "SO101_HARDWARE_CONNECT_APPROVED",
    "SO101_HARDWARE_SETUP_APPROVED",
    "SO101_HARDWARE_TORQUE_APPROVED",
    "SO101_HARDWARE_APPROVED",
):
    assert not os.environ.get(key), key

print("MUJOCO:", mujoco.__version__)
assert mujoco.__version__ == "3.12.0"

OUT = Path("outputs/b386_mujoco/b386_9_181_7")
EXPECTED_HASH = (
    "903ed4f6790f89b13e3f127903adfe311"
    "fd0a3c33e78c03794eea28c797df772"
)

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

# Load existing simulation environment.
env_module = load_module(
    "b386_reward_env",
    "outputs/b386_mujoco/b386_reward_env.py",
)

reward_module = load_module(
    "reward_v3",
    "outputs/b386_mujoco/b386_9_181_3/reward_v3.py",
)

scene = Path(env_module.SCENE).resolve()

assert scene.is_file(), scene

scene_hash = hashlib.sha256(
    scene.read_bytes()
).hexdigest()

print("SCENE:", scene)
print("SCENE_HASH:", scene_hash)

assert scene_hash == EXPECTED_HASH

# Initialize simulation.
env = env_module.B386RewardEnv(
    max_steps=10,
    sim_residual_scale=0.015,
)

obs, reset_info = env.reset(seed=0)

assert obs.shape == (22,)
assert np.isfinite(obs).all()

m = env.model
d = env.data

# Initial physical state.
obj, grip, target, fixed, moving = env._state()

reward_v3 = reward_module.SO101RewardV3(
    initial_xyz=obj.copy(),
    target_xyz=target.copy(),
)

print("\n========== INITIAL STATE ==========")
print("OBJECT:", obj.tolist())
print("GRIPPER:", grip.tolist())
print("TARGET:", target.tolist())
print("FIXED_CONTACT:", fixed)
print("MOVING_CONTACT:", moving)

# Identify support geometries.
support_ids = set()

for gid in range(m.ngeom):
    name = mujoco.mj_id2name(
        m, mujoco.mjtObj.mjOBJ_GEOM, gid
    )

    if name in ("floor", "b386_table") or (
        name and name.endswith("_floor")
    ):
        support_ids.add(gid)

print("SUPPORT_GEOMS:", sorted(support_ids))

def read_support():
    supported = False
    contacts = []

    for i in range(d.ncon):
        c = d.contact[i]

        if env.object_geom not in (c.geom1, c.geom2):
            continue

        other = (
            c.geom2 if c.geom1 == env.object_geom
            else c.geom1
        )

        if other in support_ids and c.dist <= 0:
            supported = True

            contacts.append({
                "geom": mujoco.mj_id2name(
                    m, mujoco.mjtObj.mjOBJ_GEOM, other
                ),
                "distance_mm": float(c.dist * 1000),
            })

    return supported, contacts

def read_object_speed():
    velocity = np.zeros(6, dtype=np.float64)

    mujoco.mj_objectVelocity(
        m,
        d,
        mujoco.mjtObj.mjOBJ_BODY,
        env.object_id,
        velocity,
        0,
    )

    if not np.isfinite(velocity).all():
        raise RuntimeError("INVALID_OBJECT_VELOCITY")

    return float(np.linalg.norm(velocity[3:]))

records = []

print("\n========== DYNAMIC NO-OP TEST ==========")

for step in range(10):

    action = np.zeros(6, dtype=np.float32)

    # Existing simulation and original reward.
    obs, old_reward, terminated, truncated, info = (
        env.step(action)
    )

    obj, grip, target, fixed, moving = env._state()

    supported, support_contacts = read_support()
    speed = read_object_speed()

    dual_contact = bool(fixed and moving)

    # Collision remains UNKNOWN because complete
    # self-collision verification is not available.
    collision = None

    # Release is deliberately unverified.
    gripper_released = False

    # Reward V3 receives the same simulation state.
    result = reward_v3.step(
        object_xyz=obj,
        gripper_xyz=grip,
        dual_contact=dual_contact,
        object_supported=supported,
        object_speed_mps=speed,
        collision=collision,
        residual_action=action,
        gripper_released=gripper_released,
    )

    assert np.isfinite(obs).all()
    assert np.isfinite(old_reward)
    assert np.isfinite(result["known_reward"])
    assert not result["success"]

    row = {
        "step": step + 1,
        "object_xyz": obj.tolist(),
        "object_speed_mps": speed,
        "dual_contact": dual_contact,
        "object_supported": supported,
        "support_contacts": support_contacts,
        "old_reward": float(old_reward),
        "old_components": info,
        "v3_reward": result,
        "collision": collision,
        "terminated": bool(terminated),
        "truncated": bool(truncated),
    }

    records.append(row)

    print(
        f"STEP={step+1:02d}",
        f"OLD={old_reward:+.6f}",
        f"V3={result['known_reward']:+.6f}",
        f"DUAL={dual_contact}",
        f"SUPPORT={supported}",
        f"SPEED={speed:.6f}",
    )

report = {
    "stage": "B386.9.181.7",
    "mujoco_version": mujoco.__version__,
    "scene_sha256": scene_hash,
    "simulation_steps": len(records),
    "action": "ZERO_6D",
    "records": records,
    "dynamic_simulation": "PASS",
    "reward_v3_integration": "PASS",
    "collision_status": "UNKNOWN",
    "gripper_release_verified": False,
    "physical_success_verified": False,
    "ppo_training_ready": False,
    "real_robot_connection": False,
    "torque_enable": False,
    "active_scale": 0.0,
}

path = OUT / "dynamic_reward_audit.json"

path.write_text(
    json.dumps(report, indent=2, ensure_ascii=False)
)

print("\n========== FINAL VERDICT ==========")
print("DYNAMIC_STEPS:", len(records))
print("DYNAMIC_SIMULATION: PASS")
print("REWARD_V3_INTEGRATION: PASS")
print("COLLISION: UNKNOWN")
print("PHYSICAL_SUCCESS: NOT_VERIFIED")
print("PPO_TRAINING: NOT_STARTED")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")
print("REPORT:", path)

print("\nB386_9_181_7_COMPLETE")

env.close()
