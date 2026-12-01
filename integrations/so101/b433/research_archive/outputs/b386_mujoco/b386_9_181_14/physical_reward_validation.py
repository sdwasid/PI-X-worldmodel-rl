import os
import sys
import json
import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import mujoco

ROOT = Path("outputs/b386_mujoco")
OUT = ROOT / "b386_9_181_14"
SCENE = ROOT / "b386_9_84/scene_v15_shifted_wall/scene_b386_act70_visual_v15_shifted_wall.xml"
REWARD_FILE = ROOT / "b386_9_181_9/reward_v3_safe.py"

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
    "reward_v3_physical_18114", REWARD_FILE
)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)
RewardV3 = mod.SO101RewardV3

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)
assert (m.ngeom, m.nu) == (61, 6)

BODY = mujoco.mjtObj.mjOBJ_BODY
GEOM = mujoco.mjtObj.mjOBJ_GEOM
SITE = mujoco.mjtObj.mjOBJ_SITE
JOINT = mujoco.mjtObj.mjOBJ_JOINT
ACT = mujoco.mjtObj.mjOBJ_ACTUATOR

def ident(kind, name):
    i = mujoco.mj_name2id(m, kind, name)
    assert i >= 0, name
    return int(i)

def gname(i):
    return mujoco.mj_id2name(m, GEOM, int(i)) or ""

oid = ident(BODY, "b386_object")
ogid = ident(GEOM, "b386_object_geom")
bin1 = ident(GEOM, "b386_visual_bin1_floor")
bin2 = ident(GEOM, "b386_visual_bin2_floor")
grip_site = ident(SITE, "gripperframe")

jid = int(m.body_jntadr[oid])
assert int(m.body_jntnum[oid]) == 1
assert m.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE
qadr = int(m.jnt_qposadr[jid])
vadr = int(m.jnt_dofadr[jid])

fixed = {
    i for i in range(m.ngeom)
    if gname(i).startswith("fixed_jaw_")
}
moving = {
    i for i in range(m.ngeom)
    if gname(i).startswith("moving_jaw_")
}
assert fixed and moving

TARGET = np.array([0.32, 0.15, 0.0525])
ZERO = np.zeros(6)

def contacts():
    flags = {
        "bin1_support": False,
        "bin2_support": False,
        "table_support": False,
        "floor_support": False,
        "object_wall": False,
        "robot_bin": False,
        "fixed_jaw": False,
        "moving_jaw": False,
    }
    names = set()

    for k in range(d.ncon):
        c = d.contact[k]
        assert np.isfinite(c.dist)

        if c.dist > 0:
            continue

        a, b = int(c.geom1), int(c.geom2)
        na, nb = gname(a), gname(b)

        if ogid in (a, b):
            other = b if a == ogid else a
            name = gname(other)
            names.add(name)

            if other == bin1:
                flags["bin1_support"] = True
            if other == bin2:
                flags["bin2_support"] = True
            if name == "b386_table":
                flags["table_support"] = True
            if name == "floor":
                flags["floor_support"] = True
            if other in fixed:
                flags["fixed_jaw"] = True
            if other in moving:
                flags["moving_jaw"] = True
            if name.startswith("b386_visual_bin") and not name.endswith("_floor"):
                flags["object_wall"] = True

        for x, other in ((a, b), (b, a)):
            if gname(x).startswith("b386_visual_bin"):
                if other != ogid and int(m.geom_bodyid[other]) != 0:
                    flags["robot_bin"] = True

    flags["dual_contact"] = (
        flags["fixed_jaw"] and flags["moving_jaw"]
    )
    return flags, sorted(names)

def speed():
    vel = np.zeros(6)
    mujoco.mj_objectVelocity(m, d, BODY, oid, vel, 0)
    value = float(np.linalg.norm(vel[3:]))
    assert np.isfinite(value)
    return value

def reset_to(xyz):
    mujoco.mj_resetData(m, d)

    for name in (
        "shoulder_pan", "shoulder_lift", "elbow_flex",
        "wrist_flex", "wrist_roll", "gripper"
    ):
        j = ident(JOINT, name)
        a = ident(ACT, name)
        lo, hi = m.actuator_ctrlrange[a]
        d.ctrl[a] = np.clip(
            d.qpos[int(m.jnt_qposadr[j])], lo, hi
        )

    d.qpos[qadr:qadr+3] = xyz
    d.qpos[qadr+3:qadr+7] = [1, 0, 0, 0]
    d.qvel[vadr:vadr+6] = 0
    mujoco.mj_forward(m, d)

def run_case(name, initial_xyz):
    reset_to(initial_xyz)
    reward = RewardV3(d.xpos[oid].copy(), TARGET)

    records = []
    counts = {
        "bin1_support": 0,
        "bin2_support": 0,
        "object_wall": 0,
        "robot_bin": 0,
        "dual_contact": 0,
    }
    speed_max = 0.0

    for step in range(1, 16):
        interval = {key: False for key in counts}

        for _ in range(10):
            mujoco.mj_step(m, d)

            assert np.isfinite(d.qpos).all()
            assert np.isfinite(d.qvel).all()

            flags, _ = contacts()
            for key in counts:
                interval[key] |= flags[key]

        flags, names = contacts()
        obj = d.xpos[oid].copy()
        grip = d.site_xpos[grip_site].copy()
        vel = speed()
        speed_max = max(speed_max, vel)

        for key in counts:
            if interval[key]:
                counts[key] += 1

        # Only observed wall/robot-bin collisions are classified TRUE.
        # Other safety categories remain UNKNOWN, never claimed FALSE.
        collision = (
            True if interval["object_wall"]
            or interval["robot_bin"] else None
        )

        result = reward.step(
            object_xyz=obj,
            gripper_xyz=grip,
            dual_contact=flags["dual_contact"],
            object_supported=flags["bin2_support"],
            object_speed_mps=vel,
            collision=collision,
            residual_action=ZERO,
            gripper_released=False,
        )

        assert np.isfinite(result["known_reward"])
        assert not result["success"]
        assert not result["done"]

        records.append({
            "decision_step": step,
            "time_s": float(d.time),
            "object_xyz": obj.tolist(),
            "object_speed_mps": vel,
            "contacts_at_end": flags,
            "contact_names_at_end": names,
            "contacts_seen_during_interval": interval,
            "collision_status": (
                "DETECTED" if collision is True else "UNKNOWN"
            ),
            "reward_v3": result,
        })

    summary = {
        "case": name,
        "requested_initial_xyz": initial_xyz,
        "final_object_xyz": d.xpos[oid].tolist(),
        "max_speed_mps": speed_max,
        "contact_interval_counts": counts,
        "known_reward_total": float(sum(
            r["reward_v3"]["known_reward"] for r in records
        )),
        "success_verified": False,
        "records": records,
    }

    print(f"\n========== {name} ==========")
    print("FINAL_OBJECT_XYZ:", summary["final_object_xyz"])
    print("MAX_SPEED_MPS:", round(speed_max, 6))
    print("CONTACT_INTERVAL_COUNTS:", counts)
    print("KNOWN_REWARD_TOTAL:", summary["known_reward_total"])
    print("SUCCESS: FALSE")
    return summary

print("========== B386.9.181.14 ==========")
print("MUJOCO:", mujoco.__version__)
print("SCENE_HASH: PASS")
print("SCENE_GEOMS:", m.ngeom)

cases = [
    run_case("BIN1_REST", [0.32, 0.0, 0.053]),
    run_case("BIN2_GRAVITY_DROP", [0.32, 0.19, 0.18]),
    run_case("BIN2_NEAR_WALL", [0.32, 0.116, 0.053]),
]

assert cases[0]["contact_interval_counts"]["bin1_support"] > 0
assert cases[0]["contact_interval_counts"]["bin2_support"] == 0
assert cases[1]["contact_interval_counts"]["bin2_support"] > 0

for case in cases:
    assert all(
        not r["reward_v3"]["success"]
        for r in case["records"]
    )

report = {
    "stage": "B386.9.181.14",
    "mujoco_version": mujoco.__version__,
    "scene_sha256": EXPECTED_HASH,
    "scene_geom_count": m.ngeom,
    "task": "Bin1_to_Bin2",
    "physical_steps_per_case": 150,
    "synthetic_contact_flags_used": False,
    "robot_control_action": "INITIAL_POSITION_HOLD",
    "cases": cases,
    "actual_robot_grasp_verified": False,
    "actual_robot_transport_verified": False,
    "actual_robot_place_verified": False,
    "full_collision_safety_verified": False,
    "ppo_training_ready": False,
    "original_xml_modified": False,
    "real_robot_connection": False,
    "torque_enable": False,
    "active_scale": 0.0,
}

path = OUT / "physical_reward_validation.json"
path.write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

assert hashlib.sha256(SCENE.read_bytes()).hexdigest() == EXPECTED_HASH

print("\n========== FINAL VERDICT ==========")
print("BIN1_PHYSICAL_SUPPORT: PASS")
print("BIN2_GRAVITY_SUPPORT: PASS")
print("PHYSICAL_CONTACT_REWARD_ADAPTER: PASS")
print("ACTUAL_GRASP_VERIFIED: NO")
print("ACTUAL_TRANSPORT_VERIFIED: NO")
print("ACTUAL_PLACE_VERIFIED: NO")
print("FULL_COLLISION_SAFETY_VERIFIED: NO")
print("PPO_TRAINING_READY: NO")
print("ORIGINAL_XML_MODIFIED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")
print("REPORT:", path)
print("B386_9_181_14_COMPLETE")
