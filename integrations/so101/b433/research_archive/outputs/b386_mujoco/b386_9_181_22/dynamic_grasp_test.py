import os
import json
import hashlib
from pathlib import Path

import numpy as np
import mujoco

os.environ["ACTIVE_SCALE"] = "0.0"

assert mujoco.__version__ == "3.12.0"

for key in (
    "SO101_HARDWARE_CONNECT_APPROVED",
    "SO101_HARDWARE_SETUP_APPROVED",
    "SO101_HARDWARE_TORQUE_APPROVED",
    "SO101_HARDWARE_APPROVED",
):
    assert not os.environ.get(key)

ROOT = Path("outputs/b386_mujoco")

SCENE = (
    ROOT / "b386_9_84/scene_v15_shifted_wall/"
    "scene_b386_act70_visual_v15_shifted_wall.xml"
)

CANDIDATE = (
    ROOT / "b386_9_181_21/"
    "refined_grasp_pose_report.json"
)

OUT = ROOT / "b386_9_181_22"
REPORT = OUT / "dynamic_grasp_report.json"

EXPECTED_HASH = (
    "903ed4f6790f89b13e3f127903adfe311"
    "fd0a3c33e78c03794eea28c797df772"
)

digest = hashlib.sha256(SCENE.read_bytes()).hexdigest()
assert digest == EXPECTED_HASH

candidate = json.loads(CANDIDATE.read_text())["best_nonpenetrating"]

arm_names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
]

joint_targets = np.asarray(
    candidate["arm_joints_rad"], dtype=float
)

gripper_start = float(candidate["gripper_angle_rad"])

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

def ident(kind, name):
    value = mujoco.mj_name2id(model, kind, name)
    if value < 0:
        raise RuntimeError("MISSING: " + name)
    return int(value)

def geom_name(gid):
    return mujoco.mj_id2name(
        model, mujoco.mjtObj.mjOBJ_GEOM, gid
    ) or str(gid)

def set_joint(name, value):
    jid = ident(mujoco.mjtObj.mjOBJ_JOINT, name)
    adr = int(model.jnt_qposadr[jid])
    data.qpos[adr] = value

def set_control(name, value):
    aid = ident(mujoco.mjtObj.mjOBJ_ACTUATOR, name)
    low, high = model.actuator_ctrlrange[aid]
    data.ctrl[aid] = np.clip(value, low, high)

object_body = ident(
    mujoco.mjtObj.mjOBJ_BODY, "b386_object"
)

object_geom = ident(
    mujoco.mjtObj.mjOBJ_GEOM, "b386_object_geom"
)

gripper_site = ident(
    mujoco.mjtObj.mjOBJ_SITE, "gripperframe"
)

free_joints = [
    j for j in range(model.njnt)
    if model.jnt_bodyid[j] == object_body
    and model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
]

assert len(free_joints) == 1, free_joints

free_jid = free_joints[0]
qadr = int(model.jnt_qposadr[free_jid])
dadr = int(model.jnt_dofadr[free_jid])

# Object starts at the center of Bin1.
data.qpos[qadr:qadr+3] = [0.32, 0.0, 0.0525]
data.qpos[qadr+3:qadr+7] = [1.0, 0.0, 0.0, 0.0]
data.qvel[dadr:dadr+6] = 0.0

for name, value in zip(arm_names, joint_targets):
    set_joint(name, float(value))

set_joint("gripper", gripper_start)

for name, value in zip(arm_names, joint_targets):
    set_control(name, float(value))

set_control("gripper", gripper_start)

mujoco.mj_forward(model, data)

fixed_ids = [
    g for g in range(model.ngeom)
    if geom_name(g).startswith("fixed_jaw_")
]

moving_ids = [
    g for g in range(model.ngeom)
    if geom_name(g).startswith("moving_jaw_")
]

bin_ids = [
    g for g in range(model.ngeom)
    if geom_name(g).startswith(
        ("b386_visual_bin1_", "b386_visual_bin2_")
    )
]

robot_ids = [
    g for g in range(model.ngeom)
    if model.geom_bodyid[g] not in (0, object_body)
]

def min_distance(ids):
    distances = []

    for gid in ids:
        fromto = np.zeros(6)

        dist = mujoco.mj_geomDistance(
            model, data,
            object_geom, gid,
            1.0, fromto
        )

        distances.append(float(dist) * 1000.0)

    return min(distances)

def inspect_contacts():
    fixed = False
    moving = False
    robot_bin = False
    robot_self = 0
    contacts = []

    for i in range(data.ncon):
        c = data.contact[i]
        a, b = int(c.geom1), int(c.geom2)

        if object_geom in (a, b):
            other = b if a == object_geom else a

            if other in fixed_ids:
                fixed = True

            if other in moving_ids:
                moving = True

        if (
            (a in robot_ids and b in bin_ids)
            or (b in robot_ids and a in bin_ids)
        ):
            robot_bin = True

        if a in robot_ids and b in robot_ids:
            if model.geom_bodyid[a] != model.geom_bodyid[b]:
                robot_self += 1

        contacts.append({
            "geom1": geom_name(a),
            "geom2": geom_name(b),
            "distance_mm": float(c.dist) * 1000.0,
        })

    return {
        "fixed": fixed,
        "moving": moving,
        "dual": fixed and moving,
        "robot_bin": robot_bin,
        "robot_self_contacts": robot_self,
        "contacts": contacts,
    }

print("========== INITIAL CONFIGURATION ==========")
print("MUJOCO:", mujoco.__version__)
print("SCENE_HASH:", digest)
print("OBJECT_INITIAL:", data.xpos[object_body].tolist())
print("GRIPPER_INITIAL:", data.site_xpos[gripper_site].tolist())
print("GRIPPER_START:", gripper_start)

# Stabilize candidate pose before closing.
for _ in range(100):
    mujoco.mj_step(model, data)

initial_xyz = data.xpos[object_body].copy()

fixed_seen = False
moving_seen = False
dual_seen = False
robot_bin_seen = False

minimum_fixed = float("inf")
minimum_moving = float("inf")
max_object_displacement = 0.0

history = []

low, high = model.actuator_ctrlrange[
    ident(mujoco.mjtObj.mjOBJ_ACTUATOR, "gripper")
]

gripper_end = float(low)

print("\n========== DYNAMIC GRIPPER CLOSING ==========")
print("START:", gripper_start)
print("END:", gripper_end)

WAYPOINTS = 40
STEPS_PER_WAYPOINT = 5

for i in range(1, WAYPOINTS + 1):

    alpha = i / WAYPOINTS

    target = (
        gripper_start
        + alpha * (gripper_end - gripper_start)
    )

    set_control("gripper", target)

    for _ in range(STEPS_PER_WAYPOINT):
        mujoco.mj_step(model, data)

        flags = inspect_contacts()

        fixed_seen |= flags["fixed"]
        moving_seen |= flags["moving"]
        dual_seen |= flags["dual"]
        robot_bin_seen |= flags["robot_bin"]

        minimum_fixed = min(
            minimum_fixed, min_distance(fixed_ids)
        )

        minimum_moving = min(
            minimum_moving, min_distance(moving_ids)
        )

        displacement = float(
            np.linalg.norm(data.xpos[object_body] - initial_xyz)
        )

        max_object_displacement = max(
            max_object_displacement, displacement
        )

    current = inspect_contacts()

    row = {
        "waypoint": i,
        "gripper_target": target,
        "gripper_actual": float(
            data.qpos[
                model.jnt_qposadr[
                    ident(mujoco.mjtObj.mjOBJ_JOINT, "gripper")
                ]
            ]
        ),
        "fixed_contact": current["fixed"],
        "moving_contact": current["moving"],
        "dual_contact": current["dual"],
        "object_xyz": data.xpos[object_body].tolist(),
        "object_speed": float(
            np.linalg.norm(
                data.qvel[dadr:dadr+3]
            )
        ),
        "robot_bin_contact": current["robot_bin"],
    }

    history.append(row)

    if i % 5 == 0 or current["dual"]:
        print(
            f"STEP={i:02d}/{WAYPOINTS}",
            f"GRIPPER={row['gripper_actual']:.5f}",
            f"FIXED={current['fixed']}",
            f"MOVING={current['moving']}",
            f"DUAL={current['dual']}",
            f"OBJECT_MOVE={displacement*1000:.3f}mm",
            f"ROBOT_BIN={current['robot_bin']}",
        )

final = inspect_contacts()

result = {
    "mujoco_version": mujoco.__version__,
    "scene_sha256": digest,
    "candidate": candidate,
    "object_initial_xyz": initial_xyz.tolist(),
    "object_final_xyz": data.xpos[object_body].tolist(),
    "object_max_displacement_mm": max_object_displacement * 1000,
    "minimum_fixed_distance_mm": minimum_fixed,
    "minimum_moving_distance_mm": minimum_moving,
    "fixed_contact_seen": fixed_seen,
    "moving_contact_seen": moving_seen,
    "dual_contact_seen": dual_seen,
    "robot_bin_contact_seen": robot_bin_seen,
    "final_contacts": final["contacts"],
    "waypoint_history": history,
    "dynamic_closing_completed": True,
    "physical_grasp_verified": False,
    "full_self_collision_verified": False,
    "ppo_training": False,
    "real_robot_connection": False,
    "torque_enable": False,
    "active_scale": 0.0,
}

REPORT.write_text(
    json.dumps(result, indent=2, ensure_ascii=False)
)

print("\n========== FINAL VERDICT ==========")
print("FIXED_CONTACT_SEEN:", fixed_seen)
print("MOVING_CONTACT_SEEN:", moving_seen)
print("DUAL_JAW_CONTACT_SEEN:", dual_seen)
print("MIN_FIXED_MM:", minimum_fixed)
print("MIN_MOVING_MM:", minimum_moving)
print("OBJECT_MAX_DISPLACEMENT_MM:",
      max_object_displacement * 1000)
print("ROBOT_BIN_CONTACT:", robot_bin_seen)
print("PHYSICAL_GRASP_VERIFIED: NO")
print("FULL_SELF_COLLISION_VERIFIED: NO")
print("PPO_TRAINING: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")
print("REPORT:", REPORT)
print("B386_9_181_22_COMPLETE")
