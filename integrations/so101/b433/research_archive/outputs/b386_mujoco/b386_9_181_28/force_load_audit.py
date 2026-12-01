import os
import json
import hashlib
from pathlib import Path

import numpy as np
import mujoco

ROOT = Path("outputs/b386_mujoco")

SCENE = ROOT / (
    "b386_9_84/scene_v15_shifted_wall/"
    "scene_b386_act70_visual_v15_shifted_wall.xml"
)

SOURCE = ROOT / (
    "b386_9_181_27/contact_preload_report.json"
)

OUT = ROOT / "b386_9_181_28"

EXPECTED_HASH = (
    "903ed4f6790f89b13e3f127903adfe311"
    "fd0a3c33e78c03794eea28c797df772"
)

assert os.environ.get("ACTIVE_SCALE") == "0.0"
assert mujoco.__version__ == "3.12.0"

for key in (
    "SO101_HARDWARE_CONNECT_APPROVED",
    "SO101_HARDWARE_SETUP_APPROVED",
    "SO101_HARDWARE_TORQUE_APPROVED",
    "SO101_HARDWARE_APPROVED",
):
    assert not os.environ.get(key), key

assert hashlib.sha256(SCENE.read_bytes()).hexdigest() == EXPECTED_HASH

source = json.loads(SOURCE.read_text())
candidate = source["top_candidates"][0]

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

J = mujoco.mjtObj.mjOBJ_JOINT
A = mujoco.mjtObj.mjOBJ_ACTUATOR
G = mujoco.mjtObj.mjOBJ_GEOM
B = mujoco.mjtObj.mjOBJ_BODY

def ident(kind, name):
    i = int(mujoco.mj_name2id(m, kind, name))
    assert i >= 0, name
    return i

def geom_name(i):
    return mujoco.mj_id2name(m, G, int(i)) or ""

names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

jids = [ident(J, n) for n in names]
aids = [ident(A, n) for n in names]

qids = [int(m.jnt_qposadr[j]) for j in jids]
dofs = [int(m.jnt_dofadr[j]) for j in jids]

obj_body = ident(B, "b386_object")
obj_geom = ident(G, "b386_object_geom")

free_joint = int(m.body_jntadr[obj_body])
free_q = int(m.jnt_qposadr[free_joint])
free_dof = int(m.jnt_dofadr[free_joint])

fixed = {
    i for i in range(m.ngeom)
    if geom_name(i).startswith("fixed_jaw_")
}

moving = {
    i for i in range(m.ngeom)
    if geom_name(i).startswith("moving_jaw_")
}

bins = {
    i for i in range(m.ngeom)
    if geom_name(i).startswith("b386_visual_bin")
}

q = np.asarray(candidate["arm_joints_rad"], dtype=float)
grip = float(candidate["gripper_rad"])
target_q = np.append(q, grip)

mujoco.mj_resetData(m, d)

d.qpos[free_q:free_q+3] = [0.32, 0.0, 0.053]
d.qpos[free_q+3:free_q+7] = [1, 0, 0, 0]

d.qpos[qids] = target_q

for i, aid in enumerate(aids):
    lo, hi = m.actuator_ctrlrange[aid]
    d.ctrl[aid] = np.clip(target_q[i], lo, hi)

mujoco.mj_forward(m, d)

initial_xyz = d.xpos[obj_body].copy()

def inspect_contacts():

    fixed_force = 0.0
    moving_force = 0.0

    fixed_names = set()
    moving_names = set()
    robot_bin = set()

    for i in range(d.ncon):

        c = d.contact[i]

        if c.dist > 0:
            continue

        a, b = int(c.geom1), int(c.geom2)

        force = np.zeros(6)
        mujoco.mj_contactForce(m, d, i, force)

        normal = abs(float(force[0]))

        if obj_geom in (a, b):

            other = b if a == obj_geom else a

            if other in fixed:
                fixed_force += normal
                fixed_names.add(geom_name(other))

            if other in moving:
                moving_force += normal
                moving_names.add(geom_name(other))

        for x, y in ((a, b), (b, a)):
            if x in bins and int(m.geom_bodyid[y]) != 0:
                robot_bin.add(geom_name(y))

    return {
        "fixed_force_n": fixed_force,
        "moving_force_n": moving_force,
        "fixed_geoms": sorted(fixed_names),
        "moving_geoms": sorted(moving_names),
        "robot_bin": sorted(robot_bin),
    }

def joint_loads():

    result = {}

    for i, name in enumerate(names):

        result[name] = {
            "actuator_force": float(d.actuator_force[aids[i]]),
            "actuator_torque_nm": float(d.qfrc_actuator[dofs[i]]),
            "constraint_torque_nm": float(d.qfrc_constraint[dofs[i]]),
            "position_rad": float(d.qpos[qids[i]]),
            "target_rad": float(target_q[i]),
            "velocity_rad_s": float(d.qvel[dofs[i]]),
            "force_limited": bool(m.actuator_forcelimited[aids[i]]),
            "force_range": m.actuator_forcerange[aids[i]].tolist(),
        }

    return result

print("========== B386.9.181.28 ==========")
print("MUJOCO:", mujoco.__version__)
print("SCENE_HASH: PASS")
print("OBJECT_MASS_KG:", float(m.body_mass[obj_body]))
print("TIMESTEP:", float(m.opt.timestep))
print("GRAVITY:", m.opt.gravity.tolist())

print("\n========== ACTUATOR LIMITS ==========")

for i, name in enumerate(names):
    aid = aids[i]

    print(name, {
        "ctrlrange": m.actuator_ctrlrange[aid].tolist(),
        "forcelimited": bool(m.actuator_forcelimited[aid]),
        "forcerange": m.actuator_forcerange[aid].tolist(),
    })

print("\n========== INITIAL LOAD ==========")

initial_contact = inspect_contacts()
initial_load = joint_loads()

print("CONTACT:", initial_contact)
print("JOINT_LOAD:", json.dumps(initial_load, indent=2))

max_fixed = 0.0
max_moving = 0.0
max_actuator = np.zeros(6)
max_joint_torque = np.zeros(6)
max_constraint = np.zeros(6)
max_joint_velocity = np.zeros(6)

max_linear_speed = 0.0
max_angular_speed = 0.0
max_displacement = 0.0

trace = []

for step in range(60):

    mujoco.mj_step(m, d)

    assert np.isfinite(d.qpos).all()
    assert np.isfinite(d.qvel).all()
    assert np.isfinite(d.actuator_force).all()

    contact = inspect_contacts()

    loads = joint_loads()

    actuator = np.abs(d.actuator_force[aids])
    torque = np.abs(d.qfrc_actuator[dofs])
    constraint = np.abs(d.qfrc_constraint[dofs])
    velocity = np.abs(d.qvel[dofs])

    max_fixed = max(max_fixed, contact["fixed_force_n"])
    max_moving = max(max_moving, contact["moving_force_n"])

    max_actuator = np.maximum(max_actuator, actuator)
    max_joint_torque = np.maximum(max_joint_torque, torque)
    max_constraint = np.maximum(max_constraint, constraint)
    max_joint_velocity = np.maximum(max_joint_velocity, velocity)

    xyz = d.xpos[obj_body].copy()

    displacement = float(
        np.linalg.norm(xyz - initial_xyz) * 1000
    )

    # Free joint velocity addresses:
    # first 3 = linear velocity
    # next 3 = angular velocity

    linear = float(
        np.linalg.norm(d.qvel[free_dof:free_dof+3])
    )

    angular = float(
        np.linalg.norm(d.qvel[free_dof+3:free_dof+6])
    )

    max_linear_speed = max(max_linear_speed, linear)
    max_angular_speed = max(max_angular_speed, angular)
    max_displacement = max(max_displacement, displacement)

    row = {
        "step": step + 1,
        "contact": contact,
        "joint_loads": loads,
        "object_xyz": xyz.tolist(),
        "object_displacement_mm": displacement,
        "object_linear_speed_mps": linear,
        "object_angular_speed_rad_s": angular,
    }

    trace.append(row)

    if (step + 1) % 10 == 0:
        print(
            f"STEP={step+1:02d} "
            f"FIXED={contact['fixed_force_n']:.3f}N "
            f"MOVING={contact['moving_force_n']:.3f}N "
            f"LINEAR={linear:.5f}m/s "
            f"DISP={displacement:.4f}mm"
        )

report = {
    "scene_hash": EXPECTED_HASH,
    "candidate": candidate,
    "object_mass_kg": float(m.body_mass[obj_body]),
    "timestep": float(m.opt.timestep),
    "initial_contact": initial_contact,
    "initial_joint_loads": initial_load,
    "max_fixed_contact_force_n": max_fixed,
    "max_moving_contact_force_n": max_moving,
    "max_actuator_force": max_actuator.tolist(),
    "max_joint_actuator_torque_nm": max_joint_torque.tolist(),
    "max_joint_constraint_torque_nm": max_constraint.tolist(),
    "max_joint_velocity_rad_s": max_joint_velocity.tolist(),
    "max_object_linear_speed_mps": max_linear_speed,
    "max_object_angular_speed_rad_s": max_angular_speed,
    "max_object_displacement_mm": max_displacement,
    "trace": trace,
    "physical_grasp_verified": False,
    "hardware_load_verified": False,
    "full_self_collision_verified": False,
    "ppo_training_ready": False,
    "active_scale": 0.0,
}

path = OUT / "force_load_audit.json"
path.write_text(json.dumps(report, indent=2, ensure_ascii=False))

print("\n========== FINAL VERDICT ==========")
print("MAX_FIXED_FORCE_N:", max_fixed)
print("MAX_MOVING_FORCE_N:", max_moving)
print("MAX_ACTUATOR_FORCE:", max_actuator.tolist())
print("MAX_JOINT_TORQUE_NM:", max_joint_torque.tolist())
print("MAX_CONSTRAINT_TORQUE_NM:", max_constraint.tolist())
print("MAX_OBJECT_LINEAR_SPEED:", max_linear_speed)
print("MAX_OBJECT_ANGULAR_SPEED:", max_angular_speed)
print("MAX_OBJECT_DISPLACEMENT_MM:", max_displacement)
print("HARDWARE_LOAD_VERIFIED: NO")
print("PHYSICAL_GRASP_VERIFIED: NO")
print("PPO_TRAINING_READY: NO")
print("ORIGINAL_XML_MODIFIED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")
print("REPORT:", path)
print("B386_9_181_28_COMPLETE")
