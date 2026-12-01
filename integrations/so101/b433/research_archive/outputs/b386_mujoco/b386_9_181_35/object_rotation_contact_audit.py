import os
import json
import hashlib
import numpy as np
import mujoco

from pathlib import Path

ROOT = Path("outputs/b386_mujoco")

SCENE = ROOT / (
    "b386_9_84/scene_v15_shifted_wall/"
    "scene_b386_act70_visual_v15_shifted_wall.xml"
)

OUT = ROOT / "b386_9_181_33"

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

names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

q = np.array([
    -0.07499728251895849,
    -0.40852207209632707,
    0.5053771291311118,
    0.7074413732907877,
    -0.025050892038787225,
    -0.16737470468042062,
])

jids = [ident(J, n) for n in names]
aids = [ident(A, n) for n in names]

qids = [int(m.jnt_qposadr[j]) for j in jids]
dofs = [int(m.jnt_dofadr[j]) for j in jids]

obj_body = ident(B, "b386_object")
obj_geom = ident(G, "b386_object_geom")

free_joint = int(m.body_jntadr[obj_body])
free_q = int(m.jnt_qposadr[free_joint])

assert m.jnt_type[free_joint] == mujoco.mjtJoint.mjJNT_FREE

def geom_name(i):
    return mujoco.mj_id2name(m, G, int(i)) or ""

fixed = {
    i for i in range(m.ngeom)
    if geom_name(i).startswith("fixed_jaw_")
}

moving = {
    i for i in range(m.ngeom)
    if geom_name(i).startswith("moving_jaw_")
}

mujoco.mj_resetData(m, d)

d.qpos[free_q:free_q+3] = [0.32, 0.0, 0.053]
d.qpos[free_q+3:free_q+7] = [1, 0, 0, 0]

d.qpos[qids] = q

for i, aid in enumerate(aids):
    lo, hi = m.actuator_ctrlrange[aid]
    d.ctrl[aid] = np.clip(q[i], lo, hi)

mujoco.mj_forward(m, d)

initial_xyz = d.xpos[obj_body].copy()

def inspect():

    fixed_names = []
    moving_names = []

    fixed_force = 0.0
    moving_force = 0.0

    for i in range(d.ncon):
        c = d.contact[i]

        if c.dist > 0:
            continue

        a, b = int(c.geom1), int(c.geom2)

        if obj_geom not in (a, b):
            continue

        other = b if a == obj_geom else a

        force = np.zeros(6)
        mujoco.mj_contactForce(m, d, i, force)

        normal = abs(float(force[0]))

        if other in fixed:
            fixed_names.append(geom_name(other))
            fixed_force += normal

        if other in moving:
            moving_names.append(geom_name(other))
            moving_force += normal

    return {
        "fixed": sorted(set(fixed_names)),
        "moving": sorted(set(moving_names)),
        "fixed_force": fixed_force,
        "moving_force": moving_force,
    }

def snapshot(step):

    contact = inspect()

    forces = d.actuator_force[aids]
    joint_actuator = d.qfrc_actuator[dofs]
    joint_constraint = d.qfrc_constraint[dofs]

    xyz = d.xpos[obj_body].copy()

    row = {
        "step": step,
        "time": float(d.time),

        "gripper_q": float(d.qpos[qids[5]]),
        "gripper_target": float(d.ctrl[aids[5]]),
        "gripper_error": float(
            d.ctrl[aids[5]] - d.qpos[qids[5]]
        ),
        "gripper_velocity": float(d.qvel[dofs[5]]),

        "gripper_actuator_force": float(forces[5]),
        "gripper_actuator_torque": float(joint_actuator[5]),
        "gripper_constraint_torque": float(joint_constraint[5]),

        "all_joint_q": d.qpos[qids].tolist(),
        "all_joint_velocity": d.qvel[dofs].tolist(),
        "all_actuator_force": forces.tolist(),

        "fixed_contacts": contact["fixed"],
        "moving_contacts": contact["moving"],
        "fixed_force_n": contact["fixed_force"],
        "moving_force_n": contact["moving_force"],

        "object_xyz": xyz.tolist(),
        "object_displacement_mm": float(
            np.linalg.norm(xyz - initial_xyz) * 1000
        ),
    }

    return row

trace = [snapshot(0)]

# Additional object and contact geometry measurements.
rotation_trace = []

def rotation_snapshot(step):
    quat = d.qpos[free_q+3:free_q+7].copy()
    mat = d.xmat[obj_body].reshape(3, 3).copy()

    records = []

    for ci in range(d.ncon):
        c = d.contact[ci]

        a = int(c.geom1)
        b = int(c.geom2)

        if obj_geom not in (a, b):
            continue

        other = b if a == obj_geom else a

        if other not in fixed and other not in moving:
            continue

        force = np.zeros(6)
        mujoco.mj_contactForce(m, d, ci, force)

        records.append({
            "geom": geom_name(other),
            "side": "fixed" if other in fixed else "moving",
            "distance_mm": float(c.dist * 1000),
            "point_xyz": c.pos.tolist(),
            "normal_xyz": c.frame[:3].tolist(),
            "normal_force_n": float(force[0]),
        })

    return {
        "step": step,
        "object_quaternion": quat.tolist(),
        "object_rotation_matrix": mat.tolist(),
        "contacts": records,
    }

rotation_trace.append(rotation_snapshot(0))

print("========== B386.9.181.33 ==========")
print("MUJOCO:", mujoco.__version__)
print("TIMESTEP:", m.opt.timestep)
print("GRIPPER_TARGET:", q[5])

for step in range(1, 201):

    mujoco.mj_step(m, d)

    if not (
        np.isfinite(d.qpos).all()
        and np.isfinite(d.qvel).all()
        and np.isfinite(d.ctrl).all()
    ):
        raise RuntimeError("NONFINITE_STATE")

    row = snapshot(step)
    trace.append(row)
    rotation_trace.append(rotation_snapshot(step))

    if step % 5 == 0:
        print(
            f"STEP={step:03d} "
            f"Q={row['gripper_q']:+.6f} "
            f"TARGET={row['gripper_target']:+.6f} "
            f"ERROR={row['gripper_error']:+.6f} "
            f"QVEL={row['gripper_velocity']:+.6f} "
            f"ACT={row['gripper_actuator_force']:+.5f} "
            f"CONSTRAINT={row['gripper_constraint_torque']:+.5f} "
            f"FIXED={row['fixed_force_n']:.4f} "
            f"MOVING={row['moving_force_n']:.4f}"
        )

report = {
    "scene_hash": EXPECTED_HASH,
    "steps": 200,
    "gripper_target": float(q[5]),
    "initial": trace[0],
    "final": trace[-1],
    "trace": trace,
    "rotation_trace": rotation_trace,
    "physical_grasp_verified": False,
    "ppo_training_ready": False,
    "active_scale": 0.0,
}

path = Path(
    "outputs/b386_mujoco/b386_9_181_35/"
    "object_rotation_contact_report.json"
)

path.write_text(
    json.dumps(report, indent=2, ensure_ascii=False)
)

print("\n========== FINAL VERDICT ==========")
print("INITIAL_GRIPPER_Q:", trace[0]["gripper_q"])
print("FINAL_GRIPPER_Q:", trace[-1]["gripper_q"])
print("FINAL_GRIPPER_ERROR:", trace[-1]["gripper_error"])
print("FINAL_GRIPPER_VELOCITY:", trace[-1]["gripper_velocity"])
print("INITIAL_ACTUATOR_FORCE:", trace[0]["gripper_actuator_force"])
print("FINAL_ACTUATOR_FORCE:", trace[-1]["gripper_actuator_force"])
print("FINAL_FIXED_FORCE:", trace[-1]["fixed_force_n"])
print("FINAL_MOVING_FORCE:", trace[-1]["moving_force_n"])
print("REPORT:", path)
print("PHYSICAL_GRASP_VERIFIED: NO")
print("PPO_TRAINING_READY: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")
print("B386_9_181_33_COMPLETE")
