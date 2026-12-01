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

SOURCE = ROOT / (
    "b386_9_181_24/dual_contact_report.json"
)

OUT = ROOT / "b386_9_181_26"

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
candidate = source["candidate"]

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

def name(i):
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
assert m.jnt_type[free_joint] == mujoco.mjtJoint.mjJNT_FREE

free_q = int(m.jnt_qposadr[free_joint])
free_dof = int(m.jnt_dofadr[free_joint])

fixed = {
    i for i in range(m.ngeom)
    if name(i).startswith("fixed_jaw_")
}

moving = {
    i for i in range(m.ngeom)
    if name(i).startswith("moving_jaw_")
}

bins = {
    i for i in range(m.ngeom)
    if name(i).startswith("b386_visual_bin")
}

q = np.asarray(candidate["arm_joints_rad"], dtype=float)
grip = float(candidate["gripper_rad"])

mujoco.mj_resetData(m, d)

d.qpos[free_q:free_q+3] = [0.32, 0.0, 0.053]
d.qpos[free_q+3:free_q+7] = [1, 0, 0, 0]

d.qpos[qids[:5]] = q
d.qpos[qids[5]] = grip

for i, aid in enumerate(aids):
    lo, hi = m.actuator_ctrlrange[aid]
    d.ctrl[aid] = np.clip(d.qpos[qids[i]], lo, hi)

target = d.ctrl.copy()

mujoco.mj_forward(m, d)

initial_xyz = d.xpos[obj_body].copy()
initial_q = d.qpos[qids].copy()

def inspect():
    f, mv, rb = [], [], []
    contacts = []

    for i in range(d.ncon):
        c = d.contact[i]

        a, b = int(c.geom1), int(c.geom2)

        force = np.zeros(6)
        mujoco.mj_contactForce(m, d, i, force)

        if obj_geom in (a, b):
            other = b if a == obj_geom else a

            row = {
                "geom": name(other),
                "distance_mm": float(c.dist * 1000),
                "normal_force_n": abs(float(force[0])),
            }

            contacts.append(row)

            if other in fixed:
                f.append(name(other))

            if other in moving:
                mv.append(name(other))

        for x, y in ((a, b), (b, a)):
            if x in bins and int(m.geom_bodyid[y]) != 0:
                rb.append(name(y))

    return sorted(set(f)), sorted(set(mv)), sorted(set(rb)), contacts

initial = inspect()

print("========== INITIAL STATE ==========")
print("INITIAL_FIXED:", initial[0])
print("INITIAL_MOVING:", initial[1])
print("INITIAL_CONTACTS:", initial[3])
print("INITIAL_Q:", initial_q.tolist())
print("TARGET_Q:", target.tolist())

trace = []

max_joint_error = np.zeros(6)
max_joint_velocity = np.zeros(6)
max_displacement = 0.0
dual_steps = 0
first_loss = None

for step in range(1, 31):

    mujoco.mj_step(m, d)

    if not (
        np.isfinite(d.qpos).all()
        and np.isfinite(d.qvel).all()
        and np.isfinite(d.ctrl).all()
    ):
        raise RuntimeError("NONFINITE_STATE")

    f, mv, rb, contacts = inspect()

    current_q = d.qpos[qids].copy()
    current_v = d.qvel[dofs].copy()

    error = current_q - target

    max_joint_error = np.maximum(
        max_joint_error, np.abs(error)
    )

    max_joint_velocity = np.maximum(
        max_joint_velocity, np.abs(current_v)
    )

    xyz = d.xpos[obj_body].copy()

    displacement = float(
        np.linalg.norm(xyz - initial_xyz) * 1000
    )

    speed = float(
        np.linalg.norm(d.qvel[free_dof:free_dof+3])
    )

    dual = bool(f and mv)

    if dual:
        dual_steps += 1
    elif first_loss is None:
        first_loss = step

    max_displacement = max(
        max_displacement, displacement
    )

    row = {
        "step": step,
        "fixed": f,
        "moving": mv,
        "robot_bin": rb,
        "contacts": contacts,
        "joint_position": current_q.tolist(),
        "joint_target": target.tolist(),
        "joint_error": error.tolist(),
        "joint_velocity": current_v.tolist(),
        "object_xyz": xyz.tolist(),
        "object_displacement_mm": displacement,
        "object_speed_mps": speed,
        "dual_contact": dual,
    }

    trace.append(row)

    print(
        f"STEP={step:02d} "
        f"DUAL={dual} "
        f"FIXED={bool(f)} "
        f"MOVING={bool(mv)} "
        f"MAX_Q_ERROR={np.max(np.abs(error)):.6f} "
        f"MAX_Q_VEL={np.max(np.abs(current_v)):.6f} "
        f"OBJECT_SPEED={speed:.6f} "
        f"DISP={displacement:.4f}mm"
    )

report = {
    "scene_hash": EXPECTED_HASH,
    "candidate": candidate,
    "initial_contacts": initial[3],
    "first_contact_loss_step": first_loss,
    "dual_contact_steps": dual_steps,
    "max_joint_error_rad": max_joint_error.tolist(),
    "max_joint_velocity_rad_s": max_joint_velocity.tolist(),
    "max_object_displacement_mm": max_displacement,
    "trace": trace,
    "physical_grasp_verified": False,
    "ppo_training_ready": False,
    "active_scale": 0.0,
}

path = OUT / "contact_loss_diagnostic.json"

path.write_text(
    json.dumps(report, indent=2, ensure_ascii=False)
)

print("\n========== FINAL VERDICT ==========")
print("FIRST_CONTACT_LOSS_STEP:", first_loss)
print("DUAL_CONTACT_STEPS:", dual_steps)
print("MAX_JOINT_ERROR_RAD:", max_joint_error.tolist())
print("MAX_JOINT_VELOCITY:", max_joint_velocity.tolist())
print("MAX_OBJECT_DISPLACEMENT_MM:", max_displacement)
print("PHYSICAL_GRASP_VERIFIED: NO")
print("PPO_TRAINING_READY: NO")
print("XML_MODIFIED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")
print("REPORT:", path)
print("B386_9_181_26_COMPLETE")
