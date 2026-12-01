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

OUT = ROOT / "b386_9_181_25"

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

obj_body = ident(B, "b386_object")
obj_geom = ident(G, "b386_object_geom")

free_joint = int(m.body_jntadr[obj_body])
assert m.jnt_type[free_joint] == mujoco.mjtJoint.mjJNT_FREE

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

mujoco.mj_resetData(m, d)

d.qpos[free_q:free_q+3] = [0.32, 0.0, 0.053]
d.qpos[free_q+3:free_q+7] = [1, 0, 0, 0]

d.qpos[qids[:5]] = q
d.qpos[qids[5]] = grip

for i, aid in enumerate(aids):
    lo, hi = m.actuator_ctrlrange[aid]
    d.ctrl[aid] = np.clip(d.qpos[qids[i]], lo, hi)

mujoco.mj_forward(m, d)

initial_xyz = d.xpos[obj_body].copy()

def inspect():
    f = []
    mv = []
    rb = []

    ff = 0.0
    mf = 0.0

    for i in range(d.ncon):
        c = d.contact[i]

        if c.dist > 0:
            continue

        a, b = int(c.geom1), int(c.geom2)

        if obj_geom in (a, b):
            other = b if a == obj_geom else a

            force = np.zeros(6)
            mujoco.mj_contactForce(m, d, i, force)
            normal = abs(float(force[0]))

            if other in fixed:
                f.append(geom_name(other))
                ff += normal

            if other in moving:
                mv.append(geom_name(other))
                mf += normal

        for x, y in ((a, b), (b, a)):
            if x in bins and y != obj_geom:
                if int(m.geom_bodyid[y]) != 0:
                    rb.append(geom_name(y))

    return (
        sorted(set(f)),
        sorted(set(mv)),
        sorted(set(rb)),
        ff,
        mf,
    )

initial = inspect()

fixed_seen = False
moving_seen = False
dual_steps = 0
consecutive = 0
max_consecutive = 0
max_fixed_force = 0.0
max_moving_force = 0.0
max_speed = 0.0
max_displacement = 0.0

previous_state = (
    bool(initial[0]),
    bool(initial[1]),
)

transitions = []
trace = []

print("========== B386.9.181.25 ==========")
print("MUJOCO:", mujoco.__version__)
print("SCENE_HASH: PASS")
print("INITIAL_FIXED:", initial[0])
print("INITIAL_MOVING:", initial[1])
print("INITIAL_FORCE_N:", initial[3:5])

for step in range(150):

    mujoco.mj_step(m, d)

    if not (
        np.isfinite(d.qpos).all()
        and np.isfinite(d.qvel).all()
        and np.isfinite(d.ctrl).all()
    ):
        raise RuntimeError("NONFINITE_STATE")

    f, mv, rb, ff, mf = inspect()

    fixed_seen |= bool(f)
    moving_seen |= bool(mv)

    state = (bool(f), bool(mv))

    if state != previous_state:
        transitions.append({
            "step": step + 1,
            "fixed": state[0],
            "moving": state[1],
        })
        previous_state = state

    if f and mv:
        dual_steps += 1
        consecutive += 1
        max_consecutive = max(
            max_consecutive, consecutive
        )
    else:
        consecutive = 0

    xyz = d.xpos[obj_body].copy()

    displacement = float(
        np.linalg.norm(xyz - initial_xyz) * 1000
    )

    speed = float(
        np.linalg.norm(d.qvel[free_dof:free_dof+3])
    )

    max_displacement = max(max_displacement, displacement)
    max_speed = max(max_speed, speed)

    max_fixed_force = max(max_fixed_force, ff)
    max_moving_force = max(max_moving_force, mf)

    row = {
        "step": step + 1,
        "fixed_contacts": f,
        "moving_contacts": mv,
        "robot_bin_contacts": rb,
        "fixed_force_n": ff,
        "moving_force_n": mf,
        "object_xyz": xyz.tolist(),
        "object_displacement_mm": displacement,
        "object_linear_speed_mps": speed,
        "dual_contact": bool(f and mv),
    }

    trace.append(row)

    if (step + 1) % 5 == 0:
        print(
            f"STEP={step+1:03d} "
            f"FIXED={bool(f)} "
            f"MOVING={bool(mv)} "
            f"DUAL={bool(f and mv)} "
            f"F_FORCE={ff:.4f}N "
            f"M_FORCE={mf:.4f}N "
            f"DISP={displacement:.4f}mm"
        )

    if rb:
        print("ROBOT_BIN_CONTACT:", rb)

report = {
    "scene_hash": EXPECTED_HASH,
    "candidate": candidate,
    "steps": 150,
    "fixed_contact_seen": fixed_seen,
    "moving_contact_seen": moving_seen,
    "dual_contact_steps": dual_steps,
    "max_consecutive_dual_steps": max_consecutive,
    "max_fixed_force_n": max_fixed_force,
    "max_moving_force_n": max_moving_force,
    "max_object_displacement_mm": max_displacement,
    "max_object_linear_speed_mps": max_speed,
    "transitions": transitions,
    "trace": trace,
    "physical_grasp_verified": False,
    "full_self_collision_verified": False,
    "ppo_training_ready": False,
    "active_scale": 0.0,
}

path = OUT / "contact_stability_report.json"

path.write_text(
    json.dumps(report, indent=2, ensure_ascii=False)
)

print("\n========== FINAL VERDICT ==========")
print("FIXED_CONTACT_SEEN:", fixed_seen)
print("MOVING_CONTACT_SEEN:", moving_seen)
print("DUAL_CONTACT_STEPS:", dual_steps)
print("MAX_CONSECUTIVE_DUAL:", max_consecutive)
print("MAX_FIXED_FORCE_N:", max_fixed_force)
print("MAX_MOVING_FORCE_N:", max_moving_force)
print("MAX_OBJECT_DISPLACEMENT_MM:", max_displacement)
print("MAX_OBJECT_SPEED_MPS:", max_speed)
print("CONTACT_TRANSITIONS:", transitions)
print("PHYSICAL_GRASP_VERIFIED: NO")
print("PPO_TRAINING_READY: NO")
print("ORIGINAL_XML_MODIFIED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")
print("REPORT:", path)
print("B386_9_181_25_COMPLETE")
