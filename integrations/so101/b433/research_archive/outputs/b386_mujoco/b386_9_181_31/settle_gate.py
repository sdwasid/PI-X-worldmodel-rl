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

OUT = ROOT / "b386_9_181_31"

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

def ident(kind, name):
    i = int(mujoco.mj_name2id(m, kind, name))
    assert i >= 0, name
    return i

J = mujoco.mjtObj.mjOBJ_JOINT
A = mujoco.mjtObj.mjOBJ_ACTUATOR
G = mujoco.mjtObj.mjOBJ_GEOM
B = mujoco.mjtObj.mjOBJ_BODY

jids = [ident(J, n) for n in names]
aids = [ident(A, n) for n in names]
qids = [int(m.jnt_qposadr[j]) for j in jids]

obj_body = ident(B, "b386_object")
obj_geom = ident(G, "b386_object_geom")
site = ident(mujoco.mjtObj.mjOBJ_SITE, "gripperframe")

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

bins = {
    i for i in range(m.ngeom)
    if geom_name(i).startswith("b386_visual_bin")
}

walls = {
    i for i in bins
    if any(x in geom_name(i) for x in
           ("_left", "_right", "_near", "_far"))
}

# Initialize object in Bin1.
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

    f, mv, rb, wall = [], [], [], []
    ff, mf = 0.0, 0.0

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

            if other in walls:
                wall.append(geom_name(other))

        for x, y in ((a, b), (b, a)):
            if x in bins and int(m.geom_bodyid[y]) != 0:
                if y != obj_geom:
                    rb.append(geom_name(y))

    return sorted(set(f)), sorted(set(mv)), sorted(set(rb)), sorted(set(wall)), ff, mf

def object_velocity():
    vel = np.zeros(6)
    mujoco.mj_objectVelocity(
        m, d,
        mujoco.mjtObj.mjOBJ_BODY,
        obj_body,
        vel,
        0
    )
    return float(np.linalg.norm(vel[3:])), float(np.linalg.norm(vel[:3]))

trace = []
max_force = np.zeros(6)
saturation = np.zeros(6, dtype=int)

print("========== B386.9.181.31 ==========")
print("MUJOCO:", mujoco.__version__)
print("SCENE_HASH: PASS")
print("HOLD_DURATION: 1.0 SECOND")
print("GRIPPER_RAD:", q[5])

for step in range(200):

    mujoco.mj_step(m, d)

    if not (
        np.isfinite(d.qpos).all()
        and np.isfinite(d.qvel).all()
        and np.isfinite(d.ctrl).all()
    ):
        raise RuntimeError("NONFINITE_STATE")

    f, mv, rb, wall, ff, mf = inspect()

    linear, angular = object_velocity()

    xyz = d.xpos[obj_body].copy()

    displacement = float(
        np.linalg.norm(xyz - initial_xyz) * 1000
    )

    forces = np.abs(d.actuator_force[aids])

    max_force = np.maximum(max_force, forces)

    for i, aid in enumerate(aids):
        if m.actuator_forcelimited[aid]:
            limit = max(abs(m.actuator_forcerange[aid]))
            if forces[i] >= limit * 0.995:
                saturation[i] += 1

    trace.append({
        "step": step + 1,
        "fixed": bool(f),
        "moving": bool(mv),
        "dual": bool(f and mv),
        "robot_bin": bool(rb),
        "object_wall": bool(wall),
        "fixed_force_n": ff,
        "moving_force_n": mf,
        "linear_speed_mps": linear,
        "angular_speed_rad_s": angular,
        "displacement_mm": displacement,
        "actuator_force": forces.tolist(),
    })

    if (step + 1) % 20 == 0:
        print(
            f"STEP={step+1:03d} "
            f"DUAL={bool(f and mv)} "
            f"LINEAR={linear:.5f} "
            f"ANGULAR={angular:.5f} "
            f"DISP={displacement:.4f}mm "
            f"ROBOT_BIN={bool(rb)}"
        )

last = trace[-20:]

last_dual = all(x["dual"] for x in last)
last_linear = max(x["linear_speed_mps"] for x in last)
last_angular = max(x["angular_speed_rad_s"] for x in last)
last_disp = max(x["displacement_mm"] for x in last)

robot_bin = any(x["robot_bin"] for x in trace)
object_wall = any(x["object_wall"] for x in trace)

linear_max = max(x["linear_speed_mps"] for x in trace)
angular_max = max(x["angular_speed_rad_s"] for x in trace)
displacement_max = max(x["displacement_mm"] for x in trace)

stable = (
    last_dual
    and last_linear < 0.02
    and last_angular < 0.5
    and last_disp < 5.0
    and not robot_bin
    and not object_wall
    and not np.any(saturation)
)

report = {
    "scene_hash": EXPECTED_HASH,
    "steps": 200,
    "gripper_rad": float(q[5]),
    "dual_contact_last_20": last_dual,
    "last_20_max_linear_speed": last_linear,
    "last_20_max_angular_speed": last_angular,
    "max_linear_speed": linear_max,
    "max_angular_speed": angular_max,
    "max_displacement_mm": displacement_max,
    "max_actuator_force": max_force.tolist(),
    "saturation_steps": saturation.tolist(),
    "robot_bin_contact": robot_bin,
    "object_wall_contact": object_wall,
    "stable_hold_pass": stable,
    "physical_grasp_verified": False,
    "ppo_training_ready": False,
    "active_scale": 0.0,
    "trace": trace,
}

path = OUT / "settle_gate_report.json"
path.write_text(json.dumps(report, indent=2, ensure_ascii=False))

print("\n========== FINAL VERDICT ==========")
print("DUAL_CONTACT_LAST_20:", last_dual)
print("LAST_LINEAR_SPEED:", last_linear)
print("LAST_ANGULAR_SPEED:", last_angular)
print("MAX_DISPLACEMENT_MM:", displacement_max)
print("ACTUATOR_SATURATION:", saturation.tolist())
print("ROBOT_BIN_CONTACT:", robot_bin)
print("OBJECT_WALL_CONTACT:", object_wall)
print("STABLE_HOLD_PASS:", stable)
print("PHYSICAL_GRASP_VERIFIED: NO")
print("PPO_TRAINING_READY: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")
print("REPORT:", path)
print("B386_9_181_31_COMPLETE")
