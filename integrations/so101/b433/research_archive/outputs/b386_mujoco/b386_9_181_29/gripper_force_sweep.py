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
    "b386_9_181_27/contact_preload_report.json"
)

OUT = ROOT / "b386_9_181_29"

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

base_q = np.asarray(candidate["arm_joints_rad"], dtype=float)
base_grip = float(candidate["gripper_rad"])

gripper_aid = aids[-1]

grip_low, grip_high = m.actuator_ctrlrange[gripper_aid]
force_limit = float(m.actuator_forcerange[gripper_aid][1])

# Scan both directions around the current candidate.
offsets = [
    -0.010,
    -0.006,
    -0.003,
    0.000,
    0.003,
    0.006,
    0.010,
    0.015,
]

def inspect():

    fixed_force = 0.0
    moving_force = 0.0

    fixed_names = set()
    moving_names = set()
    robot_bin = set()

    for i in range(d.ncon):

        c = d.contact[i]

        if c.dist > 0:
            continue

        a = int(c.geom1)
        b = int(c.geom2)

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
            if (
                x in bins
                and y != obj_geom
                and int(m.geom_bodyid[y]) != 0
            ):
                robot_bin.add(geom_name(y))

    return {
        "fixed_force": fixed_force,
        "moving_force": moving_force,
        "fixed_geoms": sorted(fixed_names),
        "moving_geoms": sorted(moving_names),
        "robot_bin": sorted(robot_bin),
    }

def run_trial(offset):

    grip = float(np.clip(
        base_grip + offset,
        grip_low,
        grip_high
    ))

    target_q = np.append(base_q, grip)

    mujoco.mj_resetData(m, d)

    d.qpos[free_q:free_q+3] = [0.32, 0.0, 0.053]
    d.qpos[free_q+3:free_q+7] = [1, 0, 0, 0]

    d.qpos[qids] = target_q

    for i, aid in enumerate(aids):
        lo, hi = m.actuator_ctrlrange[aid]
        d.ctrl[aid] = np.clip(target_q[i], lo, hi)

    mujoco.mj_forward(m, d)

    initial_xyz = d.xpos[obj_body].copy()

    initial = inspect()

    dual_steps = 0
    consecutive = 0
    max_consecutive = 0

    max_fixed = initial["fixed_force"]
    max_moving = initial["moving_force"]

    max_actuator = np.zeros(6)
    max_torque = np.zeros(6)

    saturation_steps = np.zeros(6, dtype=int)

    max_displacement = 0.0
    max_linear_speed = 0.0
    max_angular_speed = 0.0

    robot_bin_seen = False

    for step in range(60):

        mujoco.mj_step(m, d)

        assert np.isfinite(d.qpos).all()
        assert np.isfinite(d.qvel).all()
        assert np.isfinite(d.actuator_force).all()

        contact = inspect()

        dual = bool(
            contact["fixed_geoms"]
            and contact["moving_geoms"]
        )

        if dual:
            dual_steps += 1
            consecutive += 1
            max_consecutive = max(
                max_consecutive, consecutive
            )
        else:
            consecutive = 0

        robot_bin_seen |= bool(contact["robot_bin"])

        max_fixed = max(
            max_fixed, contact["fixed_force"]
        )

        max_moving = max(
            max_moving, contact["moving_force"]
        )

        actuator = np.abs(d.actuator_force[aids])
        torque = np.abs(d.qfrc_actuator[dofs])

        max_actuator = np.maximum(max_actuator, actuator)
        max_torque = np.maximum(max_torque, torque)

        for i, aid in enumerate(aids):
            limit = float(m.actuator_forcerange[aid][1])

            if abs(d.actuator_force[aid]) >= limit * 0.995:
                saturation_steps[i] += 1

        xyz = d.xpos[obj_body].copy()

        displacement = float(
            np.linalg.norm(xyz - initial_xyz) * 1000
        )

        linear = float(
            np.linalg.norm(d.qvel[free_dof:free_dof+3])
        )

        angular = float(
            np.linalg.norm(d.qvel[free_dof+3:free_dof+6])
        )

        max_displacement = max(
            max_displacement, displacement
        )

        max_linear_speed = max(
            max_linear_speed, linear
        )

        max_angular_speed = max(
            max_angular_speed, angular
        )

    return {
        "gripper_rad": grip,
        "offset_rad": offset,
        "initial_fixed_force_n": initial["fixed_force"],
        "initial_moving_force_n": initial["moving_force"],
        "max_fixed_force_n": max_fixed,
        "max_moving_force_n": max_moving,
        "dual_contact_steps": dual_steps,
        "max_consecutive_dual": max_consecutive,
        "max_actuator_force": max_actuator.tolist(),
        "max_joint_torque_nm": max_torque.tolist(),
        "saturation_steps": saturation_steps.tolist(),
        "gripper_saturation_steps": int(saturation_steps[-1]),
        "gripper_peak_ratio": float(
            max_actuator[-1] / force_limit
        ),
        "max_displacement_mm": max_displacement,
        "max_linear_speed_mps": max_linear_speed,
        "max_angular_speed_rad_s": max_angular_speed,
        "robot_bin_contact": robot_bin_seen,
    }

print("========== B386.9.181.29 ==========")
print("MUJOCO:", mujoco.__version__)
print("SCENE_HASH: PASS")
print("BASE_GRIPPER:", base_grip)
print("GRIPPER_RANGE:", grip_low, grip_high)
print("MODEL_FORCE_LIMIT:", force_limit)

results = []

for index, offset in enumerate(offsets, 1):

    result = run_trial(offset)
    results.append(result)

    print(
        f"TEST={index}/{len(offsets)} "
        f"GRIP={result['gripper_rad']:.6f} "
        f"FIXED={result['max_fixed_force_n']:.3f}N "
        f"MOVING={result['max_moving_force_n']:.3f}N "
        f"DUAL={result['max_consecutive_dual']}/60 "
        f"GRIPPER_PEAK={result['gripper_peak_ratio']:.3f} "
        f"SATURATION={result['gripper_saturation_steps']} "
        f"DISP={result['max_displacement_mm']:.3f}mm "
        f"ROBOT_BIN={result['robot_bin_contact']}"
    )

screening = [
    r for r in results
    if (
        r["max_consecutive_dual"] >= 20
        and r["gripper_saturation_steps"] == 0
        and not r["robot_bin_contact"]
    )
]

report = {
    "scene_hash": EXPECTED_HASH,
    "base_candidate": candidate,
    "gripper_offsets_rad": offsets,
    "model_gripper_force_limit": force_limit,
    "dynamic_steps_per_candidate": 60,
    "results": results,
    "screening_candidates": screening,
    "screening_is_not_hardware_safety_certification": True,
    "physical_grasp_verified": False,
    "hardware_load_verified": False,
    "full_self_collision_verified": False,
    "ppo_training_ready": False,
    "active_scale": 0.0,
}

path = OUT / "gripper_force_sweep_report.json"
path.write_text(json.dumps(report, indent=2, ensure_ascii=False))

print("\n========== FINAL VERDICT ==========")
print("TESTED_CONFIGURATIONS:", len(results))
print("SCREENING_CANDIDATES:", len(screening))

for r in screening:
    print(
        "CANDIDATE:",
        "GRIP=", round(r["gripper_rad"], 6),
        "DUAL=", r["max_consecutive_dual"],
        "PEAK_RATIO=", round(r["gripper_peak_ratio"], 4),
        "DISP_MM=", round(r["max_displacement_mm"], 4)
    )

print("PHYSICAL_GRASP_VERIFIED: NO")
print("HARDWARE_LOAD_VERIFIED: NO")
print("PPO_TRAINING_READY: NO")
print("ORIGINAL_XML_MODIFIED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")
print("REPORT:", path)
print("B386_9_181_29_COMPLETE")
