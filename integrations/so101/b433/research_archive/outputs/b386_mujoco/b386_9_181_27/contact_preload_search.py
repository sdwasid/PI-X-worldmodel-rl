import os
import json
import hashlib
import itertools

from pathlib import Path

import numpy as np
import mujoco

ROOT = Path("outputs/b386_mujoco")

SCENE = ROOT / (
    "b386_9_84/scene_v15_shifted_wall/"
    "scene_b386_act70_visual_v15_shifted_wall.xml"
)

SOURCE = ROOT / (
    "b386_9_181_24/dual_contact_report.json"
)

OUT = ROOT / "b386_9_181_27"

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
base = source["candidate"]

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

base_q = np.asarray(base["arm_joints_rad"], dtype=float)
base_grip = float(base["gripper_rad"])

# Five arm joints: local +/- 0.5 degree search.
offsets = np.deg2rad([-0.5, 0.0, 0.5])

# Gripper: respect its actual joint limits.
grip_lo, grip_hi = m.jnt_range[jids[5]]

grip_values = sorted(set(
    float(np.clip(base_grip + x, grip_lo, grip_hi))
    for x in np.deg2rad([-0.5, 0.0, 0.5])
))

def inspect():
    f, mv, rb = set(), set(), set()
    ff, mf = 0.0, 0.0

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
                f.add(geom_name(other))
                ff += normal

            if other in moving:
                mv.add(geom_name(other))
                mf += normal

        for x, y in ((a, b), (b, a)):
            if (
                x in bins
                and y != obj_geom
                and int(m.geom_bodyid[y]) not in (0, obj_body)
            ):
                rb.add(geom_name(y))

    return f, mv, rb, ff, mf

results = []

static_dual = 0
tested = 0

print("========== B386.9.181.27 ==========")
print("MUJOCO:", mujoco.__version__)
print("SCENE_HASH: PASS")
print("BASE_GRIPPER:", base_grip)
print("GRIPPER_SEARCH:", grip_values)
print("ARM_OFFSET_DEG: [-0.5, 0, 0.5]")

combinations = list(itertools.product(offsets, repeat=5))

for index, delta in enumerate(combinations):

    q = base_q + np.asarray(delta)

    valid = True

    for i, jid in enumerate(jids[:5]):
        lo, hi = m.jnt_range[jid]
        if q[i] < lo or q[i] > hi:
            valid = False

    if not valid:
        continue

    for grip in grip_values:

        tested += 1

        mujoco.mj_resetData(m, d)

        d.qpos[free_q:free_q+3] = [0.32, 0.0, 0.053]
        d.qpos[free_q+3:free_q+7] = [1, 0, 0, 0]

        d.qpos[qids[:5]] = q
        d.qpos[qids[5]] = grip

        for i, aid in enumerate(aids):
            lo, hi = m.actuator_ctrlrange[aid]
            d.ctrl[aid] = np.clip(
                d.qpos[qids[i]], lo, hi
            )

        mujoco.mj_forward(m, d)

        initial = inspect()

        if not (initial[0] and initial[1]):
            continue

        static_dual += 1

        initial_xyz = d.xpos[obj_body].copy()

        dual_steps = 0
        consecutive = 0
        max_consecutive = 0

        max_fixed_force = 0.0
        max_moving_force = 0.0
        best_balanced_force = 0.0

        max_displacement = 0.0
        robot_bin_seen = False

        for step in range(60):

            mujoco.mj_step(m, d)

            if not (
                np.isfinite(d.qpos).all()
                and np.isfinite(d.qvel).all()
            ):
                raise RuntimeError("NONFINITE_STATE")

            f, mv, rb, ff, mf = inspect()

            robot_bin_seen |= bool(rb)

            if f and mv:
                dual_steps += 1
                consecutive += 1
                max_consecutive = max(
                    max_consecutive, consecutive
                )

                best_balanced_force = max(
                    best_balanced_force,
                    min(ff, mf)
                )
            else:
                consecutive = 0

            max_fixed_force = max(max_fixed_force, ff)
            max_moving_force = max(max_moving_force, mf)

            xyz = d.xpos[obj_body].copy()

            displacement = float(
                np.linalg.norm(xyz - initial_xyz) * 1000
            )

            max_displacement = max(
                max_displacement, displacement
            )

        results.append({
            "arm_joints_rad": q.tolist(),
            "gripper_rad": grip,
            "initial_fixed": sorted(initial[0]),
            "initial_moving": sorted(initial[1]),
            "initial_fixed_force_n": initial[3],
            "initial_moving_force_n": initial[4],
            "dual_contact_steps": dual_steps,
            "max_consecutive_dual": max_consecutive,
            "max_fixed_force_n": max_fixed_force,
            "max_moving_force_n": max_moving_force,
            "best_balanced_force_n": best_balanced_force,
            "max_displacement_mm": max_displacement,
            "robot_bin_contact": robot_bin_seen,
        })

    if (index + 1) % 50 == 0:
        print(
            f"SEARCH={index+1}/{len(combinations)} "
            f"STATIC_DUAL={static_dual} "
            f"DYNAMIC_CANDIDATES={len(results)}"
        )

results.sort(
    key=lambda x: (
        not x["robot_bin_contact"],
        x["max_consecutive_dual"],
        x["dual_contact_steps"],
        x["best_balanced_force_n"],
        -x["max_displacement_mm"],
    ),
    reverse=True,
)

report = {
    "scene_hash": EXPECTED_HASH,
    "base_candidate": base,
    "tested_configurations": tested,
    "static_dual_candidates": static_dual,
    "dynamic_candidates": len(results),
    "dynamic_steps_per_candidate": 60,
    "top_candidates": results[:20],
    "stable_dual_contact_threshold_steps": 20,
    "stable_dual_contact_found": any(
        x["max_consecutive_dual"] >= 20
        and not x["robot_bin_contact"]
        for x in results
    ),
    "physical_grasp_verified": False,
    "full_self_collision_verified": False,
    "ppo_training_ready": False,
    "active_scale": 0.0,
}

path = OUT / "contact_preload_report.json"

path.write_text(
    json.dumps(report, indent=2, ensure_ascii=False)
)

print("\n========== TOP 10 CANDIDATES ==========")

for rank, item in enumerate(results[:10], 1):
    print(
        f"RANK={rank:02d} "
        f"DUAL={item['dual_contact_steps']}/60 "
        f"CONSECUTIVE={item['max_consecutive_dual']} "
        f"BALANCED_FORCE={item['best_balanced_force_n']:.6f}N "
        f"DISP={item['max_displacement_mm']:.4f}mm "
        f"ROBOT_BIN={item['robot_bin_contact']}"
    )

print("\n========== FINAL VERDICT ==========")
print("TESTED_CONFIGURATIONS:", tested)
print("STATIC_DUAL_CANDIDATES:", static_dual)
print("DYNAMIC_CANDIDATES:", len(results))
print(
    "STABLE_DUAL_CONTACT_FOUND:",
    report["stable_dual_contact_found"]
)
print("PHYSICAL_GRASP_VERIFIED: NO")
print("PPO_TRAINING_READY: NO")
print("ORIGINAL_XML_MODIFIED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")
print("REPORT:", path)
print("B386_9_181_27_COMPLETE")
