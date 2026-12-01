import os
import json
import hashlib
import numpy as np
import mujoco
from pathlib import Path

ROOT = Path("outputs/b386_mujoco")
OUT = ROOT / "b386_9_181_24"

SCENE = ROOT / (
    "b386_9_84/scene_v15_shifted_wall/"
    "scene_b386_act70_visual_v15_shifted_wall.xml"
)

SOURCE = ROOT / (
    "b386_9_181_21/refined_grasp_pose_report.json"
)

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
base = source["best_nonpenetrating"]

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

J = mujoco.mjtObj.mjOBJ_JOINT
A = mujoco.mjtObj.mjOBJ_ACTUATOR
G = mujoco.mjtObj.mjOBJ_GEOM
B = mujoco.mjtObj.mjOBJ_BODY

def ident(kind, name):
    i = int(mujoco.mj_name2id(m, kind, name))
    if i < 0:
        raise RuntimeError("MISSING: " + name)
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

assert free_joint >= 0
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

assert fixed and moving and bins

base_q = np.asarray(base["arm_joints_rad"], dtype=float)
limits = np.asarray([m.actuator_ctrlrange[a] for a in aids])

def reset(q, grip):
    mujoco.mj_resetData(m, d)

    d.qpos[free_q:free_q+3] = [0.32, 0.0, 0.053]
    d.qpos[free_q+3:free_q+7] = [1, 0, 0, 0]

    d.qpos[qids[:5]] = q
    d.qpos[qids[5]] = grip

    for i, aid in enumerate(aids):
        lo, hi = m.actuator_ctrlrange[aid]
        d.ctrl[aid] = np.clip(d.qpos[qids[i]], lo, hi)

    mujoco.mj_forward(m, d)

def gaps():
    fg = min(
        mujoco.mj_geomDistance(
            m, d, obj_geom, gid, 1.0, np.zeros(6)
        ) * 1000
        for gid in fixed
    )

    mg = min(
        mujoco.mj_geomDistance(
            m, d, obj_geom, gid, 1.0, np.zeros(6)
        ) * 1000
        for gid in moving
    )

    return float(fg), float(mg)

def contacts():
    f, mv, rb = [], [], []

    for i in range(d.ncon):
        c = d.contact[i]

        if c.dist > 0:
            continue

        a, b = int(c.geom1), int(c.geom2)

        if obj_geom in (a, b):
            other = b if a == obj_geom else a

            if other in fixed:
                f.append(geom_name(other))

            if other in moving:
                mv.append(geom_name(other))

        for x, y in ((a, b), (b, a)):
            if x in bins and y != obj_geom:
                if int(m.geom_bodyid[y]) != 0:
                    rb.append(geom_name(y))

    return sorted(set(f)), sorted(set(mv)), sorted(set(rb))

rng = np.random.default_rng(38618124)

low, high = m.actuator_ctrlrange[aids[5]]

candidates = []
best = None

print("========== B386.9.181.24 ==========")
print("MUJOCO:", mujoco.__version__)
print("SCENE_HASH: PASS")
print("FIXED_GEOMS:", len(fixed))
print("MOVING_GEOMS:", len(moving))
print("SEARCH_BUDGET: 12000")

for i in range(12000):

    if i == 0:
        q = base_q.copy()
        grip = float(base["gripper_angle_rad"])
    else:
        scale = rng.choice([0.002, 0.005, 0.01, 0.015])
        q = base_q + rng.normal(0, scale, 5)
        grip = float(rng.uniform(low, min(low + 0.06, high)))

    if np.any(q < limits[:5, 0]) or np.any(q > limits[:5, 1]):
        continue

    reset(q, grip)

    fg, mg = gaps()
    f, mv, rb = contacts()

    record = {
        "arm_joints_rad": q.tolist(),
        "gripper_rad": grip,
        "fixed_gap_mm": fg,
        "moving_gap_mm": mg,
        "fixed_contacts": f,
        "moving_contacts": mv,
        "robot_bin_contacts": rb,
        "dual_contact": bool(f and mv),
        "score": abs(fg) + abs(mg),
    }

    if best is None or record["score"] < best["score"]:
        best = record

    if f and mv and not rb:
        candidates.append(record)

    if i % 2000 == 0:
        print(
            f"SEARCH={i}/12000 "
            f"FIXED={fg:.3f}mm "
            f"MOVING={mg:.3f}mm "
            f"DUAL={bool(f and mv)}"
        )

print("\n========== SEARCH RESULTS ==========")
print("DUAL_CONTACT_CANDIDATES:", len(candidates))

if candidates:
    candidates.sort(key=lambda x: x["score"])
    selected = candidates[0]

    print("SELECTED:", selected)

    reset(
        np.asarray(selected["arm_joints_rad"]),
        selected["gripper_rad"]
    )

    initial = d.xpos[obj_body].copy()

    fixed_seen = False
    moving_seen = False
    dual_count = 0
    consecutive = 0
    max_consecutive = 0
    stop_reason = None

    for step in range(150):
        mujoco.mj_step(m, d)

        if not (
            np.isfinite(d.qpos).all()
            and np.isfinite(d.qvel).all()
        ):
            stop_reason = "NONFINITE_STATE"
            break

        f, mv, rb = contacts()

        fixed_seen |= bool(f)
        moving_seen |= bool(mv)

        if f and mv:
            dual_count += 1
            consecutive += 1
            max_consecutive = max(max_consecutive, consecutive)
        else:
            consecutive = 0

        if rb:
            stop_reason = "ROBOT_BIN_CONTACT"
            break

    report = {
        "candidate": selected,
        "dynamic_steps": step + 1,
        "fixed_contact_seen": fixed_seen,
        "moving_contact_seen": moving_seen,
        "dual_contact_steps": dual_count,
        "max_consecutive_dual_steps": max_consecutive,
        "object_displacement_mm": float(
            np.linalg.norm(d.xpos[obj_body] - initial) * 1000
        ),
        "stop_reason": stop_reason,
        "physical_grasp_verified": False,
        "full_self_collision_verified": False,
        "ppo_training_ready": False,
        "active_scale": 0.0,
    }

else:
    report = {
        "best_near_candidate": best,
        "dual_contact_candidates": 0,
        "stop_reason": "NO_STATIC_DUAL_CONTACT",
        "physical_grasp_verified": False,
        "ppo_training_ready": False,
        "active_scale": 0.0,
    }

path = OUT / "dual_contact_report.json"
path.write_text(json.dumps(report, indent=2, ensure_ascii=False))

print("\n========== FINAL VERDICT ==========")
print("DUAL_CONTACT_CANDIDATES:", len(candidates))

if candidates:
    print("FIXED_CONTACT:", report["fixed_contact_seen"])
    print("MOVING_CONTACT:", report["moving_contact_seen"])
    print("DUAL_CONTACT_STEPS:", report["dual_contact_steps"])
    print("MAX_CONSECUTIVE:", report["max_consecutive_dual_steps"])
    print("OBJECT_DISPLACEMENT_MM:", report["object_displacement_mm"])
else:
    print("BEST_NEAR_CANDIDATE:", best)

print("PHYSICAL_GRASP_VERIFIED: NO")
print("PPO_TRAINING_READY: NO")
print("ORIGINAL_XML_MODIFIED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")
print("REPORT:", path)
print("B386_9_181_24_COMPLETE")
