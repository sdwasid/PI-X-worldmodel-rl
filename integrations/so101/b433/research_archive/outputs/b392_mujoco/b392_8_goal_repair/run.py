import os
import json
import hashlib
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

OUT = Path("outputs/b392_mujoco/b392_8_goal_repair")
OUT.mkdir(parents=True, exist_ok=True)

SCENE = Path(
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/"
    "scene_b388_1_gap50.xml"
)

SOURCE = Path(
    "outputs/b391_mujoco/"
    "b391_21_3_camera_collision_ablation/"
    "EP56_CONTACT_EXCLUDED/"
    "B391_21_3_EP56_CONTACT_EXCLUDED.json"
)

GOALS = Path(
    "outputs/b391_mujoco/"
    "b391_62_global_collision/"
    "B391_62_RESULTS.json"
)

source = json.loads(SOURCE.read_text())

assert hashlib.sha256(
    SCENE.read_bytes()
).hexdigest() == source["scene_hash"]

records = source["records"]
goals = json.loads(GOALS.read_text())["results"]

goal = next(
    r for r in goals
    if r["frame"] == 119
    and r["seed_height_mm"] == 20
)

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper"
]

jids = [
    mujoco.mj_name2id(
        m,
        mujoco.mjtObj.mjOBJ_JOINT,
        n
    )
    for n in names
]

assert all(j >= 0 for j in jids)

qids = [int(m.jnt_qposadr[j]) for j in jids]

og = mujoco.mj_name2id(
    m,
    mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom"
)

object_body = int(m.geom_bodyid[og])
oj = int(m.body_jntadr[object_body])
oq = int(m.jnt_qposadr[oj])

robot_bodies = {
    int(m.jnt_bodyid[j])
    for j in jids
}

for bid in range(1, m.nbody):
    parent = int(m.body_parentid[bid])

    while parent > 0:
        if parent in robot_bodies:
            robot_bodies.add(bid)
            break
        parent = int(m.body_parentid[parent])

robot_geoms = {
    i for i in range(m.ngeom)
    if int(m.geom_bodyid[i]) in robot_bodies
}

object_geoms = {
    i for i in range(m.ngeom)
    if int(m.geom_bodyid[i]) == object_body
}

def gname(i):
    return (
        mujoco.mj_id2name(
            m,
            mujoco.mjtObj.mjOBJ_GEOM,
            int(i)
        )
        or f"geom_{i}"
    )

tip_geoms = {
    i for i in robot_geoms
    if (
        gname(i).startswith("fixed_jaw_sph_tip")
        or gname(i).startswith("moving_jaw_sph_tip")
    )
}

environment_geoms = (
    set(range(m.ngeom))
    - robot_geoms
    - object_geoms
)

record = records[45]

xyz = np.asarray(
    record["object_xyz"],
    dtype=float
)

quat = np.asarray(
    record["object_quaternion"],
    dtype=float
)
quat /= np.linalg.norm(quat)

def evaluate(q):

    d.qpos[:] = m.qpos0
    d.qpos[qids] = np.deg2rad(q)

    d.qpos[oq:oq+3] = xyz
    d.qpos[oq+3:oq+7] = quat
    d.qvel[:] = 0

    mujoco.mj_forward(m, d)

    env = 0.0
    internal = 0.0
    nonpad = 0.0
    tip = 0.0

    for c in d.contact[:d.ncon]:

        a = int(c.geom1)
        b = int(c.geom2)
        dist = float(c.dist) * 1000

        ar = a in robot_geoms
        br = b in robot_geoms
        ao = a in object_geoms
        bo = b in object_geoms

        if (
            (ar and b in environment_geoms)
            or (br and a in environment_geoms)
        ):
            env = min(env, dist)

        elif ar and br:
            internal = min(internal, dist)

        elif (
            (ar and bo)
            or (br and ao)
        ):
            robot_geom = a if ar else b

            if robot_geom in tip_geoms:
                tip = min(tip, dist)
            else:
                nonpad = min(nonpad, dist)

    # Signed distance from fingertip sphere surfaces
    # to the oriented object box.
    center = d.geom_xpos[og].copy()
    rot = d.geom_xmat[og].reshape(3, 3)
    half = m.geom_size[og].copy()

    gaps = []

    for gid in sorted(tip_geoms):

        p = d.geom_xpos[gid]
        local = rot.T @ (p - center)

        outside = np.maximum(
            np.abs(local) - half,
            0.0
        )

        outside_distance = np.linalg.norm(outside)

        inside = min(
            float(np.max(np.abs(local) - half)),
            0.0
        )

        signed = outside_distance + inside

        gap = (
            signed - float(m.geom_size[gid][0])
        ) * 1000

        gaps.append(float(gap))

    min_abs_tip_gap = min(
        (abs(g) for g in gaps),
        default=float("inf")
    )

    valid = (
        env >= -0.05
        and internal >= -0.05
        and nonpad >= -0.05
        and min_abs_tip_gap <= 5.0
    )

    return {
        "valid": bool(valid),
        "environment_mm": float(env),
        "internal_mm": float(internal),
        "nonpad_mm": float(nonpad),
        "tip_contact_mm": float(tip),
        "min_abs_tip_gap_mm": float(min_abs_tip_gap),
        "tip_gaps_mm": gaps
    }

q0 = np.asarray(
    goal["after"]["q_deg"],
    dtype=float
)

q0[5] = 45.0

rng = np.random.default_rng(3928)

candidates = []

def try_candidate(q):

    result = evaluate(q)

    if not result["valid"]:
        return

    delta = q[:5] - q0[:5]

    score = (
        float(np.linalg.norm(delta))
        + 0.1 * result["min_abs_tip_gap_mm"]
    )

    candidates.append({
        "q_deg": q.tolist(),
        "delta_deg": delta.tolist(),
        "score": score,
        "evaluation": result
    })

print("=" * 76)
print("B392.8 MINIMUM GOAL REPAIR")
print("=" * 76)

baseline = evaluate(q0)

print("BASELINE:", baseline)

# Deterministic one-joint perturbations.
for joint in range(5):
    for delta in np.linspace(-2, 2, 81):

        q = q0.copy()
        q[joint] += delta

        try_candidate(q)

# Random local multi-joint perturbations.
for _ in range(5000):

    q = q0.copy()

    q[:5] += rng.uniform(
        -2.0,
        2.0,
        size=5
    )

    try_candidate(q)

candidates.sort(
    key=lambda x: x["score"]
)

best = candidates[0] if candidates else None

print("\n========== SUMMARY ==========")
print("VALID_CANDIDATES:", len(candidates))

if best:
    print("BEST_Q_DEG:", best["q_deg"])
    print("BEST_DELTA_DEG:", best["delta_deg"])
    print("BEST_SCORE:", best["score"])
    print("BEST_EVALUATION:", best["evaluation"])
else:
    print("BEST_Q_DEG: NONE")

output = OUT / "B392_8_RESULTS.json"

output.write_text(
    json.dumps({
        "stage": "B392.8",
        "baseline": baseline,
        "valid_candidate_count": len(candidates),
        "best": best,
        "top_candidates": candidates[:20],
        "path_verified": False,
        "dynamic_grasp_verified": False,
        "hardware_connected": False,
        "torque_enabled": False,
        "active_scale": 0.0
    }, indent=2, ensure_ascii=False)
)

print("RESULT_FILE:", output)

print("\n========== SAFETY ==========")
print("SOURCE_XML_MODIFIED=NO")
print("HARDWARE_CONNECTED=NO")
print("TORQUE_ENABLE=NO")
print("ACTIVE_SCALE=0.0")

print("\nB392.8 COMPLETE")
