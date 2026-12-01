import os
import json
from pathlib import Path

import numpy as np
import mujoco
from scipy.optimize import minimize

assert os.environ.get("ACTIVE_SCALE") == "0.0"

OUT = Path("outputs/b392_mujoco/b392_19_height_constrained")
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

DYNAMIC = Path(
    "outputs/b392_mujoco/"
    "b392_15_dynamic/"
    "B392_15_RESULTS.json"
)

source = json.loads(SOURCE.read_text())
dynamic = json.loads(DYNAMIC.read_text())

assert dynamic["summary"]["passed"]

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
        name
    )
    for name in names
]

qids = [
    int(m.jnt_qposadr[j])
    for j in jids
]

limits = np.rad2deg(
    np.array([
        m.jnt_range[j]
        for j in jids
    ])
)

og = mujoco.mj_name2id(
    m,
    mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom"
)

ob = int(m.geom_bodyid[og])
oj = int(m.body_jntadr[ob])
oq = int(m.jnt_qposadr[oj])

record = source["records"][45]

object_xyz = np.asarray(
    record["object_xyz"],
    dtype=float
)

object_quat = np.asarray(
    record["object_quaternion"],
    dtype=float
)

object_quat /= np.linalg.norm(object_quat)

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
    if int(m.geom_bodyid[i]) == ob
}

env_geoms = (
    set(range(m.ngeom))
    - robot_geoms
    - object_geoms
)

def geom_name(i):
    return (
        mujoco.mj_id2name(
            m,
            mujoco.mjtObj.mjOBJ_GEOM,
            int(i)
        )
        or f"geom_{i}"
    )

fixed_tips = [
    i for i in robot_geoms
    if geom_name(i).startswith(
        "fixed_jaw_sph_tip"
    )
]

moving_tips = [
    i for i in robot_geoms
    if geom_name(i).startswith(
        "moving_jaw_sph_tip"
    )
]

assert len(fixed_tips) == 3
assert len(moving_tips) == 3

q_ref = np.asarray(
    dynamic["summary"]["final_q_deg"],
    dtype=float
)

object_top = (
    object_xyz[2]
    + m.geom_size[og][2]
)

evaluations = 0

def evaluate(q5):

    global evaluations
    evaluations += 1

    q = np.concatenate([
        q5,
        [45.0]
    ])

    d.qpos[:] = m.qpos0
    d.qvel[:] = 0

    d.qpos[qids] = np.deg2rad(q)

    d.qpos[oq:oq+3] = object_xyz
    d.qpos[oq+3:oq+7] = object_quat

    mujoco.mj_forward(m, d)

    fixed = np.mean(
        [d.geom_xpos[i] for i in fixed_tips],
        axis=0
    )

    moving = np.mean(
        [d.geom_xpos[i] for i in moving_tips],
        axis=0
    )

    center = 0.5 * (
        fixed + moving
    )

    jaw_vector = moving - fixed
    jaw_length = np.linalg.norm(jaw_vector)

    horizontal_length = np.linalg.norm(
        jaw_vector[:2]
    )

    height_diff_mm = abs(
        jaw_vector[2]
    ) * 1000

    xy_error_mm = np.linalg.norm(
        center[:2] - object_xyz[:2]
    ) * 1000

    lowest_tip = min(
        min(d.geom_xpos[i][2] for i in fixed_tips),
        min(d.geom_xpos[i][2] for i in moving_tips)
    )

    clearance_mm = (
        lowest_tip - object_top
    ) * 1000

    # The grasp opening should be approximately horizontal.
    vertical_ratio = (
        abs(jaw_vector[2]) / max(jaw_length, 1e-9)
    )

    # Keep the fingertips above the object during this stage.
    clearance_penalty = max(
        0.0,
        8.0 - clearance_mm
    )

    excessive_height_penalty = max(
        0.0,
        clearance_mm - 25.0
    )

    # Penalize robot/environment and robot/object collisions.
    collision_penalty = 0.0
    max_pen_mm = 0.0

    for c in d.contact[:d.ncon]:

        a = int(c.geom1)
        b = int(c.geom2)

        ar = a in robot_geoms
        br = b in robot_geoms

        relevant = (
            (ar and b in env_geoms)
            or (br and a in env_geoms)
            or (ar and br)
            or (ar and b in object_geoms)
            or (br and a in object_geoms)
        )

        if relevant and c.dist < 0:

            penetration_mm = (
                -float(c.dist) * 1000
            )

            max_pen_mm = max(
                max_pen_mm,
                penetration_mm
            )

            collision_penalty += (
                1000.0 * penetration_mm**2
            )

    delta = np.linalg.norm(
        q5 - q_ref[:5]
    )

    score = (
        3.0 * height_diff_mm**2
        + 2.0 * xy_error_mm**2
        + 100.0 * vertical_ratio**2
        + 10.0 * clearance_penalty**2
        + 10.0 * excessive_height_penalty**2
        + 0.02 * delta**2
        + collision_penalty
    )

    return {
        "score": float(score),
        "q_deg": q.tolist(),
        "height_diff_mm": float(height_diff_mm),
        "xy_error_mm": float(xy_error_mm),
        "tip_clearance_mm": float(clearance_mm),
        "vertical_ratio": float(vertical_ratio),
        "jaw_horizontal_length_mm": float(
            horizontal_length * 1000
        ),
        "max_penetration_mm": float(max_pen_mm),
        "joint_delta_norm_deg": float(delta)
    }

baseline = evaluate(q_ref[:5])

rng = np.random.default_rng(39218)

previous = json.loads(
    Path(
        "outputs/b392_mujoco/"
        "b392_18_full_ik/"
        "B392_18_RESULTS.json"
    ).read_text()
)

previous_best = np.asarray(
    previous["best"]["q_deg"][:5],
    dtype=float
)

seeds = [
    q_ref[:5].copy(),
    previous_best.copy()
]

for _ in range(11):

    perturb = rng.normal(
        0.0,
        [5, 8, 10, 10, 15]
    )

    seed = np.clip(
        q_ref[:5] + perturb,
        limits[:5, 0],
        limits[:5, 1]
    )

    seeds.append(seed)

results = []

print("=" * 76)
print("B392.19 FULL-ARM GRASP ALIGNMENT")
print("=" * 76)

print("BASELINE_Q:", q_ref.tolist())
print(
    "BASELINE_HEIGHT_DIFF_MM:",
    baseline["height_diff_mm"]
)
print(
    "BASELINE_XY_ERROR_MM:",
    baseline["xy_error_mm"]
)

for index, seed in enumerate(seeds):

    def objective(x):
        return evaluate(x)["score"]

    opt = minimize(
        objective,
        seed,
        method="L-BFGS-B",
        bounds=[
            tuple(x)
            for x in limits[:5]
        ],
        options={
            "maxiter": 120,
            "ftol": 1e-9
        }
    )

    candidate = evaluate(opt.x)

    candidate["optimizer_success"] = bool(
        opt.success
    )

    candidate["seed_index"] = index

    results.append(candidate)

    print(
        f"SEED={index:02d}",
        f"SCORE={candidate['score']:.3f}",
        f"HEIGHT={candidate['height_diff_mm']:.3f}mm",
        f"XY={candidate['xy_error_mm']:.3f}mm",
        f"CLEAR={candidate['tip_clearance_mm']:.3f}mm",
        f"PEN={candidate['max_penetration_mm']:.3f}mm"
    )

results.sort(
    key=lambda x: x["score"]
)

best = results[0]

geometry_pass = bool(
    best["height_diff_mm"] <= 5.0
    and best["xy_error_mm"] <= 5.0
    and 8.0 <= best["tip_clearance_mm"] <= 25.0
    and best["max_penetration_mm"] <= 0.05
)

output = OUT / "B392_19_RESULTS.json"

output.write_text(
    json.dumps({
        "stage": "B392.19",
        "baseline": baseline,
        "best": best,
        "results": results,
        "geometry_pass": geometry_pass,
        "path_verified": False,
        "dynamic_grasp_verified": False,
        "evaluations": evaluations,
        "active_scale": 0.0,
        "hardware_connected": False
    }, indent=2, ensure_ascii=False)
)

print("\n========== SUMMARY ==========")
print("SEEDS:", len(seeds))
print("EVALUATIONS:", evaluations)
print("BEST_Q_DEG:", best["q_deg"])
print(
    "BEST_HEIGHT_DIFF_MM:",
    best["height_diff_mm"]
)
print(
    "BEST_XY_ERROR_MM:",
    best["xy_error_mm"]
)
print(
    "BEST_TIP_CLEARANCE_MM:",
    best["tip_clearance_mm"]
)
print(
    "BEST_MAX_PENETRATION_MM:",
    best["max_penetration_mm"]
)
print(
    "BEST_JOINT_DELTA_NORM_DEG:",
    best["joint_delta_norm_deg"]
)
print("GEOMETRY_PASS:", geometry_pass)
print("PATH_VERIFIED: False")
print("DYNAMIC_GRASP_VERIFIED: False")
print("RESULT_FILE:", output)

print("\nACTIVE_SCALE=0.0")
print("HARDWARE_CONNECTED=NO")
print("TORQUE_ENABLE=NO")
print("B392.19 COMPLETE")
