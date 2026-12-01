import os
import json
import hashlib
from pathlib import Path

import numpy as np
import mujoco
from scipy.optimize import least_squares, minimize
from scipy.spatial.transform import Rotation

assert os.environ.get("ACTIVE_SCALE") == "0.0"

SCENE = Path(
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/scene_b388_1_gap50.xml"
)

REPORT = Path(
    "outputs/b391_mujoco/"
    "b391_21_3_camera_collision_ablation/"
    "EP56_CONTACT_EXCLUDED/"
    "B391_21_3_EP56_CONTACT_EXCLUDED.json"
)

OUT = Path(
    "outputs/b391_mujoco/"
    "b391_41_full_gripper_optimization"
)

OUT.mkdir(parents=True, exist_ok=True)

assert SCENE.is_file(), SCENE
assert REPORT.is_file(), REPORT

data = json.loads(REPORT.read_text())
scene_hash = hashlib.sha256(SCENE.read_bytes()).hexdigest()

assert scene_hash == data["scene_hash"]
assert len(data["records"]) == 359

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

def getid(kind, name):
    idx = mujoco.mj_name2id(m, kind, name)
    assert idx >= 0, name
    return int(idx)

jids = [
    getid(mujoco.mjtObj.mjOBJ_JOINT, n)
    for n in JOINTS
]

qids = np.array([
    int(m.jnt_qposadr[j])
    for j in jids
])

sid = getid(
    mujoco.mjtObj.mjOBJ_SITE,
    "gripperframe"
)

og = getid(
    mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom"
)

fg = getid(
    mujoco.mjtObj.mjOBJ_GEOM,
    "fixed_jaw_sph_tip3"
)

mg = getid(
    mujoco.mjtObj.mjOBJ_GEOM,
    "moving_jaw_sph_tip3"
)

assert int(m.geom_type[og]) == int(mujoco.mjtGeom.mjGEOM_BOX)

obj_body = int(m.geom_bodyid[og])

free = [
    j for j in range(m.njnt)
    if int(m.jnt_bodyid[j]) == obj_body
    and int(m.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE)
]

assert len(free) == 1

oq = int(m.jnt_qposadr[free[0]])

lower = np.array([
    m.jnt_range[j, 0]
    if m.jnt_limited[j]
    else -np.inf
    for j in jids
], dtype=float)

upper = np.array([
    m.jnt_range[j, 1]
    if m.jnt_limited[j]
    else np.inf
    for j in jids
], dtype=float)

half = np.asarray(m.geom_size[og][:3], dtype=float)

def geom_name(i):
    return (
        mujoco.mj_id2name(
            m,
            mujoco.mjtObj.mjOBJ_GEOM,
            i
        )
        or f"geom_{i}"
    )

# Robot geometry includes all descendants of base.
base_id = getid(
    mujoco.mjtObj.mjOBJ_BODY,
    "base"
)

def is_robot_body(bid):
    while bid != 0:
        if bid == base_id:
            return True
        bid = int(m.body_parentid[bid])
    return False

robot_geoms = {
    i for i in range(m.ngeom)
    if is_robot_body(int(m.geom_bodyid[i]))
}

# Only the two intended tip spheres are permitted
# to make target-object contact.
allowed_pads = {fg, mg}

# Keep the original collision configuration.
disabled_robot_geoms = [
    geom_name(i)
    for i in sorted(robot_geoms)
    if int(m.geom_contype[i]) == 0
    and int(m.geom_conaffinity[i]) == 0
]

def set_state(q, object_xyz, object_quat):
    d.qpos[:] = m.qpos0
    d.qpos[qids] = q
    d.qpos[oq:oq+3] = object_xyz
    d.qpos[oq+3:oq+7] = object_quat
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)

def inspect_contacts():
    """
    Returns enabled robot-object contacts only.
    Table-object support contacts are excluded.
    """
    bad = []
    pads = {fg: [], mg: []}

    for k in range(d.ncon):
        c = d.contact[k]
        a = int(c.geom1)
        b = int(c.geom2)

        if a == og:
            other = b
        elif b == og:
            other = a
        else:
            continue

        if other not in robot_geoms:
            continue

        dist_mm = float(c.dist) * 1000

        if other in allowed_pads:
            pads[other].append(dist_mm)
        else:
            bad.append({
                "geom": geom_name(other),
                "distance_mm": dist_mm,
            })

    worst = min(
        [x["distance_mm"] for x in bad],
        default=0.0
    )

    return {
        "bad": bad,
        "worst_nonpad_mm": float(worst),
        "fixed_pad_contacts_mm": pads[fg],
        "moving_pad_contacts_mm": pads[mg],
    }

def sdf_box(p):
    q = np.abs(p) - half
    return float(
        np.linalg.norm(np.maximum(q, 0))
        + min(np.max(q), 0)
    )

def nearest_surface(p):
    c = np.clip(p, -half, half)

    if np.any(np.abs(p) > half):
        return c

    axis = int(np.argmin(half - np.abs(p)))
    c = p.copy()
    c[axis] = (
        half[axis]
        if p[axis] >= 0
        else -half[axis]
    )
    return c

def surface_normal(p):
    c = nearest_surface(p)
    v = p - c
    n = np.linalg.norm(v)

    if n > 1e-10:
        return v / n

    axis = int(np.argmin(half - np.abs(p)))
    out = np.zeros(3)
    out[axis] = 1 if p[axis] >= 0 else -1
    return out

def evaluate(q, object_xyz, object_quat):
    set_state(q, object_xyz, object_quat)

    center = d.geom_xpos[og].copy()
    R = d.geom_xmat[og].reshape(3, 3).copy()

    fp = R.T @ (d.geom_xpos[fg] - center)
    mp = R.T @ (d.geom_xpos[mg] - center)

    fixed_gap = (
        sdf_box(fp) - float(m.geom_size[fg][0])
    ) * 1000

    moving_gap = (
        sdf_box(mp) - float(m.geom_size[mg][0])
    ) * 1000

    dot = float(
        np.dot(
            surface_normal(fp),
            surface_normal(mp)
        )
    )

    collision = inspect_contacts()

    return {
        "fixed_gap_mm": float(fixed_gap),
        "moving_gap_mm": float(moving_gap),
        "normal_dot": dot,
        "collision": collision,
    }

def collision_penalty(info):
    """
    Penalize only penetration deeper than 0.25 mm.
    No collision is disabled or excluded.
    """
    bad = info["collision"]["bad"]

    return sum(
        max(0.0, -0.25 - x["distance_mm"]) ** 2
        for x in bad
    )

def optimize_frame(frame):
    r = data["records"][frame - 1]

    actual = np.asarray(
        r["actual_deg"],
        dtype=float
    )

    object_xyz = np.asarray(
        r["object_xyz"],
        dtype=float
    )

    object_quat = np.asarray(
        r["object_quaternion"],
        dtype=float
    )

    assert actual.shape == (6,)
    assert np.isfinite(actual).all()
    assert np.isfinite(object_xyz).all()
    assert np.isfinite(object_quat).all()
    assert np.linalg.norm(object_quat) > 1e-9

    object_quat /= np.linalg.norm(object_quat)

    q0 = np.deg2rad(actual)

    # Preserve the original arm pose as a reference.
    set_state(q0, object_xyz, object_quat)

    reference_pos = d.site_xpos[sid].copy()
    reference_R = d.site_xmat[sid].reshape(3, 3).copy()

    center = d.geom_xpos[og].copy()
    obj_R = d.geom_xmat[og].reshape(3, 3).copy()

    fp = obj_R.T @ (d.geom_xpos[fg] - center)
    nearest = nearest_surface(fp)

    local_delta = nearest - fp
    local_norm = np.linalg.norm(local_delta)

    if local_norm > 1e-9:
        local_delta = (
            local_delta / local_norm
            * max(
                0.0,
                local_norm
                - float(m.geom_size[fg][0])
                - 0.0005
            )
        )

    world_delta = obj_R @ local_delta

    # B391.38 initial candidate.
    target_pos = reference_pos + world_delta

    def ik_residual(qarm):
        q = q0.copy()
        q[:5] = qarm

        set_state(q, object_xyz, object_quat)

        ep = target_pos - d.site_xpos[sid]

        current_R = d.site_xmat[sid].reshape(3, 3)

        er = Rotation.from_matrix(
            reference_R @ current_R.T
        ).as_rotvec()

        return np.concatenate([
            ep,
            0.15 * er
        ])

    ik = least_squares(
        ik_residual,
        np.clip(q0[:5], lower[:5], upper[:5]),
        bounds=(lower[:5], upper[:5]),
        method="trf",
        max_nfev=1500,
        ftol=1e-12,
        xtol=1e-12,
        gtol=1e-12,
    )

    q_ik = q0.copy()
    q_ik[:5] = ik.x
    q_ik[5] = np.deg2rad(40.0)

    # Decision variables are six joint positions.
    # This directly optimizes physically realizable FK poses.
    # It is equivalent to searching reachable XYZ/rotation/gripper
    # configurations rather than unconstrained Cartesian targets.
    seeds = [
        q_ik.copy(),
        q0.copy(),
    ]

    for angle in [30.0, 40.0, 50.0, 60.0, 80.0]:
        q = q_ik.copy()
        q[5] = np.deg2rad(angle)
        seeds.append(q)

    bounds = list(zip(lower, upper))

    def objective(q):
        info = evaluate(q, object_xyz, object_quat)

        fixed = info["fixed_gap_mm"]
        moving = info["moving_gap_mm"]
        dot = info["normal_dot"]

        # Desired bilateral contact without deep penetration.
        contact_cost = (
            (fixed - 0.5) ** 2
            + (moving - 0.0) ** 2
        )

        normal_cost = (
            max(0.0, dot + 0.8) ** 2
            * 100.0
        )

        collision_cost = (
            collision_penalty(info) * 100.0
        )

        # Keep the candidate near the original trajectory.
        joint_change = np.rad2deg(q[:5] - q0[:5])
        regularization = (
            0.02 * float(np.sum(joint_change ** 2))
        )

        return float(
            contact_cost
            + normal_cost
            + collision_cost
            + regularization
        )

    candidates = []

    for seed_index, seed in enumerate(seeds):
        result = minimize(
            objective,
            np.clip(seed, lower, upper),
            method="Powell",
            bounds=bounds,
            options={
                "maxiter": 80,
                "maxfev": 1500,
                "xtol": 1e-4,
                "ftol": 1e-4,
                "disp": False,
            },
        )

        q = np.clip(result.x, lower, upper)
        info = evaluate(q, object_xyz, object_quat)

        collision = info["collision"]

        # Static target acceptance.
        static_ok = bool(
            abs(info["fixed_gap_mm"]) <= 0.75
            and abs(info["moving_gap_mm"]) <= 0.5
            and info["normal_dot"] < -0.8
            and collision["worst_nonpad_mm"] >= -0.25
        )

        candidates.append({
            "seed_index": seed_index,
            "optimizer_success": bool(result.success),
            "objective": float(objective(q)),
            "q_deg": np.rad2deg(q).tolist(),
            "joint_delta_deg": np.rad2deg(
                q - q0
            ).tolist(),
            "fixed_gap_mm": info["fixed_gap_mm"],
            "moving_gap_mm": info["moving_gap_mm"],
            "normal_dot": info["normal_dot"],
            "worst_nonpad_mm": collision[
                "worst_nonpad_mm"
            ],
            "bad_contacts": collision["bad"],
            "static_pass": static_ok,
        })

    candidates.sort(
        key=lambda x: (
            not x["static_pass"],
            x["objective"]
        )
    )

    best = candidates[0]

    # Check interpolation from original pose to optimized pose.
    q_best = np.deg2rad(
        np.asarray(best["q_deg"], dtype=float)
    )

    path = []
    path_worst = 0.0

    for alpha in np.linspace(0, 1, 101):
        q = q0 * (1 - alpha) + q_best * alpha

        info = evaluate(q, object_xyz, object_quat)

        worst = info["collision"][
            "worst_nonpad_mm"
        ]

        path_worst = min(path_worst, worst)

        if worst < -0.25:
            path.append({
                "alpha": float(alpha),
                "worst_nonpad_mm": worst,
            })

    path_ok = len(path) == 0

    best["path_pass"] = bool(path_ok)
    best["path_worst_nonpad_mm"] = float(path_worst)
    best["path_penetration_samples"] = path[:20]

    return {
        "frame": frame,
        "ik_optimizer_success": bool(ik.success),
        "best": best,
        "candidates": candidates,
    }

print("=" * 78)
print("B391.41 FULL GRIPPER COLLISION OPTIMIZATION")
print("=" * 78)

print("SCENE_HASH:", scene_hash)
print("MODEL_EXCLUSION_COUNT:", m.nexclude)
print("DISABLED_ROBOT_GEOMS:", disabled_robot_geoms)

results = []

for frame in [116, 119]:
    result = optimize_frame(frame)
    results.append(result)

    best = result["best"]

    print(f"\n========== FRAME {frame} ==========")
    print("IK_OPTIMIZER_SUCCESS:", result["ik_optimizer_success"])
    print("BEST_SEED:", best["seed_index"])
    print("OBJECTIVE:", round(best["objective"], 6))
    print(
        "JOINT_DELTA_DEG:",
        np.round(best["joint_delta_deg"], 4).tolist()
    )
    print("FIXED_GAP_MM:", round(best["fixed_gap_mm"], 4))
    print("MOVING_GAP_MM:", round(best["moving_gap_mm"], 4))
    print("NORMAL_DOT:", round(best["normal_dot"], 4))
    print(
        "WORST_NONPAD_PENETRATION_MM:",
        round(best["worst_nonpad_mm"], 4)
    )
    print("STATIC_PASS:", best["static_pass"])
    print("PATH_PASS:", best["path_pass"])
    print(
        "PATH_WORST_NONPAD_MM:",
        round(best["path_worst_nonpad_mm"], 4)
    )
    print(
        "BAD_CONTACT_GEOMS:",
        sorted(set(
            x["geom"] for x in best["bad_contacts"]
        ))
    )

summary = {
    "stage": "B391.41",
    "scene_hash": scene_hash,
    "frames": [116, 119],
    "results": results,
    "full_collision_coverage_certified": False,
    "dynamic_grasp_verified": False,
    "hardware_connected": False,
    "torque_enabled": False,
    "active_scale": 0.0,
}

output_file = OUT / "B391_41_RESULTS.json"

output_file.write_text(
    json.dumps(summary, indent=2, ensure_ascii=False)
)

print("\n========== FINAL SUMMARY ==========")
print(
    "STATIC_PASS_FRAMES:",
    [
        x["frame"]
        for x in results
        if x["best"]["static_pass"]
    ]
)
print(
    "STATIC_AND_PATH_PASS_FRAMES:",
    [
        x["frame"]
        for x in results
        if (
            x["best"]["static_pass"]
            and x["best"]["path_pass"]
        )
    ]
)

print("RESULT_FILE:", output_file)

print("\n========== LIMITATIONS ==========")
print("STATIC_KINEMATIC_OPTIMIZATION_ONLY=YES")
print("MODEL_ENABLED_CONTACTS_ONLY=YES")
print("FULL_COLLISION_COVERAGE_CERTIFIED=NO")
print("DYNAMIC_REPLAY=NO")
print("GRASP_SUCCESS=NOT_VERIFIED")

print("\n========== SAFETY ==========")
print("ACTIVE_SCALE=0.0")
print("HARDWARE_CONNECTED=NO")
print("TORQUE_ENABLE=NO")
print("SOURCE_XML_MODIFIED=NO")

print("\nB391.41 COMPLETE")
