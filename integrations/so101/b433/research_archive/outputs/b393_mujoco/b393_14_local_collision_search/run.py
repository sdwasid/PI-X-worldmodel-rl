import os
import json
from pathlib import Path

import numpy as np
import mujoco
from scipy.optimize import minimize

assert os.environ.get("ACTIVE_SCALE") == "0.0"

OUT = Path(
    "outputs/b393_mujoco/b393_14_local_collision_search"
)
OUT.mkdir(parents=True, exist_ok=True)

SCENE = (
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/"
    "scene_b388_1_gap50.xml"
)

SOURCE = Path(
    "outputs/b392_mujoco/"
    "b392_74_full_pose_search/"
    "B392_74_RESULTS.json"
)

m = mujoco.MjModel.from_xml_path(SCENE)
d = mujoco.MjData(m)

p74 = json.loads(SOURCE.read_text())

q0 = np.asarray(
    p74["best_screening_candidate"]["q_open_deg"],
    dtype=float
)

joint_names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

jids = [
    mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_JOINT, name
    )
    for name in joint_names
]

assert all(j >= 0 for j in jids)

qids = [
    int(m.jnt_qposadr[j])
    for j in jids
]

bin_id = mujoco.mj_name2id(
    m, mujoco.mjtObj.mjOBJ_GEOM,
    "b386_visual_bin2_near"
)

grip_id = 42

assert bin_id >= 0
assert grip_id < m.ngeom

grip_body = int(m.geom_bodyid[grip_id])

# Preserve the reference object pose.
source = json.loads(Path(
    "outputs/b391_mujoco/"
    "b391_21_3_camera_collision_ablation/"
    "EP56_CONTACT_EXCLUDED/"
    "B391_21_3_EP56_CONTACT_EXCLUDED.json"
).read_text())

rec = source["records"][45]

object_body = mujoco.mj_name2id(
    m, mujoco.mjtObj.mjOBJ_BODY,
    "b386_object"
)

assert object_body >= 0

object_joint = int(m.body_jntadr[object_body])
oq = int(m.jnt_qposadr[object_joint])

d.qpos[:] = m.qpos0
d.qvel[:] = 0

d.qpos[oq:oq+3] = np.asarray(
    rec["object_xyz"], dtype=float
)

d.qpos[oq+3:oq+7] = np.array(
    [1.0, 0.0, 0.0, 0.0]
)

def set_pose(qdeg):
    d.qpos[qids] = np.deg2rad(qdeg)
    mujoco.mj_forward(m, d)

def collision_info():
    count = 0
    max_pen = 0.0

    for c in d.contact[:d.ncon]:
        if {
            int(c.geom1),
            int(c.geom2)
        } != {bin_id, grip_id}:
            continue

        if c.dist <= 0:
            count += 1
            max_pen = max(
                max_pen,
                -float(c.dist) * 1000
            )

    return count, max_pen

set_pose(q0)

p0 = d.xpos[grip_body].copy()

base_contacts, base_pen = collision_info()

print("=" * 70)
print("B393.14 LOCAL COLLISION SEARCH")
print("=" * 70)

print("BASE_CONTACTS:", base_contacts)
print("BASE_PEN_MM:", round(base_pen, 6))
print("BASE_Q_DEG:", np.round(q0, 5).tolist())

# Each joint remains within ±2 degrees of the reference.
bounds = []

for i in range(5):
    low = np.rad2deg(m.jnt_range[jids[i], 0])
    high = np.rad2deg(m.jnt_range[jids[i], 1])

    bounds.append((
        max(low, q0[i] - 2.0),
        min(high, q0[i] + 2.0)
    ))

evaluations = 0

def evaluate(x):
    global evaluations

    evaluations += 1

    q = q0.copy()
    q[:5] = x

    set_pose(q)

    contacts, penetration = collision_info()

    position_error_mm = float(
        np.linalg.norm(
            d.xpos[grip_body] - p0
        ) * 1000
    )

    delta_deg = float(
        np.linalg.norm(x - q0[:5])
    )

    # The contact penalty is dominant.
    # This is a screening objective, not a safety proof.
    cost = (
        100.0 * penetration ** 2
        + 2.0 * position_error_mm ** 2
        + 0.1 * delta_deg ** 2
    )

    return cost

# Deterministic local search.
starts = [q0[:5].copy()]

for i in range(5):
    for delta in [-1.0, 1.0]:
        x = q0[:5].copy()
        x[i] = np.clip(
            x[i] + delta,
            bounds[i][0],
            bounds[i][1]
        )
        starts.append(x)

candidates = []

for start in starts:
    opt = minimize(
        evaluate,
        start,
        method="Powell",
        bounds=bounds,
        options={
            "maxiter": 100,
            "xtol": 1e-4,
            "ftol": 1e-5,
        }
    )

    q = q0.copy()
    q[:5] = opt.x

    set_pose(q)

    contacts, penetration = collision_info()

    position_error_mm = float(
        np.linalg.norm(
            d.xpos[grip_body] - p0
        ) * 1000
    )

    delta_deg = float(
        np.linalg.norm(opt.x - q0[:5])
    )

    candidates.append({
        "q_deg": q.tolist(),
        "contacts": contacts,
        "penetration_mm": penetration,
        "position_error_mm": position_error_mm,
        "joint_delta_norm_deg": delta_deg,
        "objective": float(opt.fun),
    })

candidates.sort(
    key=lambda x: (
        x["contacts"] > 0,
        x["penetration_mm"],
        x["position_error_mm"],
        x["joint_delta_norm_deg"]
    )
)

best = candidates[0]

# The candidate must remove the target contact
# without moving the gripper reference excessively.
screen_pass = bool(
    best["contacts"] == 0
    and best["position_error_mm"] <= 2.0
    and max(
        abs(
            np.asarray(best["q_deg"][:5])
            - q0[:5]
        )
    ) <= 2.0 + 1e-6
)

report = {
    "stage": "B393.14",
    "base_contacts": base_contacts,
    "base_penetration_mm": base_pen,
    "evaluations": evaluations,
    "candidates": candidates,
    "best": best,
    "local_collision_screen_pass": screen_pass,
    "dynamic_grasp_retested": False,
    "full_collision_path_verified": False,
    "original_xml_modified": False,
    "active_scale": 0.0,
    "hardware_connected": False,
    "torque_enable": False,
}

result_path = OUT / "B393_14_RESULTS.json"

result_path.write_text(
    json.dumps(report, indent=2)
)

print("\n========== BEST CANDIDATE ==========")
print("Q_DEG:", np.round(best["q_deg"], 5).tolist())
print("CONTACTS:", best["contacts"])
print(
    "PENETRATION_MM:",
    round(best["penetration_mm"], 6)
)
print(
    "POSITION_ERROR_MM:",
    round(best["position_error_mm"], 6)
)
print(
    "JOINT_DELTA_NORM_DEG:",
    round(best["joint_delta_norm_deg"], 6)
)

print("\n========== SUMMARY ==========")
print("EVALUATIONS:", evaluations)
print("LOCAL_COLLISION_SCREEN_PASS:", screen_pass)
print("DYNAMIC_GRASP_RETESTED: False")
print("FULL_COLLISION_PATH_VERIFIED: False")
print("ORIGINAL_XML_MODIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", result_path)
print("B393.14 COMPLETE")
