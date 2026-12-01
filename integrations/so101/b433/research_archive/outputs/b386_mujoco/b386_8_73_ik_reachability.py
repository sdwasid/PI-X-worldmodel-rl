import os
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares

assert os.environ.get("ACTIVE_SCALE") == "0.0"

BASE = Path.home() / "mujoco_menagerie/robotstudio_so101"

SCENE = BASE / "scene_b386_act70_visual_v6.xml"

REPORT = Path(
    "outputs/b386_mujoco/"
    "b386_8_65_start_pose_report.json"
)

OUT = Path("outputs/b386_mujoco/b386_8_73")
OUT.mkdir(parents=True, exist_ok=True)

assert SCENE.is_file(), "V6_SCENE_NOT_FOUND"
assert REPORT.is_file(), "START_POSE_REPORT_NOT_FOUND"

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

def mid(kind, name):
    i = mujoco.mj_name2id(m, kind, name)
    assert i >= 0, name
    return int(i)

jids = [
    mid(mujoco.mjtObj.mjOBJ_JOINT, name)
    for name in names
]

aids = [
    mid(mujoco.mjtObj.mjOBJ_ACTUATOR, name)
    for name in names
]

qids = np.array([
    int(m.jnt_qposadr[j])
    for j in jids
])

fixed = [
    mid(
        mujoco.mjtObj.mjOBJ_GEOM,
        f"fixed_jaw_sph_tip{i}"
    )
    for i in (1, 2, 3)
]

moving = [
    mid(
        mujoco.mjtObj.mjOBJ_GEOM,
        f"moving_jaw_sph_tip{i}"
    )
    for i in (1, 2, 3)
]

object_body = mid(
    mujoco.mjtObj.mjOBJ_BODY,
    "b386_object"
)

report = json.loads(
    REPORT.read_text(encoding="utf-8")
)

matches = [
    row for row in report["valid"]
    if row["episode"] == 27
]

assert len(matches) == 1

start = np.asarray(
    matches[0]["start_state"],
    dtype=float
)

q_start = np.deg2rad(start[:5])

glow, ghigh = m.actuator_ctrlrange[aids[5]]

grip = (
    glow
    + np.clip(start[5], 0, 100) / 100
    * (ghigh - glow)
)

lower = np.array([
    max(
        m.jnt_range[jids[i], 0],
        m.actuator_ctrlrange[aids[i], 0]
    )
    for i in range(5)
])

upper = np.array([
    min(
        m.jnt_range[jids[i], 1],
        m.actuator_ctrlrange[aids[i], 1]
    )
    for i in range(5)
])

mujoco.mj_resetData(m, d)
mujoco.mj_forward(m, d)

target = d.xpos[object_body].copy()

def tip_at(q):
    d.qpos[qids[:5]] = q
    d.qpos[qids[5]] = grip

    mujoco.mj_forward(m, d)

    f = np.mean(
        d.geom_xpos[fixed],
        axis=0
    )

    a = np.mean(
        d.geom_xpos[moving],
        axis=0
    )

    return (f + a) / 2

def residual(q):
    return tip_at(q) - target

start_tip = tip_at(q_start).copy()

start_dist = float(
    np.linalg.norm(start_tip - target)
)

# 多初值局部逆运动学搜索。
# 不改变任何 XML 或电机控制数据。
ik_success_pose = np.array([
    -0.2308028088007109,
    -0.4507965591639376,
     0.6306494246884501,
     0.6163129191793735,
     0.01136267179840193,
])

seeds = [
    ("EP27_START", q_start),
    ("PREVIOUS_IK", ik_success_pose),
    ("ZERO", np.zeros(5)),
    ("RANGE_MID", (lower + upper) / 2),
    ("EP27_IK_MID", (q_start + ik_success_pose) / 2),
]

results = []

print("========== B386.8.73 IK REACHABILITY ==========")
print("SCENE:", SCENE.name)

print("\n===== INITIAL =====")

print(
    "TARGET_XYZ:",
    np.round(target, 5).tolist()
)

print(
    "START_TIP_XYZ:",
    np.round(start_tip, 5).tolist()
)

print(
    "START_DISTANCE_CM:",
    round(start_dist * 100, 4)
)

print("\n===== IK SEARCH =====")

for label, seed in seeds:

    seed = np.clip(
        seed,
        lower + 1e-5,
        upper - 1e-5
    )

    opt = least_squares(
        residual,
        seed,
        bounds=(lower, upper),
        max_nfev=250,
        xtol=1e-9,
        ftol=1e-9,
        gtol=1e-9,
    )

    tip = tip_at(opt.x).copy()

    dist_cm = float(
        np.linalg.norm(tip - target) * 100
    )

    row = {
        "seed": label,
        "distance_cm": dist_cm,
        "joint_deg": np.rad2deg(opt.x).tolist(),
        "tip_xyz": tip.tolist(),
        "iterations": int(opt.nfev),
    }

    results.append(row)

    print(
        "SEED:", label,
        "DISTANCE_CM:", round(dist_cm, 4),
        "JOINT_DEG:",
        np.round(np.rad2deg(opt.x), 2).tolist(),
        "NFEV:", opt.nfev
    )

results.sort(key=lambda x: x["distance_cm"])

best = results[0]

# 搜索成功仅说明几何距离足够小，
# 不代表无碰撞、抓取稳定或真实坐标已标定。
reachable_candidate = best["distance_cm"] < 2.0

print("\n===== FINAL REPORT =====")

print(
    "INITIAL_DISTANCE_CM:",
    round(start_dist * 100, 4)
)

print(
    "BEST_IK_DISTANCE_CM:",
    round(best["distance_cm"], 4)
)

print(
    "BEST_SEED:",
    best["seed"]
)

print(
    "BEST_IK_JOINT_DEG:",
    np.round(best["joint_deg"], 3).tolist()
)

print(
    "BEST_TIP_XYZ:",
    np.round(best["tip_xyz"], 5).tolist()
)

print(
    "KINEMATIC_TARGET_REACHED_WITHIN_2CM:",
    reachable_candidate
)

print(
    "COLLISION_FREE_PATH_VALIDATED: NO"
)

print(
    "GRASP_SUCCESS_VALIDATED: NO"
)

print(
    "REAL_JOINT_MAPPING_CALIBRATED: NO"
)

output = OUT / "ik_reachability_report.json"

output.write_text(
    json.dumps(
        {
            "stage": "B386.8.73",
            "initial_distance_cm": start_dist * 100,
            "results": results,
            "reached_within_2cm": reachable_candidate,
            "active_scale": 0.0,
        },
        indent=2
    ),
    encoding="utf-8"
)

print("REPORT_SAVED:", output)

print("\n===== SAFETY =====")
print("ACTIVE_SCALE: 0.0")
print("PHYSICS_STEPS: 0")
print("ACT_INFERENCE: NO")
print("PPO_TRAINING: NO")
print("XML_MODIFIED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")

print("\nB386_8_73_COMPLETE")
