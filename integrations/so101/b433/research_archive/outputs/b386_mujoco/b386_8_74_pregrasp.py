import os
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs/b386_mujoco")

SCENE = (
    Path.home()
    / "mujoco_menagerie/robotstudio_so101"
    / "scene_b386_act70_visual_v6.xml"
)

IK_REPORT = (
    ROOT / "b386_8_73/ik_reachability_report.json"
)

assert SCENE.is_file()
assert IK_REPORT.is_file()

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

def get_id(kind, name):
    i = mujoco.mj_name2id(m, kind, name)
    assert i >= 0, name
    return int(i)

jids = [
    get_id(mujoco.mjtObj.mjOBJ_JOINT, n)
    for n in names
]

aids = [
    get_id(mujoco.mjtObj.mjOBJ_ACTUATOR, n)
    for n in names
]

qids = np.array([
    int(m.jnt_qposadr[j]) for j in jids
])

fixed = [
    get_id(
        mujoco.mjtObj.mjOBJ_GEOM,
        f"fixed_jaw_sph_tip{i}"
    )
    for i in (1, 2, 3)
]

moving = [
    get_id(
        mujoco.mjtObj.mjOBJ_GEOM,
        f"moving_jaw_sph_tip{i}"
    )
    for i in (1, 2, 3)
]

object_body = get_id(
    mujoco.mjtObj.mjOBJ_BODY,
    "b386_object"
)

object_geoms = {
    i for i in range(m.ngeom)
    if int(m.geom_bodyid[i]) == object_body
}

limits = []

for j, a in zip(jids[:5], aids[:5]):
    limits.append((
        max(m.jnt_range[j, 0],
            m.actuator_ctrlrange[a, 0]),
        min(m.jnt_range[j, 1],
            m.actuator_ctrlrange[a, 1]),
    ))

limits = np.asarray(limits)

report = json.loads(
    IK_REPORT.read_text(encoding="utf-8")
)

seeds = report["results"]

mujoco.mj_resetData(m, d)
mujoco.mj_forward(m, d)

target = d.xpos[object_body].copy()

# 目标上方7 cm，作为第一轮预抓取位置。
pregrasp = target + np.array([0.0, 0.0, 0.07])

# 使用仿真夹爪约0.75rad开度。
gripper_open = 0.75

def tip_position(q):
    d.qpos[qids[:5]] = q
    d.qpos[qids[5]] = gripper_open
    mujoco.mj_forward(m, d)

    f = np.mean(d.geom_xpos[fixed], axis=0)
    a = np.mean(d.geom_xpos[moving], axis=0)

    return (f + a) / 2

def residual(q):
    return tip_position(q) - pregrasp

def object_penetrations():
    collisions = []

    for k in range(d.ncon):
        c = d.contact[k]

        g1, g2 = int(c.geom1), int(c.geom2)

        if g1 in object_geoms:
            other = g2
        elif g2 in object_geoms:
            other = g1
        else:
            continue

        name = mujoco.mj_id2name(
            m,
            mujoco.mjtObj.mjOBJ_GEOM,
            other,
        ) or f"geom_{other}"

        # 忽略正常的包装物—桌面接触。
        if name == "b386_table":
            continue

        if c.dist < -0.0005:
            collisions.append({
                "geom": name,
                "penetration_mm": round(
                    -float(c.dist) * 1000, 3
                )
            })

    return collisions

print("========== B386.8.74 PREGRASP CHECK ==========")

print("SCENE:", SCENE.name)
print("OBJECT_XYZ:", np.round(target, 5).tolist())
print("PREGRASP_XYZ:", np.round(pregrasp, 5).tolist())

results = []

for item in seeds:

    label = item["seed"]

    seed = np.deg2rad(
        np.asarray(item["joint_deg"], dtype=float)
    )

    seed = np.clip(
        seed,
        limits[:, 0] + 1e-5,
        limits[:, 1] - 1e-5
    )

    opt = least_squares(
        residual,
        seed,
        bounds=(
            limits[:, 0],
            limits[:, 1]
        ),
        max_nfev=250
    )

    actual = tip_position(opt.x).copy()

    error_cm = float(
        np.linalg.norm(actual - pregrasp) * 100
    )

    penetrations = object_penetrations()

    passed = (
        error_cm < 1.0
        and len(penetrations) == 0
    )

    row = {
        "seed": label,
        "error_cm": error_cm,
        "object_penetrations": penetrations,
        "joint_deg": np.rad2deg(opt.x).tolist(),
        "pass": bool(passed),
    }

    results.append(row)

    print(
        "SEED:", label,
        "ERROR_CM:", round(error_cm, 4),
        "OBJECT_PENETRATIONS:", len(penetrations),
        "PASS:", passed
    )

print("\n===== FINAL REPORT =====")

valid = [r for r in results if r["pass"]]

print("SEEDS_TESTED:", len(results))
print("PREGRASP_CANDIDATES_PASS:", len(valid))

if valid:
    best = min(valid, key=lambda x: x["error_cm"])

    print("BEST_SEED:", best["seed"])

    print(
        "BEST_PREGRASP_JOINT_DEG:",
        np.round(best["joint_deg"], 3).tolist()
    )
else:
    print("BEST_SEED: NONE")

print("PATH_COLLISION_VALIDATED: NO")
print("FULL_ROBOT_COLLISION_VALIDATED: NO")
print("GRASP_SUCCESS_VALIDATED: NO")

output = (
    ROOT
    / "b386_8_74/pregrasp_report.json"
)

output.write_text(
    json.dumps(
        {
            "stage": "B386.8.74",
            "results": results,
            "simulation_only": True,
            "active_scale": 0.0,
        },
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)

print("REPORT_SAVED:", output)

print("\n===== SAFETY =====")
print("ACTIVE_SCALE: 0.0")
print("PHYSICS_STEPS: 0")
print("XML_MODIFIED: NO")
print("ACT_INFERENCE: NO")
print("PPO_TRAINING: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")

print("\nB386_8_74_COMPLETE")
