import os
import json
from pathlib import Path

import mujoco
import numpy as np

assert os.environ.get("ACTIVE_SCALE") == "0.0"
assert os.environ.get("SO101_HARDWARE_APPROVED") == "0"

ROOT = Path.cwd()

SCENE = ROOT / (
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/"
    "scene_b388_1_gap50.xml"
)

OUT_DIR = ROOT / "outputs/b407_mujoco/b407_6"
OUT = OUT_DIR / "B407_6_REPORT.json"
CONFIG = OUT_DIR / "B407_6_SAFE_INIT.json"

assert SCENE.is_file(), f"SCENE_NOT_FOUND: {SCENE}"

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)

joint_ids = []
qpos_addrs = []
joint_ranges = []

for name in JOINTS:
    jid = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        name,
    )

    assert jid >= 0, f"MISSING_JOINT: {name}"

    joint_ids.append(jid)
    qpos_addrs.append(int(model.jnt_qposadr[jid]))
    joint_ranges.append(model.jnt_range[jid].copy())

qpos_addrs = np.asarray(qpos_addrs, dtype=int)
joint_ranges = np.asarray(joint_ranges, dtype=float)

assert model.nu == 6
assert model.nq == 13
assert np.isfinite(joint_ranges).all()

object_joint = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_JOINT,
    "b386_object_freejoint",
)

assert object_joint >= 0

object_addr = int(model.jnt_qposadr[object_joint])

object_body = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_BODY,
    "b386_object",
)

assert object_body >= 0

# 保持XML原始物体位姿，不做碰撞规避式移动。
original_object_qpos = model.qpos0[
    object_addr:object_addr + 7
].copy()

# 初始姿态候选：仿真专用，不视为真实机器人标定。
# 全部为关节绝对角度（度）。
candidates_deg = [
    [0, 0, 0, 0, 0, 30],
    [0, -20, 20, 40, 0, 30],
    [0, -30, 30, 50, 0, 30],
    [0, -40, 40, 60, 0, 30],
    [-10, -20, 20, 40, 0, 30],
    [10, -20, 20, 40, 0, 30],
    [-20, -30, 30, 50, 0, 30],
    [20, -30, 30, 50, 0, 30],
    [0, -50, 50, 70, 0, 30],
    [0, -60, 60, 80, 0, 30],
]

def evaluate(candidate_deg):
    q = np.deg2rad(np.asarray(candidate_deg, dtype=float))

    if q.shape != (6,):
        return None

    if not np.isfinite(q).all():
        return None

    # 严格检查关节限制。
    if np.any(q < joint_ranges[:, 0]):
        return None

    if np.any(q > joint_ranges[:, 1]):
        return None

    mujoco.mj_resetData(model, data)

    data.qpos[qpos_addrs] = q

    # 显式保留原始物体自由关节状态。
    data.qpos[
        object_addr:object_addr + 7
    ] = original_object_qpos

    mujoco.mj_forward(model, data)

    severe = 0
    max_pen = 0.0
    object_contacts = 0
    environment_contacts = 0

    for i in range(data.ncon):
        contact = data.contact[i]

        penetration_mm = max(
            0.0,
            -float(contact.dist) * 1000.0,
        )

        max_pen = max(max_pen, penetration_mm)

        if penetration_mm <= 1.0:
            continue

        severe += 1

        g1 = int(contact.geom1)
        g2 = int(contact.geom2)

        b1 = int(model.geom_bodyid[g1])
        b2 = int(model.geom_bodyid[g2])

        if object_body in (b1, b2):
            object_contacts += 1
        else:
            environment_contacts += 1

    return {
        "joint_deg": list(map(float, candidate_deg)),
        "joint_rad": q.tolist(),
        "contact_count": int(data.ncon),
        "over_1mm": severe,
        "object_over_1mm": object_contacts,
        "environment_over_1mm": environment_contacts,
        "max_pen_mm": max_pen,
        "strict_collision_free": int(data.ncon) == 0,
        "severe_penetration_free": severe == 0,
    }

print("========== B407.6 SAFE INITIALIZATION ==========")
print("SCENE:", SCENE)
print("CANDIDATES:", len(candidates_deg))
print("COLLISION_GEOMETRY_ENABLED: True")
print("OBJECT_POSE_MODIFIED: False")

results = []

for index, candidate in enumerate(candidates_deg):
    result = evaluate(candidate)

    if result is None:
        print(f"CANDIDATE={index:02d} REJECTED=JOINT_RANGE")
        continue

    result["candidate_id"] = index
    results.append(result)

    print(
        f"CANDIDATE={index:02d}",
        f"CONTACTS={result['contact_count']}",
        f"OVER_1MM={result['over_1mm']}",
        f"OBJECT={result['object_over_1mm']}",
        f"ENV={result['environment_over_1mm']}",
        f"MAX_PEN_MM={result['max_pen_mm']:.3f}",
        f"STRICT_CLEAR={result['strict_collision_free']}",
    )

# 优先选择完全无接触的姿态。
strict_clear = [
    r for r in results
    if r["strict_collision_free"]
]

# 其次仅记录无严重穿透的候选，
# 但不把它误认为完全无接触。
severe_clear = [
    r for r in results
    if r["severe_penetration_free"]
]

selected = strict_clear[0] if strict_clear else None

if selected is not None:
    config = {
        "stage": "B407.6",
        "scene": str(SCENE),
        "initial_joint_deg": selected["joint_deg"],
        "initial_joint_rad": selected["joint_rad"],
        "initial_object_qpos": original_object_qpos.tolist(),
        "collision_geometry_enabled": True,
        "strict_collision_free": True,
        "physical_joint_mapping_verified": False,
        "physical_gripper_mapping_verified": False,
        "simulation_only": True,
        "hardware_deployment_allowed": False,
    }

    CONFIG.write_text(
        json.dumps(config, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

report = {
    "stage": "B407.6",
    "scene": str(SCENE),
    "candidate_count": len(candidates_deg),
    "valid_candidates": len(results),
    "strict_clear_count": len(strict_clear),
    "severe_clear_count": len(severe_clear),
    "selected": selected,
    "results": results,
    "collision_geometry_enabled": True,
    "scene_modified": False,
    "simulation_stepped": False,
    "physical_joint_mapping_verified": False,
    "active_scale": 0.0,
    "hardware_deployment_allowed": False,
}

OUT.write_text(
    json.dumps(report, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

print()
print("========== B407.6 FINAL ==========")
print("VALID_CANDIDATES:", len(results))
print("STRICT_CLEAR_COUNT:", len(strict_clear))
print("SEVERE_CLEAR_COUNT:", len(severe_clear))
print("SAFE_INIT_SELECTED:", selected is not None)
print("SCENE_MODIFIED: False")
print("SIMULATION_STEPPED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_DEPLOYMENT_ALLOWED: False")
print("REPORT:", OUT)

if selected is not None:
    print("SAFE_INIT_CONFIG:", CONFIG)
else:
    print("SAFE_INIT_CONFIG: NOT_CREATED")
    print("NEXT_ACTION: REQUIRE_VALID_INITIALIZATION")
