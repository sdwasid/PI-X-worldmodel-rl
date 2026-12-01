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

DATA = ROOT / (
    "outputs/b402_mujoco/b402_5/"
    "B402_5_REAL_STATES.npz"
)

OUT = ROOT / (
    "outputs/b407_mujoco/b407_2/"
    "B407_2_REPORT.json"
)

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

with np.load(DATA, allow_pickle=False) as f:
    states = np.asarray(f["states"], dtype=np.float64)

assert states.shape == (20, 6)
assert model.nq == 13

object_joint = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_JOINT,
    "b386_object_freejoint",
)

assert object_joint >= 0

object_qposadr = int(
    model.jnt_qposadr[object_joint]
)

assert object_qposadr == 6

object_body = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_BODY,
    "b386_object",
)

assert object_body >= 0

original_qpos = model.qpos0.copy()

original_object_xyz = original_qpos[
    object_qposadr:object_qposadr + 3
].copy()

print("========== B407.2 OBJECT INITIALIZATION ==========")

print("ORIGINAL_OBJECT_XYZ:", original_object_xyz)
print("OBJECT_QPOS_ADDRESS:", object_qposadr)

# 仅在原始物体位置附近进行有限扰动诊断。
# 不改变物体旋转，不修改XML。
offsets = [
    (0.0, 0.0, 0.0),
    (-0.02, 0.0, 0.0),
    (0.02, 0.0, 0.0),
    (0.0, -0.02, 0.0),
    (0.0, 0.02, 0.0),
    (-0.02, -0.02, 0.0),
    (-0.02, 0.02, 0.0),
    (0.02, -0.02, 0.0),
    (0.02, 0.02, 0.0),
]

results = []

print()
print("========== OBJECT POSE SCREENING ==========")

for offset in offsets:

    total_severe = 0
    object_severe = 0
    nonobject_severe = 0
    max_pen = 0.0

    for state in states:

        mujoco.mj_resetData(model, data)

        # 暂定映射，仅用于离线诊断。
        data.qpos[:5] = np.deg2rad(state[:5])

        data.qpos[
            object_qposadr:object_qposadr + 3
        ] = original_object_xyz + np.asarray(offset)

        mujoco.mj_forward(model, data)

        for k in range(data.ncon):

            contact = data.contact[k]

            penetration_mm = max(
                0.0,
                -float(contact.dist) * 1000.0,
            )

            max_pen = max(
                max_pen,
                penetration_mm,
            )

            if penetration_mm <= 1.0:
                continue

            total_severe += 1

            g1 = int(contact.geom1)
            g2 = int(contact.geom2)

            b1 = int(model.geom_bodyid[g1])
            b2 = int(model.geom_bodyid[g2])

            if object_body in (b1, b2):
                object_severe += 1
            else:
                nonobject_severe += 1

    item = {
        "offset_xyz_m": list(offset),
        "total_over_1mm": total_severe,
        "object_over_1mm": object_severe,
        "nonobject_over_1mm": nonobject_severe,
        "max_pen_mm": max_pen,
    }

    results.append(item)

    print(
        "OFFSET:", offset,
        "TOTAL:", total_severe,
        "OBJECT:", object_severe,
        "NONOBJECT:", nonobject_severe,
        "MAX_PEN_MM:", round(max_pen, 3),
    )

baseline = results[0]

best = min(
    results,
    key=lambda x: x["total_over_1mm"],
)

print()
print("========== B407.2 FINAL ==========")

print(
    "BASELINE_TOTAL:",
    baseline["total_over_1mm"],
)

print(
    "BEST_DIAGNOSTIC_OFFSET:",
    best["offset_xyz_m"],
)

print(
    "BEST_TOTAL:",
    best["total_over_1mm"],
)

print(
    "BEST_OBJECT_CONTACTS:",
    best["object_over_1mm"],
)

print(
    "BEST_NONOBJECT_CONTACTS:",
    best["nonobject_over_1mm"],
)

print("OBJECT_POSE_ALIGNED: False")
print("COORDINATE_MAPPING_VERIFIED: False")
print("SCENE_MODIFIED: False")
print("SIMULATION_STEPPED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_DEPLOYMENT_ALLOWED: False")

report = {
    "stage": "B407.2",
    "original_object_xyz": original_object_xyz.tolist(),
    "results": results,
    "best_diagnostic": best,
    "object_pose_aligned": False,
    "coordinate_mapping_verified": False,
    "scene_modified": False,
    "simulation_stepped": False,
    "active_scale": 0.0,
    "hardware_deployment_allowed": False,
}

OUT.write_text(
    json.dumps(
        report,
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)

print("REPORT:", OUT)
