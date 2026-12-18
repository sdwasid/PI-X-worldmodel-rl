import os
import json
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path.cwd()

SCENE = ROOT / (
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/"
    "scene_b388_1_gap50.xml"
)

OUT = ROOT / (
    "outputs/b396_mujoco/"
    "b396_62_actuator_mapping"
)

assert SCENE.is_file(), SCENE

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

jid = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_JOINT,
    "gripper",
)

assert jid >= 0
assert model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_HINGE

qadr = int(model.jnt_qposadr[jid])

FIXED_NAMES = [
    "fixed_jaw_sph_tip1",
    "fixed_jaw_sph_tip2",
    "fixed_jaw_sph_tip3",
]

MOVING_NAMES = [
    "moving_jaw_sph_tip1",
    "moving_jaw_sph_tip2",
    "moving_jaw_sph_tip3",
]

fixed_ids = [
    mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_GEOM,
        name,
    )
    for name in FIXED_NAMES
]

moving_ids = [
    mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_GEOM,
        name,
    )
    for name in MOVING_NAMES
]

assert all(gid >= 0 for gid in fixed_ids)
assert all(gid >= 0 for gid in moving_ids)

print("========== B396.62.4 APERTURE AUDIT ==========")
print("SCENE:", SCENE)
print("GRIPPER_JOINT_ID:", jid)
print("GRIPPER_QPOS_ADDRESS:", qadr)

records = []

for angle_deg in [
    15.0,
    14.725,
    14.7,
]:

    data.qpos[qadr] = np.deg2rad(angle_deg)

    # Forward kinematics only; no time integration.
    mujoco.mj_forward(model, data)

    fixed_points = np.asarray([
        data.geom_xpos[gid].copy()
        for gid in fixed_ids
    ])

    moving_points = np.asarray([
        data.geom_xpos[gid].copy()
        for gid in moving_ids
    ])

    fixed_center = fixed_points.mean(axis=0)
    moving_center = moving_points.mean(axis=0)

    center_distance_mm = (
        np.linalg.norm(
            moving_center - fixed_center
        ) * 1000.0
    )

    pair_distances_mm = []

    for i in range(3):
        d = (
            np.linalg.norm(
                moving_points[i] - fixed_points[i]
            ) * 1000.0
        )
        pair_distances_mm.append(float(d))

    record = {
        "angle_deg": angle_deg,
        "fixed_center_xyz": fixed_center.tolist(),
        "moving_center_xyz": moving_center.tolist(),
        "center_distance_mm": float(center_distance_mm),
        "pair_distances_mm": pair_distances_mm,
    }

    records.append(record)

    print()
    print("ANGLE_DEG:", angle_deg)
    print(
        "CENTER_DISTANCE_MM:",
        round(center_distance_mm, 9),
    )
    print(
        "PAIR_DISTANCES_MM:",
        [round(v, 9) for v in pair_distances_mm],
    )

baseline = records[0]["center_distance_mm"]

print()
print("========== APERTURE DIRECTION ==========")

for record in records[1:]:

    delta = record["center_distance_mm"] - baseline

    if delta < -1e-9:
        direction = "CLOSING"
    elif delta > 1e-9:
        direction = "OPENING"
    else:
        direction = "UNCHANGED"

    print()
    print("ANGLE_DEG:", record["angle_deg"])
    print("CENTER_DISTANCE_CHANGE_MM:", round(delta, 9))
    print("DIRECTION:", direction)

OUT.mkdir(parents=True, exist_ok=True)

dst = OUT / "B396_62_4_APERTURE.json"

dst.write_text(
    json.dumps(
        {
            "experiment": "B396.62.4",
            "scene": str(SCENE),
            "records": records,
            "active_scale": 0.0,
            "simulation_time_advanced": False,
            "training_started": False,
            "hardware_deployment_allowed": False,
        },
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)

print()
print("========== B396.62.4 SUMMARY ==========")
print("KINEMATIC_FRAMES:", len(records))
print("ACTIVE_SCALE: 0.0")
print("SIMULATION_TIME_ADVANCED: False")
print("TRAINING_STARTED: False")
print("HARDWARE_DEPLOYMENT_ALLOWED: False")
print("RESULT_FILE:", dst)
print("B396.62.4 APERTURE AUDIT COMPLETE")
