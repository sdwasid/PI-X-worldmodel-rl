import os
import json
from pathlib import Path

import mujoco
import numpy as np
import pyarrow.parquet as pq

assert os.environ.get("ACTIVE_SCALE") == "0.0"

SCENE = (
    Path.home()
    / "mujoco_menagerie/robotstudio_so101"
    / "scene_b386_act70_visual_v8.xml"
)

DATA = (
    Path.home()
    / ".cache/huggingface/lerobot/local"
    / "so101_pick_place_left_to_right_final75"
    / "data/chunk-000/file-000.parquet"
)

OUT = Path("outputs/b386_mujoco/b386_9_08")

assert SCENE.is_file()
assert DATA.is_file()

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

def get_id(kind, name):
    idx = mujoco.mj_name2id(m, kind, name)
    assert idx >= 0, name
    return int(idx)

names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

jids = [
    get_id(mujoco.mjtObj.mjOBJ_JOINT, name)
    for name in names
]

aids = [
    get_id(mujoco.mjtObj.mjOBJ_ACTUATOR, name)
    for name in names
]

qids = [
    int(m.jnt_qposadr[jid])
    for jid in jids
]

fixed_gid = get_id(
    mujoco.mjtObj.mjOBJ_GEOM,
    "fixed_jaw_sph_tip1"
)

moving_gid = get_id(
    mujoco.mjtObj.mjOBJ_GEOM,
    "moving_jaw_sph_tip1"
)

object_gid = get_id(
    mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom"
)

gripper_aid = aids[5]
gripper_jid = jids[5]

assert int(m.actuator_trnid[gripper_aid, 0]) == gripper_jid

lo, hi = m.actuator_ctrlrange[gripper_aid]

def gripper_to_sim(value):
    return (
        lo
        + np.clip(value, 0, 100) / 100
        * (hi - lo)
    )

table = pq.read_table(
    DATA,
    columns=[
        "episode_index",
        "frame_index",
        "observation.state",
        "action",
    ],
)

eps = np.asarray(
    table["episode_index"].to_numpy(),
    dtype=int
)

frames = np.asarray(
    table["frame_index"].to_numpy(),
    dtype=int
)

idx = np.flatnonzero(eps == 27)
idx = idx[np.argsort(frames[idx])]

assert len(idx) == 359

states = np.asarray([
    table["observation.state"][int(i)].as_py()
    for i in idx
], dtype=float)

actions = np.asarray([
    table["action"][int(i)].as_py()
    for i in idx
], dtype=float)

def examine_pose(pose, gripper_value=None):

    if gripper_value is None:
        gripper_value = float(pose[5])

    mujoco.mj_resetData(m, d)

    d.qpos[qids[:5]] = np.deg2rad(pose[:5])
    d.qpos[qids[5]] = gripper_to_sim(gripper_value)

    mujoco.mj_forward(m, d)

    fixed = d.geom_xpos[fixed_gid].copy()
    moving = d.geom_xpos[moving_gid].copy()
    obj = d.geom_xpos[object_gid].copy()

    return {
        "gripper_value": float(gripper_value),
        "sim_gripper_rad": float(d.qpos[qids[5]]),
        "tip_center_distance_mm": float(
            np.linalg.norm(moving - fixed) * 1000
        ),
        "fixed_to_object_mm": float(
            np.linalg.norm(fixed - obj) * 1000
        ),
        "moving_to_object_mm": float(
            np.linalg.norm(moving - obj) * 1000
        ),
        "fixed_xyz": fixed.tolist(),
        "moving_xyz": moving.tolist(),
    }

print("========== B386.9.08 GRIPPER MAPPING AUDIT ==========")

print("SCENE: V8")
print("EPISODE: 27")
print("TOTAL_FRAMES:", len(actions))

print("\n===== GRIPPER ACTUATOR CONFIG =====")

print(
    "JOINT_RANGE:",
    m.jnt_range[gripper_jid].tolist()
)

print(
    "ACTUATOR_CTRL_RANGE:",
    m.actuator_ctrlrange[gripper_aid].tolist()
)

print(
    "GRIPPER_GEAR:",
    m.actuator_gear[gripper_aid].tolist()
)

print("\n===== GRIPPER 0-100 STATIC MAPPING =====")

mapping = []

for value in (0, 15, 30, 50, 70, 85, 100):

    r = examine_pose(actions[0], value)
    mapping.append(r)

    print(
        "LEROBOT_GRIPPER:", value,
        "SIM_JOINT_RAD:",
        round(r["sim_gripper_rad"], 5),
        "TIP_DISTANCE_MM:",
        round(r["tip_center_distance_mm"], 3)
    )

gap0 = mapping[0]["tip_center_distance_mm"]
gap100 = mapping[-1]["tip_center_distance_mm"]

if gap100 > gap0 + 1:
    direction = "VALUE_INCREASES_OPENING"
elif gap100 < gap0 - 1:
    direction = "VALUE_INCREASES_CLOSING"
else:
    direction = "NO_SIGNIFICANT_TIP_DISTANCE_CHANGE"

print("MAPPING_DIRECTION:", direction)

print("\n===== REAL EP27 GRIPPER DISTRIBUTION =====")

for label, data in (
    ("OBSERVATION", states),
    ("ACTION", actions),
):
    x = data[:, 5]

    print(
        label,
        "MIN:", round(float(x.min()), 4),
        "MEDIAN:", round(float(np.median(x)), 4),
        "MAX:", round(float(x.max()), 4)
    )

print("\n===== CRITICAL FRAMES =====")

critical = []

for step in (
    1, 56, 89, 110, 160, 171,
    172, 180, 190, 200, 207,
    220, 230, 239, 260, 359
):
    pose = actions[step - 1]

    r = examine_pose(pose)
    r["step"] = step
    critical.append(r)

    print(
        "STEP:", step,
        "ACTION_GRIPPER:", round(r["gripper_value"], 3),
        "TIP_DISTANCE_MM:",
        round(r["tip_center_distance_mm"], 3),
        "FIXED_TO_OBJECT_MM:",
        round(r["fixed_to_object_mm"], 3),
        "MOVING_TO_OBJECT_MM:",
        round(r["moving_to_object_mm"], 3),
    )

print("\n===== OBJECT SIZE =====")

assert int(m.geom_type[object_gid]) == int(
    mujoco.mjtGeom.mjGEOM_BOX
)

object_size = (
    m.geom_size[object_gid] * 2 * 1000
)

print(
    "OBJECT_FULL_SIZE_MM:",
    np.round(object_size, 3).tolist()
)

print("\n===== FINAL REPORT =====")

print("MAPPING_DIRECTION:", direction)

print(
    "GAP_AT_GRIPPER_0_MM:",
    round(gap0, 3)
)

print(
    "GAP_AT_GRIPPER_100_MM:",
    round(gap100, 3)
)

print(
    "EP27_ACTION_GRIPPER_RANGE:",
    [
        round(float(actions[:, 5].min()), 3),
        round(float(actions[:, 5].max()), 3),
    ]
)

print(
    "OBJECT_FULL_SIZE_MM:",
    np.round(object_size, 3).tolist()
)

output = OUT / "gripper_mapping_report.json"

output.write_text(
    json.dumps({
        "stage": "B386.9.08",
        "mapping_direction": direction,
        "mapping": mapping,
        "critical_frames": critical,
        "object_size_mm": object_size.tolist(),
        "simulation_only": True,
        "active_scale": 0.0,
    }, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("REPORT_SAVED:", output)

print("PHYSICS_STEPS: 0")
print("XML_MODIFIED: NO")
print("COLLISION_DISABLED: NO")
print("ACT_INFERENCE: NO")
print("PPO_TRAINING: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")

print("\nB386_9_08_COMPLETE")
