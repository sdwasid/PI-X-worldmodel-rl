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
    / "scene_b386_act70_visual_v7.xml"
)

DATA = (
    Path.home()
    / ".cache/huggingface/lerobot/local"
    / "so101_pick_place_left_to_right_final75"
    / "data/chunk-000/file-000.parquet"
)

OUT = Path("outputs/b386_mujoco/b386_9_00")
OUT.mkdir(parents=True, exist_ok=True)

assert SCENE.is_file()
assert DATA.is_file()

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

def get_id(kind, name):
    i = mujoco.mj_name2id(m, kind, name)
    assert i >= 0, name
    return int(i)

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

table_id = get_id(
    mujoco.mjtObj.mjOBJ_GEOM,
    "b386_table"
)

base_id = get_id(
    mujoco.mjtObj.mjOBJ_BODY,
    "base"
)

assert int(m.geom_type[table_id]) == int(
    mujoco.mjtGeom.mjGEOM_BOX
)

original_table_pos = m.geom_pos[table_id].copy()
table_half_height = float(m.geom_size[table_id, 2])

def is_robot(body):
    body = int(body)
    while body > 0:
        if body == base_id:
            return True
        body = int(m.body_parentid[body])
    return False

dataset = pq.read_table(
    DATA,
    columns=[
        "episode_index",
        "frame_index",
        "observation.state",
        "action",
    ],
)

eps = np.asarray(
    dataset["episode_index"].to_numpy(),
    dtype=int
)

frames = np.asarray(
    dataset["frame_index"].to_numpy(),
    dtype=int
)

indices = np.flatnonzero(eps == 27)
indices = indices[np.argsort(frames[indices])]

assert len(indices) == 359

def load_poses(column):
    return np.asarray(
        [
            dataset[column][int(i)].as_py()
            for i in indices
        ],
        dtype=float,
    )

poses = {
    "state": load_poses("observation.state"),
    "action": load_poses("action"),
}

def pose_to_qpos(pose):
    q = np.empty(6, dtype=float)

    q[:5] = np.deg2rad(pose[:5])

    lo, hi = m.actuator_ctrlrange[aids[5]]

    q[5] = (
        lo
        + np.clip(pose[5], 0, 100) / 100
        * (hi - lo)
    )

    return q

def check(height, label):
    # 仅改变内存中的桌面几何高度。
    m.geom_pos[table_id, 2] = (
        height - table_half_height
    )

    collision_frames = 0
    max_depth_mm = 0.0
    first_collision = None

    for frame, pose in enumerate(poses[label]):
        mujoco.mj_resetData(m, d)

        d.qpos[qids] = pose_to_qpos(pose)

        # 不执行 mj_step。
        mujoco.mj_forward(m, d)

        penetration = 0.0

        for k in range(d.ncon):
            c = d.contact[k]

            g1 = int(c.geom1)
            g2 = int(c.geom2)

            if g1 == table_id:
                other = g2
            elif g2 == table_id:
                other = g1
            else:
                continue

            if not is_robot(m.geom_bodyid[other]):
                continue

            if float(c.dist) < 0:
                penetration = max(
                    penetration,
                    -float(c.dist) * 1000
                )

        if penetration > 0:
            collision_frames += 1
            if first_collision is None:
                first_collision = frame

        max_depth_mm = max(
            max_depth_mm,
            penetration
        )

    return {
        "table_top_m": height,
        "source": label,
        "collision_frames": collision_frames,
        "max_penetration_mm": round(max_depth_mm, 3),
        "first_collision_frame": first_collision,
    }

print("========== B386.9.00 TABLE HEIGHT SENSITIVITY ==========")
print("EPISODE: 27")
print("TOTAL_FRAMES: 359")
print("BASELINE_TABLE_TOP_M: 0.1")
print("SCENE_XML_MODIFIED: NO")

results = []

for height in (0.10, 0.05, 0.00, -0.05, -0.10):
    for label in ("state", "action"):
        r = check(height, label)
        results.append(r)

        print(
            "TABLE_TOP_M:", f"{height:+.3f}",
            "SOURCE:", label,
            "COLLISION_FRAMES:", r["collision_frames"],
            "MAX_DEPTH_MM:", r["max_penetration_mm"],
            "FIRST_FRAME:", r["first_collision_frame"],
        )

# 恢复内存中的原始值。
m.geom_pos[table_id] = original_table_pos

baseline = {
    r["source"]: r
    for r in results
    if abs(r["table_top_m"] - 0.1) < 1e-9
}

assert baseline["state"]["collision_frames"] == 211, (
    "STATE_BASELINE_MISMATCH",
    baseline["state"]
)

assert baseline["action"]["collision_frames"] == 149, (
    "ACTION_BASELINE_MISMATCH",
    baseline["action"]
)

output = OUT / "table_height_sensitivity.json"

output.write_text(
    json.dumps(
        {
            "stage": "B386.9.00",
            "results": results,
            "simulation_only": True,
            "active_scale": 0.0,
        },
        indent=2,
    ),
    encoding="utf-8",
)

print("\n===== FINAL REPORT =====")
print("BASELINE_REPRODUCED: PASS")
print("REPORT_SAVED:", output)
print("ROBOT_JOINT_MAPPING_MODIFIED: NO")
print("ACTUATOR_FORCE_LIMIT_MODIFIED: NO")
print("SCENE_XML_MODIFIED: NO")
print("PHYSICS_STEPS: 0")
print("ACT_INFERENCE: NO")
print("PPO_TRAINING: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")
print("B386_9_00_COMPLETE")
