import os
import json
from pathlib import Path

import mujoco
import numpy as np
import pyarrow.parquet as pq

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs/b386_mujoco")
OUT = ROOT / "b386_8_82"
OUT.mkdir(parents=True, exist_ok=True)

SCENE = (
    Path.home()
    / "mujoco_menagerie/robotstudio_so101"
    / "scene_b386_act70_visual_v6.xml"
)

DATA = (
    Path.home()
    / ".cache/huggingface/lerobot/local"
    / "so101_pick_place_left_to_right_final75"
    / "data/chunk-000/file-000.parquet"
)

assert SCENE.is_file()
assert DATA.is_file()

EPISODE = 27

table = pq.read_table(
    DATA,
    columns=[
        "episode_index",
        "observation.state",
        "action",
        "frame_index",
    ],
)

eps = np.asarray(
    table["episode_index"].to_numpy(),
    dtype=int,
)

frames = np.asarray(
    table["frame_index"].to_numpy(),
    dtype=int,
)

indices = np.flatnonzero(eps == EPISODE)
indices = indices[np.argsort(frames[indices])]

state = np.asarray(
    [
        table["observation.state"][int(i)].as_py()
        for i in indices
    ],
    dtype=float,
)

action = np.asarray(
    [
        table["action"][int(i)].as_py()
        for i in indices
    ],
    dtype=float,
)

assert state.shape[1] >= 6
assert action.shape[1] >= 6

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

def get_id(kind, name):
    idx = mujoco.mj_name2id(m, kind, name)
    assert idx >= 0, name
    return int(idx)

jids = [
    get_id(mujoco.mjtObj.mjOBJ_JOINT, n)
    for n in NAMES
]

aids = [
    get_id(mujoco.mjtObj.mjOBJ_ACTUATOR, n)
    for n in NAMES
]

qids = [
    int(m.jnt_qposadr[j])
    for j in jids
]

lower = np.array([
    max(
        m.jnt_range[j, 0],
        m.actuator_ctrlrange[a, 0],
    )
    for j, a in zip(jids[:5], aids[:5])
])

upper = np.array([
    min(
        m.jnt_range[j, 1],
        m.actuator_ctrlrange[a, 1],
    )
    for j, a in zip(jids[:5], aids[:5])
])

glo, ghi = m.actuator_ctrlrange[aids[5]]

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

object_geom = get_id(
    mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom"
)

assert (
    m.geom_type[object_geom]
    == mujoco.mjtGeom.mjGEOM_BOX
)

mujoco.mj_resetData(m, d)
mujoco.mj_forward(m, d)

center = d.geom_xpos[object_geom].copy()
rotation = d.geom_xmat[object_geom].reshape(3, 3).copy()
half_size = m.geom_size[object_geom].copy()

def compute_tips(values):
    tips = []

    for row in values:

        q = np.clip(
            np.deg2rad(row[:5]),
            lower,
            upper,
        )

        d.qpos[qids[:5]] = q

        d.qpos[qids[5]] = (
            glo
            + np.clip(row[5], 0, 100) / 100
            * (ghi - glo)
        )

        mujoco.mj_forward(m, d)

        p1 = np.mean(
            d.geom_xpos[fixed],
            axis=0,
        )

        p2 = np.mean(
            d.geom_xpos[moving],
            axis=0,
        )

        tips.append((p1 + p2) / 2)

    return np.asarray(tips)

def box_surface_distances(tips, offset):
    shifted_center = center + offset

    local = (
        tips - shifted_center
    ) @ rotation

    nearest = np.clip(
        local,
        -half_size,
        half_size,
    )

    return np.linalg.norm(
        local - nearest,
        axis=1,
    ) * 100

def longest_run(mask):
    best = 0
    count = 0

    for value in mask:
        if value:
            count += 1
            best = max(best, count)
        else:
            count = 0

    return best

print("========== B386.8.82 TARGET ALIGNMENT ==========")

print("EPISODE:", EPISODE)
print("FRAMES:", len(indices))
print("SCENE:", SCENE.name)

print(
    "ORIGINAL_TARGET_XYZ:",
    np.round(center, 5).tolist()
)

print("\n===== PROJECT DEMONSTRATION =====")

tips = {
    "STATE": compute_tips(state),
    "ACTION": compute_tips(action),
}

# 全程数据保留；另外单独报告中段轨迹。
# 中段窗口是诊断窗口，并非已标注的真实抓取阶段。
window_start = 130
window_end = min(281, len(indices))

assert window_start < window_end

offsets = {
    "ORIGINAL": [0.0, 0.0, 0.0],
    "ACTION_OFFSET": [-0.001626, 0.027010, 0.0],
    "STATE_OFFSET": [0.0, 0.034054, 0.0],
    "Y_PLUS_2P7CM": [0.0, 0.027, 0.0],
    "Y_MINUS_2P7CM": [0.0, -0.027, 0.0],
}

results = {}

for name, offset_list in offsets.items():

    offset = np.asarray(offset_list, dtype=float)

    results[name] = {}

    print(f"\n===== {name} =====")

    print(
        "TARGET_SHIFT_CM:",
        np.round(offset * 100, 4).tolist()
    )

    for label in ("STATE", "ACTION"):

        distances = box_surface_distances(
            tips[label],
            offset,
        )

        middle = distances[
            window_start:window_end
        ]

        within_1 = distances <= 1.0
        within_2 = distances <= 2.0
        middle_within_2 = middle <= 2.0

        row = {
            "full_min_cm":
                float(distances.min()),
            "full_closest_frame":
                int(distances.argmin()),
            "middle_min_cm":
                float(middle.min()),
            "full_within_1cm_frames":
                int(within_1.sum()),
            "full_within_2cm_frames":
                int(within_2.sum()),
            "middle_within_2cm_frames":
                int(middle_within_2.sum()),
            "longest_within_2cm_run":
                int(longest_run(within_2)),
        }

        results[name][label] = row

        print(
            label,
            "FULL_MIN_CM:",
            round(row["full_min_cm"], 4),
            "CLOSEST_FRAME:",
            row["full_closest_frame"],
            "WITHIN_1CM_FRAMES:",
            row["full_within_1cm_frames"],
            "WITHIN_2CM_FRAMES:",
            row["full_within_2cm_frames"],
            "MIDDLE_WITHIN_2CM_FRAMES:",
            row["middle_within_2cm_frames"],
            "LONGEST_RUN:",
            row["longest_within_2cm_run"],
        )

print("\n===== FINAL REPORT =====")

for name, value in results.items():

    print(
        "CASE:", name,
        "SHIFT_CM:",
        np.round(
            np.asarray(offsets[name]) * 100,
            4,
        ).tolist(),
    )

    for label in ("STATE", "ACTION"):

        row = value[label]

        print(
            label,
            "MIN_CM:",
            round(row["full_min_cm"], 4),
            "WITHIN_1CM:",
            row["full_within_1cm_frames"],
            "WITHIN_2CM:",
            row["full_within_2cm_frames"],
            "LONGEST_RUN:",
            row["longest_within_2cm_run"],
        )

output = OUT / "target_alignment_report.json"

output.write_text(
    json.dumps(
        {
            "stage": "B386.8.82",
            "episode": EPISODE,
            "frames": len(indices),
            "original_target_xyz": center.tolist(),
            "offsets_m": offsets,
            "diagnostic_middle_window": [
                window_start,
                window_end,
            ],
            "results": results,
            "kinematic_projection_only": True,
            "calibrated": False,
            "active_scale": 0.0,
        },
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)

print("REPORT_SAVED:", output)

print("\n===== SAFETY =====")
print("TARGET_POSITION_MODIFIED: NO")
print("XML_MODIFIED: NO")
print("PHYSICS_STEPS: 0")
print("ACT_INFERENCE: NO")
print("PPO_TRAINING: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")

print("\nB386_8_82_COMPLETE")
