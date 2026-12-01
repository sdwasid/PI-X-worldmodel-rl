import os
import json
from pathlib import Path

import mujoco
import numpy as np
import pyarrow.parquet as pq

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs/b386_mujoco")
OUT = ROOT / "b386_8_78"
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
FIRST_N = 90

schema = pq.read_schema(DATA)
columns = ["episode_index", "observation.state", "action"]

if "frame_index" in schema.names:
    columns.append("frame_index")

table = pq.read_table(DATA, columns=columns)

eps = np.asarray(
    table["episode_index"].to_numpy(),
    dtype=int
)

indices = np.flatnonzero(eps == EPISODE)

assert len(indices) > FIRST_N

if "frame_index" in columns:
    frames = np.asarray(
        table["frame_index"].to_numpy(),
        dtype=int
    )
    indices = indices[np.argsort(frames[indices])]

states = np.asarray(
    [
        table["observation.state"][int(i)].as_py()
        for i in indices
    ],
    dtype=float
)

actions = np.asarray(
    [
        table["action"][int(i)].as_py()
        for i in indices
    ],
    dtype=float
)

assert states.ndim == 2 and states.shape[1] >= 6
assert actions.ndim == 2 and actions.shape[1] == 6
assert np.isfinite(states).all()
assert np.isfinite(actions).all()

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
    result = mujoco.mj_name2id(m, kind, name)
    assert result >= 0, name
    return int(result)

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

object_id = get_id(
    mujoco.mjtObj.mjOBJ_BODY,
    "b386_object"
)

mujoco.mj_resetData(m, d)
mujoco.mj_forward(m, d)

target = d.xpos[object_id].copy()

lower = np.array([
    max(
        m.jnt_range[j, 0],
        m.actuator_ctrlrange[a, 0]
    )
    for j, a in zip(jids[:5], aids[:5])
])

upper = np.array([
    min(
        m.jnt_range[j, 1],
        m.actuator_ctrlrange[a, 1]
    )
    for j, a in zip(jids[:5], aids[:5])
])

glo, ghi = m.actuator_ctrlrange[aids[5]]

def project_trajectory(values):
    distances = []
    tip_positions = []
    clipped_frames = 0
    clipped_by_joint = np.zeros(5, dtype=int)

    for v in values:

        raw = np.deg2rad(v[:5])

        outside = (raw < lower) | (raw > upper)

        clipped_frames += int(outside.any())
        clipped_by_joint += outside.astype(int)

        q = np.clip(raw, lower, upper)

        d.qpos[qids[:5]] = q
        d.qpos[qids[5]] = (
            glo
            + np.clip(v[5], 0, 100) / 100
            * (ghi - glo)
        )

        mujoco.mj_forward(m, d)

        f = np.mean(d.geom_xpos[fixed], axis=0)
        a = np.mean(d.geom_xpos[moving], axis=0)

        tip = (f + a) / 2

        tip_positions.append(tip.copy())

        distances.append(
            np.linalg.norm(tip - target) * 100
        )

    return {
        "distance_cm": np.asarray(distances),
        "tips": np.asarray(tip_positions),
        "clipped_frames": clipped_frames,
        "clipped_by_joint": clipped_by_joint.tolist(),
    }

print("========== B386.8.78 MAPPING AUDIT ==========")

print("EPISODE:", EPISODE)
print("EPISODE_FRAMES:", len(indices))

print(
    "TARGET_XYZ:",
    np.round(target, 5).tolist()
)

print("\n===== DATASET ACTION / STATE =====")

print(
    "FIRST_STATE:",
    np.round(states[0, :6], 3).tolist()
)

print(
    "FIRST_ACTION:",
    np.round(actions[0], 3).tolist()
)

print(
    "STATE_LAST:",
    np.round(states[-1, :6], 3).tolist()
)

print(
    "ACTION_LAST:",
    np.round(actions[-1], 3).tolist()
)

print(
    "STATE_RANGE_MIN:",
    np.round(states[:, :6].min(axis=0), 3).tolist()
)

print(
    "STATE_RANGE_MAX:",
    np.round(states[:, :6].max(axis=0), 3).tolist()
)

print(
    "ACTION_RANGE_MIN:",
    np.round(actions.min(axis=0), 3).tolist()
)

print(
    "ACTION_RANGE_MAX:",
    np.round(actions.max(axis=0), 3).tolist()
)

# 比较同一帧 action/state，以及下一帧 state。
same_error = np.abs(actions[:, :5] - states[:, :5])

next_error = np.abs(
    actions[:-1, :5] - states[1:, :5]
)

print(
    "MEDIAN_ACTION_STATE_DIFF_DEG:",
    np.round(np.median(same_error, axis=0), 3).tolist()
)

print(
    "MEDIAN_ACTION_NEXT_STATE_DIFF_DEG:",
    np.round(np.median(next_error, axis=0), 3).tolist()
)

print("\n===== KINEMATIC PROJECTION =====")

s = project_trajectory(states)
a = project_trajectory(actions)

def stats(name, result):
    x = result["distance_cm"]

    first = x[:FIRST_N]

    print(f"\n{name}")

    print(
        "FIRST_90_INITIAL_CM:",
        round(float(first[0]), 4)
    )

    print(
        "FIRST_90_MIN_CM:",
        round(float(first.min()), 4)
    )

    print(
        "FIRST_90_CLOSEST_FRAME:",
        int(first.argmin())
    )

    print(
        "FIRST_90_FINAL_CM:",
        round(float(first[-1]), 4)
    )

    print(
        "FULL_EPISODE_MIN_CM:",
        round(float(x.min()), 4)
    )

    print(
        "FULL_EPISODE_CLOSEST_FRAME:",
        int(x.argmin())
    )

    print(
        "FULL_EPISODE_FINAL_CM:",
        round(float(x[-1]), 4)
    )

    print(
        "OUT_OF_RANGE_FRAMES:",
        result["clipped_frames"]
    )

    print(
        "OUT_OF_RANGE_BY_JOINT:",
        result["clipped_by_joint"]
    )

stats("OBSERVATION_STATE", s)
stats("DEMONSTRATION_ACTION", a)

print("\n===== FINAL REPORT =====")

print("EPISODE_FRAMES:", len(indices))

print(
    "STATE_FIRST90_MIN_CM:",
    round(float(s["distance_cm"][:FIRST_N].min()), 4)
)

print(
    "ACTION_FIRST90_MIN_CM:",
    round(float(a["distance_cm"][:FIRST_N].min()), 4)
)

print(
    "STATE_FULL_MIN_CM:",
    round(float(s["distance_cm"].min()), 4)
)

print(
    "ACTION_FULL_MIN_CM:",
    round(float(a["distance_cm"].min()), 4)
)

print(
    "STATE_FULL_CLOSEST_FRAME:",
    int(s["distance_cm"].argmin())
)

print(
    "ACTION_FULL_CLOSEST_FRAME:",
    int(a["distance_cm"].argmin())
)

print(
    "STATE_OUT_OF_RANGE_FRAMES:",
    s["clipped_frames"]
)

print(
    "ACTION_OUT_OF_RANGE_FRAMES:",
    a["clipped_frames"]
)

print(
    "GEOMETRY_CONSISTENT_WITH_TARGET_WITHIN_3CM:",
    bool(
        min(
            float(s["distance_cm"].min()),
            float(a["distance_cm"].min())
        ) < 3.0
    )
)

report = {
    "stage": "B386.8.78",
    "episode": EPISODE,
    "episode_frames": len(indices),
    "target_xyz": target.tolist(),
    "state_distance_cm": s["distance_cm"].tolist(),
    "action_distance_cm": a["distance_cm"].tolist(),
    "state_clipped_frames": s["clipped_frames"],
    "action_clipped_frames": a["clipped_frames"],
    "same_error_median_deg": np.median(
        same_error, axis=0
    ).tolist(),
    "next_error_median_deg": np.median(
        next_error, axis=0
    ).tolist(),
    "simulation_only": True,
    "active_scale": 0.0,
}

path = OUT / "mapping_audit_report.json"

path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("REPORT_SAVED:", path)

print("\n===== SAFETY =====")
print("ACTIVE_SCALE: 0.0")
print("PHYSICS_STEPS: 0")
print("ACT_INFERENCE: NO")
print("PPO_TRAINING: NO")
print("XML_MODIFIED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")

print("\nB386_8_78_COMPLETE")
