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
    / "scene_b386_act70_visual_v6.xml"
)

DATA = (
    Path.home()
    / ".cache/huggingface/lerobot/local"
    / "so101_pick_place_left_to_right_final75"
    / "data/chunk-000/file-000.parquet"
)

OUT = Path("outputs/b386_mujoco/b386_8_79")
OUT.mkdir(parents=True, exist_ok=True)

assert SCENE.is_file(), SCENE
assert DATA.is_file(), DATA

m = mujoco.MjModel.from_xml_path(str(SCENE))

names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
]

columns = ["episode_index", "observation.state", "action"]

schema = pq.read_schema(DATA)
if "frame_index" in schema.names:
    columns.append("frame_index")

t = pq.read_table(DATA, columns=columns)
episodes = np.asarray(t["episode_index"].to_numpy(), dtype=int)

indices = np.flatnonzero(episodes == 27)
assert len(indices) > 0

if "frame_index" in columns:
    frames = np.asarray(t["frame_index"].to_numpy(), dtype=int)
    indices = indices[np.argsort(frames[indices])]

state = np.asarray(
    [t["observation.state"][int(i)].as_py() for i in indices],
    dtype=float,
)

action = np.asarray(
    [t["action"][int(i)].as_py() for i in indices],
    dtype=float,
)

assert state.shape[1] >= 6
assert action.shape[1] >= 6
assert np.isfinite(state).all()
assert np.isfinite(action).all()

records = []

print("========== B386.8.79 JOINT RANGE AUDIT ==========")
print("EPISODE: 27")
print("FRAMES:", len(indices))
print("SCENE:", SCENE.name)

for j, name in enumerate(names):

    jid = mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_JOINT, name
    )

    aid = mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_ACTUATOR, name
    )

    assert jid >= 0, name
    assert aid >= 0, name

    joint_range = np.rad2deg(m.jnt_range[jid])
    actuator_range = np.rad2deg(m.actuator_ctrlrange[aid])

    low = max(joint_range[0], actuator_range[0])
    high = min(joint_range[1], actuator_range[1])

    assert low < high

    row = {
        "joint": name,
        "joint_range_deg": joint_range.tolist(),
        "actuator_range_deg": actuator_range.tolist(),
        "effective_range_deg": [float(low), float(high)],
    }

    for label, data in (
        ("state", state),
        ("action", action),
    ):

        x = data[:, j]

        below = x < low
        above = x > high
        outside = below | above

        exceed = np.maximum(
            np.maximum(low - x, x - high),
            0.0,
        )

        worst_idx = int(np.argmax(exceed))

        row[label] = {
            "min_deg": float(x.min()),
            "max_deg": float(x.max()),
            "below_count": int(below.sum()),
            "above_count": int(above.sum()),
            "outside_count": int(outside.sum()),
            "max_exceed_deg": float(exceed.max()),
            "worst_frame": worst_idx,
        }

    records.append(row)

    print(f"\n===== {name} =====")
    print("JOINT_RANGE_DEG:",
          np.round(joint_range, 3).tolist())
    print("ACTUATOR_RANGE_DEG:",
          np.round(actuator_range, 3).tolist())
    print("EFFECTIVE_RANGE_DEG:",
          [round(low, 3), round(high, 3)])

    for label in ("state", "action"):
        x = row[label]
        print(
            label.upper(),
            "MIN:", round(x["min_deg"], 3),
            "MAX:", round(x["max_deg"], 3),
            "BELOW:", x["below_count"],
            "ABOVE:", x["above_count"],
            "OUTSIDE:", x["outside_count"],
            "MAX_EXCEED_DEG:",
            round(x["max_exceed_deg"], 3),
            "WORST_FRAME:", x["worst_frame"],
        )

print("\n===== FINAL REPORT =====")

print("EPISODE_FRAMES:", len(indices))

for row in records:
    print(
        "JOINT:", row["joint"],
        "STATE_OUTSIDE:", row["state"]["outside_count"],
        "ACTION_OUTSIDE:", row["action"]["outside_count"],
        "STATE_MAX_EXCEED_DEG:",
        round(row["state"]["max_exceed_deg"], 3),
        "ACTION_MAX_EXCEED_DEG:",
        round(row["action"]["max_exceed_deg"], 3),
    )

print("REAL_SIM_COORDINATES_CALIBRATED: NO")
print("JOINT_LIMITS_MODIFIED: NO")
print("XML_MODIFIED: NO")
print("PHYSICS_STEPS: 0")
print("ACT_INFERENCE: NO")
print("PPO_TRAINING: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")

report = OUT / "joint_range_audit.json"

report.write_text(
    json.dumps(
        {
            "stage": "B386.8.79",
            "episode": 27,
            "frames": len(indices),
            "records": records,
            "active_scale": 0.0,
        },
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)

print("REPORT_SAVED:", report)
print("\nB386_8_79_COMPLETE")
