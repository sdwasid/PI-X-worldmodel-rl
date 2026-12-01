import numpy as np
import mujoco
import pyarrow.parquet as pq
import json
from pathlib import Path

ROOT = Path.home() / "mujoco_menagerie/robotstudio_so101"

SCENE = ROOT / "scene_b386_act70_visual_v10_wrist_aim.xml"

DATASET = (
    Path.home()
    / ".cache/huggingface/lerobot/local"
    / "so101_pick_place_left_to_right_final75"
    / "data/chunk-000/file-000.parquet"
)

OUT = Path("outputs/b386_mujoco/b386_9_26")

print("===== B386.9.26 PRECHECK =====")

assert SCENE.exists()
assert DATASET.exists()

table = pq.read_table(
    DATASET,
    columns=["episode_index", "frame_index", "observation.state"],
)

ep = np.asarray(table["episode_index"].to_numpy())
frames = np.asarray(table["frame_index"].to_numpy())
states = np.asarray(table["observation.state"].to_pylist(), dtype=float)

mask = ep == 27

frames = frames[mask]
states = states[mask]

order = np.argsort(frames)

frames = frames[order]
states = states[order]

assert len(states) == 359
assert np.isfinite(states).all()

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

joint_names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

joint_ids = [
    mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, n
    )
    for n in joint_names
]

act_id = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_ACTUATOR, "gripper"
)

obj_id = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_GEOM, "b386_object_geom"
)

camera_ids = {
    n: mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_CAMERA, n
    )
    for n in ["front_cam", "wrist_cam"]
}

assert all(x >= 0 for x in joint_ids)
assert all(x >= 0 for x in camera_ids.values())
assert obj_id >= 0

low, high = model.actuator_ctrlrange[act_id]

phases = {
    "APPROACH": (1, 90),
    "CLOSING": (91, 103),
    "TRANSPORT": (104, 183),
    "RELEASE": (184, 220),
    "RETREAT": (221, 359),
}

results = {
    camera: {
        phase: [] for phase in phases
    }
    for camera in camera_ids
}

def project(camera_id, point):
    R = data.cam_xmat[camera_id].reshape(3, 3)
    pos = data.cam_xpos[camera_id]

    local = R.T @ (point - pos)
    depth = -local[2]

    if depth <= 0:
        return False, None, depth

    fovy = np.deg2rad(model.cam_fovy[camera_id])
    tan_y = np.tan(fovy / 2)
    tan_x = tan_y * 640 / 480

    px = 320 + local[0] / depth / (2 * tan_x) * 640
    py = 240 - local[1] / depth / (2 * tan_y) * 480

    visible = 0 <= px < 640 and 0 <= py < 480

    return visible, [float(px), float(py)], float(depth)

for index, state in enumerate(states):

    step = index + 1

    for i, jid in enumerate(joint_ids):
        qadr = model.jnt_qposadr[jid]

        if i < 5:
            data.qpos[qadr] = np.deg2rad(state[i])
        else:
            data.qpos[qadr] = (
                low + np.clip(state[i], 0, 100)
                / 100 * (high - low)
            )

    mujoco.mj_forward(model, data)

    point = data.geom_xpos[obj_id].copy()

    phase = next(
        name for name, (start, end) in phases.items()
        if start <= step <= end
    )

    for camera, cid in camera_ids.items():

        visible, pixel, depth = project(cid, point)

        results[camera][phase].append({
            "step": step,
            "visible": bool(visible),
            "pixel": pixel,
            "depth": depth,
        })

print("\n===== PHASE VISIBILITY =====")

for camera in camera_ids:

    print("\nCAMERA:", camera)

    for phase in phases:

        records = results[camera][phase]
        count = sum(x["visible"] for x in records)

        visible_steps = [
            x["step"] for x in records if x["visible"]
        ]

        print(
            phase,
            "VISIBLE:", count,
            "/",
            len(records),
            "RATIO:", round(count / len(records) * 100, 2),
            "%",
            "FIRST_LAST:",
            (
                [visible_steps[0], visible_steps[-1]]
                if visible_steps else None
            )
        )

report = {
    "episode": 27,
    "frames": 359,
    "scene": str(SCENE),
    "object_static_diagnostic": True,
    "phase_visibility": results,
    "physics_steps": 0,
    "act_inference": False,
    "ppo_training": False,
    "real_robot_connection": False,
    "torque_enable": False,
    "active_scale": 0.0,
}

path = OUT / "phase_visibility_report.json"

path.write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8",
)

print("\nREPORT_SAVED:", path)
print("PHYSICS_STEPS: 0")
print("XML_MODIFIED: NO")
print("ACTIVE_SCALE: 0.0")
print("B386_9_26_COMPLETE")
