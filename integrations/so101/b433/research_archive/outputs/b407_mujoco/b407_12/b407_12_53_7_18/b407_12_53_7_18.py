import os
import json
import hashlib
import sys
from pathlib import Path

import numpy as np
import mujoco
import pyarrow.parquet as pq

from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path.cwd()

SCENE = ROOT / (
    "outputs/b407_mujoco/b407_12/b407_12_53/"
    "scene_b407_12_53_2_bin2_left_candidate.xml"
)

CONFIG = ROOT / (
    "outputs/b407_mujoco/b407_12/b407_12_53_7_14/"
    "B407_12_53_7_14_RECOMMENDED_CAMERA_CONFIG.json"
)

DATA = (
    Path.home()
    / ".cache/huggingface/lerobot/local/"
    "so101_pick_place_left_to_right_final75/"
    "data/chunk-000/file-000.parquet"
)

OUT = ROOT / (
    "outputs/b407_mujoco/b407_12/b407_12_53_7_18"
)

EXPECTED_HASH = (
    "e0d2f29f70f3c7e3c16780529ad883cb"
    "09a2cee7959c46cde41816323f20a19f"
)

JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

print("========== B407.12.53.7.18.2 START ==========")

# 1. Verify inputs.
assert SCENE.exists()
assert CONFIG.exists()
assert DATA.exists()

scene_hash = hashlib.sha256(
    SCENE.read_bytes()
).hexdigest()

assert scene_hash == EXPECTED_HASH

config = json.loads(CONFIG.read_text())

# 2. Load ACT state from EP37.
table = pq.read_table(
    DATA,
    columns=[
        "episode_index",
        "frame_index",
        "observation.state",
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

idx = np.flatnonzero(eps == 37)
idx = idx[np.argsort(frames[idx])]

assert len(idx) == 359

state0 = np.asarray(
    table["observation.state"][int(idx[0])].as_py(),
    dtype=float,
)

# 3. Load model and adapter.
sys.path.insert(
    0,
    str(ROOT / "outputs/b379_mujoco"),
)

from b379_act_sim_adapter import act_to_mujoco

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

q0 = act_to_mujoco(state0, model)

for name in JOINTS:
    jid = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, name
    )
    aid = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_ACTUATOR, name
    )

    assert jid >= 0 and aid >= 0

    data.qpos[model.jnt_qposadr[jid]] = q0[aid]
    data.ctrl[aid] = q0[aid]

data.qvel[:] = 0

mujoco.mj_forward(model, data)

# 4. Resolve cameras.
camera_ids = {}

for camera in ["front", "wrist"]:
    name = camera + "_cam"

    cid = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_CAMERA,
        name,
    )

    assert cid >= 0, f"CAMERA_MISSING:{name}"

    camera_ids[camera] = cid

# Save original camera parameters.
original = {}

for camera, cid in camera_ids.items():
    original[camera] = {
        "pos": model.cam_pos[cid].copy(),
        "quat": model.cam_quat[cid].copy(),
        "fovy": float(model.cam_fovy[cid]),
        "body_id": int(model.cam_bodyid[cid]),
    }

    body_name = mujoco.mj_id2name(
        model,
        mujoco.mjtObj.mjOBJ_BODY,
        int(model.cam_bodyid[cid]),
    )

    print(
        "BASELINE:",
        camera,
        "BODY:", body_name,
        "POS:", original[camera]["pos"].tolist(),
        "FOVY:", original[camera]["fovy"],
    )

# 5. Initialize renderer.
renderer = mujoco.Renderer(
    model,
    height=480,
    width=640,
)

images = {}
camera_report = {}

# 6. Render BASELINE.
print("\n===== BASELINE RENDER =====")

for camera, cid in camera_ids.items():

    renderer.update_scene(
        data,
        camera=camera + "_cam",
    )

    image = renderer.render().copy()

    path = OUT / f"EP37_{camera.upper()}_BASELINE.png"

    Image.fromarray(image).save(path)

    images[(camera, "BASELINE")] = Image.fromarray(image)

    print("BASELINE PASS:", camera, path)

# 7. Inject P01 parameters.
print("\n===== INJECT P01 PARAMETERS =====")

for camera, cid in camera_ids.items():

    p = config["cameras"][camera]["parameters"]
    base = original[camera]

    # Parent-frame translation.
    offset = np.asarray(
        p["offset_mm"],
        dtype=float,
    ) / 1000.0

    model.cam_pos[cid] = base["pos"] + offset

    # Exact original B407.14 rotation convention.
    bq = base["quat"]

    base_xyzw = [
        bq[1], bq[2], bq[3], bq[0]
    ]

    rot = (
        Rotation.from_quat(base_xyzw)
        * Rotation.from_euler(
            "xyz",
            [
                p["pitch"],
                p["yaw"],
                p["roll"],
            ],
            degrees=True,
        )
    )

    q = rot.as_quat()

    model.cam_quat[cid] = [
        q[3], q[0], q[1], q[2]
    ]

    model.cam_fovy[cid] = float(p["fovy"])

    body_name = mujoco.mj_id2name(
        model,
        mujoco.mjtObj.mjOBJ_BODY,
        base["body_id"],
    )

    camera_report[camera] = {
        "candidate_id": config["cameras"][camera]["candidate_id"],
        "parent_body": body_name,
        "pitch": p["pitch"],
        "yaw": p["yaw"],
        "roll": p["roll"],
        "offset_mm": p["offset_mm"],
        "local_position": model.cam_pos[cid].tolist(),
        "local_quaternion_wxyz": model.cam_quat[cid].tolist(),
        "fovy": float(model.cam_fovy[cid]),
    }

    print(
        "INJECT PASS:",
        camera,
        "POSITION:", model.cam_pos[cid].tolist(),
        "FOVY:", float(model.cam_fovy[cid]),
    )

# 8. Update kinematics only.
mujoco.mj_forward(model, data)

# 9. Render P01.
print("\n===== P01 RENDER =====")

for camera, cid in camera_ids.items():

    renderer.update_scene(
        data,
        camera=camera + "_cam",
    )

    image = renderer.render().copy()

    path = OUT / f"EP37_{camera.upper()}_P01.png"

    Image.fromarray(image).save(path)

    images[(camera, "P01")] = Image.fromarray(image)

    print("P01 PASS:", camera, path)

renderer.close()

# 10. Generate A/B comparisons.
print("\n===== GENERATE A/B COMPARISON =====")

for camera in ["front", "wrist"]:

    a = images[(camera, "BASELINE")]
    b = images[(camera, "P01")]

    canvas = Image.new(
        "RGB",
        (1280, 520),
        "white",
    )

    canvas.paste(a, (0, 40))
    canvas.paste(b, (640, 40))

    draw = ImageDraw.Draw(canvas)

    draw.text((10, 10), f"{camera.upper()} BASELINE", fill="black")
    draw.text((650, 10), f"{camera.upper()} P01", fill="black")

    path = OUT / f"{camera.upper()}_AB_COMPARE.png"

    canvas.save(path)

    print("COMPARE:", path)

# 11. Save report.
report = {
    "stage": "B407.12.53.7.18.2",
    "episode": 37,
    "scene_sha256": scene_hash,
    "initial_state": state0.tolist(),
    "cameras": camera_report,
    "safety": {
        "active_scale": 0.0,
        "hardware_connected": False,
        "torque_enable": False,
        "action_executed": False,
        "simulation_stepped": False,
        "xml_modified": False,
    },
}

report_path = OUT / "B407_12_53_7_18_2_REPORT.json"

report_path.write_text(
    json.dumps(
        report,
        indent=2,
        ensure_ascii=False,
    )
)

print("\n========== FINAL ==========")
print("BASELINE_RENDER: 2/2 PASS")
print("P01_RENDER: 2/2 PASS")
print("AB_COMPARISON: 2/2 PASS")
print("SCENE_HASH: PASS")
print("SOURCE_XML_UNCHANGED: TRUE")
print("SIMULATION_STEPPED: FALSE")
print("HARDWARE_CONNECTED: FALSE")
print("TORQUE_ENABLE: FALSE")
print("ACTION_EXECUTED: FALSE")
print("ACTIVE_SCALE: 0.0")
print("REPORT:", report_path)
print("STATUS: PASS")

print("========== B407.12.53.7.18.2 COMPLETE ==========")
