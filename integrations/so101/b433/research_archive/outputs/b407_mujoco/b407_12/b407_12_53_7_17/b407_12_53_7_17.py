import os
import sys
import json
import hashlib
from pathlib import Path

import numpy as np
import mujoco
import pyarrow.parquet as pq
from PIL import Image

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path.cwd()

SCENE = ROOT / (
    "outputs/b407_mujoco/b407_12/b407_12_53/"
    "scene_b407_12_53_2_bin2_left_candidate.xml"
)

DATA = (
    Path.home()
    / ".cache/huggingface/lerobot/local"
    / "so101_pick_place_left_to_right_final75"
    / "data/chunk-000/file-000.parquet"
)

OUT = ROOT / "outputs/b407_mujoco/b407_12/b407_12_53_7_17"

EXPECTED_HASH = (
    "e0d2f29f70f3c7e3c16780529ad883cb"
    "09a2cee7959c46cde41816323f20a19f"
)

EPISODES = [0, 18, 37, 56, 74]

JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

assert SCENE.is_file(), f"SCENE_MISSING: {SCENE}"
assert DATA.is_file(), f"DATA_MISSING: {DATA}"

scene_hash = hashlib.sha256(SCENE.read_bytes()).hexdigest()
assert scene_hash == EXPECTED_HASH, "SCENE_HASH_MISMATCH"

sys.path.insert(
    0,
    str(ROOT / "outputs/b379_mujoco")
)

from b379_act_sim_adapter import act_to_mujoco

print("========== B407.12.53.7.17 START ==========")
print("SCENE_HASH: PASS")
print("ACTIVE_SCALE:", os.environ["ACTIVE_SCALE"])

# Load dataset.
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

# Load MuJoCo model.
m = mujoco.MjModel.from_xml_path(str(SCENE))

print("NQ:", m.nq)
print("NV:", m.nv)
print("NGEOM:", m.ngeom)
print("NCAM:", m.ncam)

# Verify joint and actuator mapping.
mapping = []

for name in JOINTS:
    jid = mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_JOINT, name
    )

    aid = mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_ACTUATOR, name
    )

    assert jid >= 0, f"JOINT_MISSING: {name}"
    assert aid >= 0, f"ACTUATOR_MISSING: {name}"

    qadr = int(m.jnt_qposadr[jid])

    mapping.append({
        "name": name,
        "joint_id": int(jid),
        "actuator_id": int(aid),
        "qpos_address": qadr,
    })

    print(
        "MAPPING:",
        name,
        "JOINT=", jid,
        "ACTUATOR=", aid,
        "QPOS=", qadr,
    )

# Find cameras.
camera_names = []

for i in range(m.ncam):
    name = mujoco.mj_id2name(
        m, mujoco.mjtObj.mjOBJ_CAMERA, i
    )
    camera_names.append(name)

print("CAMERAS:", camera_names)

front = next(
    (x for x in camera_names if "front" in x.lower()),
    None
)

wrist = next(
    (x for x in camera_names if "wrist" in x.lower()),
    None
)

assert front is not None, "FRONT_CAMERA_MISSING"
assert wrist is not None, "WRIST_CAMERA_MISSING"

renderer = mujoco.Renderer(
    m,
    height=480,
    width=640,
)

report = {
    "stage": "B407.12.53.7.17",
    "scene_sha256": scene_hash,
    "episodes": {},
    "mapping": mapping,
    "cameras": [front, wrist],
    "safety": {
        "active_scale": 0.0,
        "hardware_connected": False,
        "torque_enable": False,
        "action_executed": False,
        "simulation_stepped": False,
    },
}

for ep in EPISODES:

    print(f"\n========== EP{ep:02d} ==========")

    idx = np.flatnonzero(eps == ep)
    idx = idx[np.argsort(frames[idx])]

    assert len(idx) == 359, (
        f"FRAME_COUNT_ERROR_EP{ep}: {len(idx)}"
    )

    states = np.asarray([
        table["observation.state"][int(i)].as_py()
        for i in idx
    ], dtype=float)

    actions = np.asarray([
        table["action"][int(i)].as_py()
        for i in idx
    ], dtype=float)

    assert states.shape == (359, 6)
    assert actions.shape == (359, 6)

    state0 = states[0]

    # Convert dataset state into MuJoCo coordinates.
    q0 = np.asarray(
        act_to_mujoco(state0, m),
        dtype=float
    )

    assert q0.shape == (6,)
    assert np.isfinite(q0).all()

    # Reset without stepping physics.
    d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d)

    # Restore six joints by explicit actuator/joint names.
    for item in mapping:
        aid = item["actuator_id"]
        qadr = item["qpos_address"]

        d.qpos[qadr] = q0[aid]
        d.ctrl[aid] = q0[aid]

    d.qvel[:] = 0

    # Update kinematics only.
    mujoco.mj_forward(m, d)

    # Numerical verification.
    restored = np.asarray([
        d.qpos[x["qpos_address"]]
        for x in mapping
    ])

    expected = np.asarray([
        q0[x["actuator_id"]]
        for x in mapping
    ])

    max_error = float(
        np.max(np.abs(restored - expected))
    )

    assert max_error < 1e-9, "RESTORE_MISMATCH"

    print("STATE0:", state0.tolist())
    print("RESTORED_QPOS:", restored.tolist())
    print("RESTORE_MAX_ERROR:", max_error)
    print("RESTORE: PASS")

    ep_dir = OUT / f"EP{ep:02d}"
    ep_dir.mkdir(parents=True, exist_ok=True)

    images = {}

    for camera in [front, wrist]:

        renderer.update_scene(
            d,
            camera=camera
        )

        image = renderer.render()

        assert image.shape == (480, 640, 3)

        path = ep_dir / f"{camera}.png"

        Image.fromarray(image).save(path)

        images[camera] = str(path)

        print("RENDER PASS:", camera, path)

    report["episodes"][str(ep)] = {
        "frames": len(idx),
        "initial_state": state0.tolist(),
        "first_action": actions[0].tolist(),
        "restored_qpos": restored.tolist(),
        "restore_max_error": max_error,
        "front_image": images[front],
        "wrist_image": images[wrist],
        "gripper_mapping": "PROVISIONAL_LINEAR",
        "simulation_stepped": False,
    }

renderer.close()

report_path = OUT / "FIVE_EPISODE_STATE_REPORT.json"

report_path.write_text(
    json.dumps(
        report,
        indent=2,
        ensure_ascii=False
    )
)

print("\n========== FINAL ==========")
print("EPISODES:", len(report["episodes"]))
print("RENDERED IMAGES:", len(report["episodes"]) * 2)
print("SIMULATION_STEPPED: FALSE")
print("HARDWARE_CONNECTED: FALSE")
print("TORQUE_ENABLE: FALSE")
print("ACTION_EXECUTED: FALSE")
print("ACTIVE_SCALE: 0.0")
print("REPORT:", report_path)
print("STATUS: PASS")
print("========== B407.12.53.7.17 COMPLETE ==========")
