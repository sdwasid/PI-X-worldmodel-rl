import os
import json
from pathlib import Path

import mujoco
import numpy as np
import pyarrow.parquet as pq

assert os.environ.get("ACTIVE_SCALE") == "0.0"

for key in (
    "SO101_HARDWARE_CONNECT_APPROVED",
    "SO101_HARDWARE_SETUP_APPROVED",
    "SO101_HARDWARE_TORQUE_APPROVED",
    "SO101_HARDWARE_APPROVED",
):
    assert not os.environ.get(key), key

ROOT = Path.home() / "mujoco_menagerie/robotstudio_so101"
OUT = Path("outputs/b386_mujoco/b386_9_28")

SCENES = {
    "V9": ROOT / "scene_b386_act70_visual_v9.xml",
    "V10": ROOT / "scene_b386_act70_visual_v10_wrist_aim.xml",
    "V11": ROOT / "scene_b386_act70_visual_v11_optimized.xml",
}

DATASET = (
    Path.home()
    / ".cache/huggingface/lerobot/local"
    / "so101_pick_place_left_to_right_final75"
    / "data/chunk-000/file-000.parquet"
)

REPLAY = Path(
    "outputs/b386_mujoco/b386_9_12/"
    "joint_tracking_report.json"
)

for path in SCENES.values():
    assert path.is_file(), path

assert DATASET.is_file()
assert REPLAY.is_file()

# 读取真实示教关节状态。
table = pq.read_table(
    DATASET,
    columns=[
        "episode_index",
        "frame_index",
        "observation.state",
    ],
)

episodes = np.asarray(
    table["episode_index"].to_numpy(),
    dtype=int,
)

frames = np.asarray(
    table["frame_index"].to_numpy(),
    dtype=int,
)

indices = np.flatnonzero(episodes == 27)
indices = indices[np.argsort(frames[indices])]

states = np.asarray(
    [
        table["observation.state"][int(i)].as_py()
        for i in indices
    ],
    dtype=float,
)

# 读取 V9 动态示教回放中的物体位置。
replay = json.loads(
    REPLAY.read_text(encoding="utf-8")
)

records = replay["records"]

objects = np.asarray(
    [row["object_xyz"] for row in records],
    dtype=float,
)

assert states.shape == (359, 6)
assert objects.shape == (359, 3)

assert np.isfinite(states).all()
assert np.isfinite(objects).all()

JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

PHASES = {
    "APPROACH": (1, 90),
    "CLOSING": (91, 103),
    "TRANSPORT": (104, 183),
    "RELEASE": (184, 220),
    "RETREAT": (221, 359),
}

def projection(model, data, camera_id, point):

    rotation = data.cam_xmat[camera_id].reshape(3, 3)
    position = data.cam_xpos[camera_id]

    local = rotation.T @ (point - position)

    depth = -float(local[2])

    if depth <= 0:
        return False, None

    fovy = np.deg2rad(model.cam_fovy[camera_id])

    focal = 480 / (2 * np.tan(fovy / 2))

    u = 320 + focal * local[0] / depth
    v = 240 - focal * local[1] / depth

    visible = bool(
        0 <= u < 640
        and 0 <= v < 480
    )

    return visible, [float(u), float(v)]


def evaluate(scene):

    m = mujoco.MjModel.from_xml_path(str(scene))
    d = mujoco.MjData(m)

    qids = []

    for name in JOINTS:
        jid = mujoco.mj_name2id(
            m, mujoco.mjtObj.mjOBJ_JOINT, name
        )
        assert jid >= 0, name

        qids.append(int(m.jnt_qposadr[jid]))

    aid = mujoco.mj_name2id(
        m,
        mujoco.mjtObj.mjOBJ_ACTUATOR,
        "gripper",
    )

    assert aid >= 0

    low, high = m.actuator_ctrlrange[aid]

    cameras = {}

    for name in ("front_cam", "wrist_cam"):
        cid = mujoco.mj_name2id(
            m,
            mujoco.mjtObj.mjOBJ_CAMERA,
            name,
        )
        assert cid >= 0, name
        cameras[name] = cid

    visible = {
        name: np.zeros(359, dtype=bool)
        for name in cameras
    }

    key_frames = {}

    for i in range(359):

        d.qpos[qids[:5]] = np.deg2rad(
            states[i, :5]
        )

        d.qpos[qids[5]] = (
            low
            + np.clip(states[i, 5], 0, 100)
            / 100
            * (high - low)
        )

        mujoco.mj_forward(m, d)

        for name, cid in cameras.items():

            ok, pixel = projection(
                m,
                d,
                cid,
                objects[i],
            )

            visible[name][i] = ok

            if i + 1 in (
                1, 90, 103, 130, 150,
                170, 183, 200, 220, 240, 359
            ):
                key_frames.setdefault(
                    str(i + 1), {}
                )[name] = {
                    "visible": ok,
                    "pixel": pixel,
                }

    result = {
        "scene": str(scene),
        "cameras": {},
        "key_frames": key_frames,
    }

    for name, flags in visible.items():

        phase_results = {}

        for phase, (start, end) in PHASES.items():
            count = int(flags[start - 1:end].sum())

            phase_results[phase] = {
                "visible": count,
                "total": end - start + 1,
            }

        result["cameras"][name] = {
            "total_visible": int(flags.sum()),
            "phase_results": phase_results,
        }

    return result


print("========== B386.9.28 FINAL REPORT ==========")
print("EPISODE: 27")
print("FRAMES: 359")
print("OBJECT_SOURCE: V9_DYNAMIC_REPLAY")
print("ROBOT_SOURCE: RECORDED_EP27_STATE")
print("NOTE: HYBRID_KINEMATIC_PROJECTION")

results = {}

for version, scene in SCENES.items():

    result = evaluate(scene)
    results[version] = result

    print(f"\n===== {version} =====")

    for camera, info in result["cameras"].items():

        print(
            "CAMERA:", camera,
            "VISIBLE:",
            info["total_visible"],
            "/359",
        )

        for phase, values in info[
            "phase_results"
        ].items():

            print(
                phase,
                f"{values['visible']}/{values['total']}",
            )

    print("KEY_FRAME_VISIBILITY:")

    for step, values in result["key_frames"].items():
        print(
            "STEP:", step,
            "FRONT:",
            values["front_cam"]["visible"],
            "WRIST:",
            values["wrist_cam"]["visible"],
        )

print("\n===== COMPARISON =====")

for version in SCENES:

    wrist = results[version]["cameras"]["wrist_cam"]

    print(
        version,
        "WRIST_VISIBLE:",
        wrist["total_visible"],
        "/359",
    )

out = OUT / "camera_dynamic_visibility_report.json"

out.write_text(
    json.dumps(
        {
            "stage": "B386.9.28",
            "results": results,
            "method": (
                "Recorded Episode 27 joint states combined "
                "with V9 dynamic replay object positions."
            ),
            "limitations": [
                "Robot poses are recorded states, not V9 dynamic poses.",
                "Only object-center projection is checked.",
                "Object occlusion and orientation are not checked.",
                "Real camera extrinsics remain uncalibrated.",
            ],
            "physics_steps": 0,
            "act_inference": False,
            "active_scale": 0.0,
        },
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)

print("\n===== SAFETY =====")
print("PHYSICS_STEPS: 0")
print("ACT_INFERENCE: NO")
print("PPO_TRAINING: NO")
print("SCENE_XML_MODIFIED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")

print("REPORT_SAVED:", out)
print("B386_9_28_COMPLETE")
