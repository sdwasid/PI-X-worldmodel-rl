import os
import json
from pathlib import Path

import mujoco
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

assert os.environ.get("ACTIVE_SCALE") == "0.0"

for key in (
    "SO101_HARDWARE_CONNECT_APPROVED",
    "SO101_HARDWARE_SETUP_APPROVED",
    "SO101_HARDWARE_TORQUE_APPROVED",
    "SO101_HARDWARE_APPROVED",
):
    assert not os.environ.get(key), key

ROOT = Path.home() / "mujoco_menagerie/robotstudio_so101"

OUT = Path("outputs/b386_mujoco/b386_9_42")
OUT.mkdir(parents=True, exist_ok=True)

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

JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

STEPS = [
    1, 90, 95, 100, 103,
    130, 150, 170, 183,
    200, 220, 240, 359,
]

assert DATASET.is_file()
assert REPLAY.is_file()

print("========== B386.9.42 START ==========")

# Load recorded real demonstration states.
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

replay = json.loads(REPLAY.read_text())
records = replay["records"]

objects = np.asarray(
    [r["object_xyz"] for r in records],
    dtype=float,
)

assert states.shape == (359, 6)
assert objects.shape == (359, 3)

assert np.isfinite(states).all()
assert np.isfinite(objects).all()

assert len(records) == 359

# Verify rendering API.
renderer_methods = [
    "enable_segmentation_rendering",
    "disable_segmentation_rendering",
]

print("RENDERER_API:")

for name in renderer_methods:
    print(name, hasattr(mujoco.Renderer, name))
    assert hasattr(mujoco.Renderer, name)

results = {}

for version, scene in SCENES.items():

    print(f"\n========== {version} ==========")

    assert scene.is_file(), scene

    m = mujoco.MjModel.from_xml_path(str(scene))
    d = mujoco.MjData(m)

    object_gid = mujoco.mj_name2id(
        m,
        mujoco.mjtObj.mjOBJ_GEOM,
        "b386_object_geom",
    )

    object_jid = mujoco.mj_name2id(
        m,
        mujoco.mjtObj.mjOBJ_JOINT,
        "b386_object_freejoint",
    )

    assert object_gid >= 0
    assert object_jid >= 0

    object_adr = int(m.jnt_qposadr[object_jid])

    joint_addrs = []

    for name in JOINTS:
        jid = mujoco.mj_name2id(
            m,
            mujoco.mjtObj.mjOBJ_JOINT,
            name,
        )
        assert jid >= 0
        joint_addrs.append(int(m.jnt_qposadr[jid]))

    gripper_aid = mujoco.mj_name2id(
        m,
        mujoco.mjtObj.mjOBJ_ACTUATOR,
        "gripper",
    )

    low, high = m.actuator_ctrlrange[gripper_aid]

    camera_ids = {}

    for camera in ("front_cam", "wrist_cam"):
        cid = mujoco.mj_name2id(
            m,
            mujoco.mjtObj.mjOBJ_CAMERA,
            camera,
        )
        assert cid >= 0
        camera_ids[camera] = cid

    fixed_ids = []
    moving_ids = []

    for gid in range(m.ngeom):

        name = (
            mujoco.mj_id2name(
                m,
                mujoco.mjtObj.mjOBJ_GEOM,
                gid,
            ) or ""
        )

        if name.startswith("fixed_jaw"):
            fixed_ids.append(gid)

        if name.startswith("moving_jaw"):
            moving_ids.append(gid)

    assert fixed_ids
    assert moving_ids

    geom_type = int(mujoco.mjtObj.mjOBJ_GEOM)

    version_records = []

    renderer = mujoco.Renderer(
        m,
        height=480,
        width=640,
    )

    for step in STEPS:

        i = step - 1

        # Recorded robot joint states.
        d.qpos[joint_addrs[:5]] = np.deg2rad(
            states[i, :5]
        )

        d.qpos[joint_addrs[5]] = (
            low
            + np.clip(states[i, 5], 0, 100)
            / 100.0
            * (high - low)
        )

        # Dynamic replay object translation.
        # Orientation remains at scene initial value:
        # replay does not provide verified object quaternion.
        d.qpos[object_adr:object_adr+3] = objects[i]

        d.qpos[object_adr+3:object_adr+7] = (
            m.qpos0[object_adr+3:object_adr+7]
        )

        mujoco.mj_forward(m, d)

        for camera in ("front_cam", "wrist_cam"):

            renderer.update_scene(
                d,
                camera=camera,
            )

            renderer.enable_segmentation_rendering()

            seg = renderer.render().copy()

            renderer.disable_segmentation_rendering()

            assert seg.shape == (480, 640, 2), seg.shape

            ids = seg[:, :, 0]
            types = seg[:, :, 1]

            geom_mask = types == geom_type

            object_mask = (
                geom_mask & (ids == object_gid)
            )

            fixed_mask = (
                geom_mask & np.isin(ids, fixed_ids)
            )

            moving_mask = (
                geom_mask & np.isin(ids, moving_ids)
            )

            object_pixels = int(object_mask.sum())
            fixed_pixels = int(fixed_mask.sum())
            moving_pixels = int(moving_mask.sum())

            contacts = records[i].get(
                "object_contacts", []
            )

            row = {
                "step": step,
                "camera": camera,
                "object_pixels": object_pixels,
                "fixed_jaw_pixels": fixed_pixels,
                "moving_jaw_pixels": moving_pixels,
                "object_visible": object_pixels > 0,
                "fixed_jaw_visible": fixed_pixels > 0,
                "moving_jaw_visible": moving_pixels > 0,
                "object_and_both_jaws_visible": (
                    object_pixels > 0
                    and fixed_pixels > 0
                    and moving_pixels > 0
                ),
                "recorded_contact_count": len(contacts),
            }

            version_records.append(row)

            print(
                f"STEP={step:3d}",
                f"CAM={camera:10s}",
                f"OBJECT={object_pixels:6d}",
                f"FIXED={fixed_pixels:6d}",
                f"MOVING={moving_pixels:6d}",
                f"ALL_VISIBLE={row['object_and_both_jaws_visible']}",
                f"CONTACTS={len(contacts)}",
            )

            # Save selected wrist RGB images.
            if (
                camera == "wrist_cam"
                and version in ("V9", "V11")
                and step in (90, 103, 150, 220)
            ):

                rgb = renderer.render().copy()

                image_path = (
                    OUT
                    / f"{version}_wrist_step{step}.png"
                )

                Image.fromarray(rgb).save(image_path)

    renderer.close()

    results[version] = version_records

# Summary.
print("\n========== COMPARISON ==========")

summary = {}

for version, rows in results.items():

    cameras = {}

    for camera in ("front_cam", "wrist_cam"):

        selected = [
            r for r in rows
            if r["camera"] == camera
        ]

        both = sum(
            r["object_and_both_jaws_visible"]
            for r in selected
        )

        object_visible = sum(
            r["object_visible"]
            for r in selected
        )

        fixed_visible = sum(
            r["fixed_jaw_visible"]
            for r in selected
        )

        moving_visible = sum(
            r["moving_jaw_visible"]
            for r in selected
        )

        cameras[camera] = {
            "sample_count": len(selected),
            "object_visible": int(object_visible),
            "fixed_jaw_visible": int(fixed_visible),
            "moving_jaw_visible": int(moving_visible),
            "object_and_both_jaws_visible": int(both),
        }

        print(
            version,
            camera,
            "OBJECT:", object_visible,
            "FIXED:", fixed_visible,
            "MOVING:", moving_visible,
            "ALL_THREE:", both,
            "/", len(selected),
        )

    summary[version] = cameras

report = {
    "stage": "B386.9.42",
    "episode": 27,
    "sample_steps": STEPS,
    "method": "MuJoCo segmentation rendering",
    "robot_state_source": "Recorded Episode 27",
    "object_position_source": "V9 dynamic replay",
    "object_orientation_source": "Scene initial qpos0",
    "results": results,
    "summary": summary,
    "limitations": [
        "Keyframe sampling only.",
        "Object orientation is not recorded.",
        "Robot poses and object positions form a hybrid replay.",
        "Real camera extrinsics are not calibrated.",
    ],
    "physics_steps": 0,
    "act_inference": False,
    "ppo_training": False,
    "xml_modified": False,
    "real_robot_connection": False,
    "torque_enable": False,
    "active_scale": 0.0,
}

report_path = OUT / "segmentation_audit_report.json"

report_path.write_text(
    json.dumps(
        report,
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)

print("\n========== SAFETY ==========")
print("PHYSICS_STEPS: 0")
print("ACT_INFERENCE: NO")
print("PPO_TRAINING: NO")
print("XML_MODIFIED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")

print("\nREPORT:", report_path)
print("B386_9_42_COMPLETE")
