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
OUT = Path("outputs/b386_mujoco/b386_9_45")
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

STEPS = [1, 90, 95, 100, 103, 130, 150, 170, 183, 200, 220, 240, 359]

print("========== B386.9.45 START ==========")

table = pq.read_table(
    DATASET,
    columns=[
        "episode_index",
        "frame_index",
        "observation.state",
    ],
)

episodes = np.asarray(
    table["episode_index"].to_numpy(), dtype=int
)

frames = np.asarray(
    table["frame_index"].to_numpy(), dtype=int
)

indices = np.flatnonzero(episodes == 27)
indices = indices[np.argsort(frames[indices])]

states = np.asarray([
    table["observation.state"][int(i)].as_py()
    for i in indices
], dtype=float)

replay = json.loads(REPLAY.read_text())
records = replay["records"]

objects = np.asarray(
    [r["object_xyz"] for r in records],
    dtype=float,
)

assert states.shape == (359, 6)
assert objects.shape == (359, 3)

results = {}

for version, scene in SCENES.items():

    print(f"\n========== {version} ==========")

    m = mujoco.MjModel.from_xml_path(str(scene))
    d = mujoco.MjData(m)

    fixed_body = mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_BODY, "gripper"
    )

    moving_body = mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_BODY,
        "moving_jaw_so101_v1"
    )

    object_gid = mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_GEOM,
        "b386_object_geom"
    )

    object_jid = mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_JOINT,
        "b386_object_freejoint"
    )

    assert min(fixed_body, moving_body, object_gid, object_jid) >= 0

    # 关键修正：使用实际可渲染的 Group 2 几何体。
    fixed_visual_ids = [
        gid for gid in range(m.ngeom)
        if m.geom_bodyid[gid] == fixed_body
        and m.geom_group[gid] == 2
    ]

    moving_visual_ids = [
        gid for gid in range(m.ngeom)
        if m.geom_bodyid[gid] == moving_body
        and m.geom_group[gid] == 2
    ]

    print("FIXED_VISUAL_IDS:", fixed_visual_ids)
    print("MOVING_VISUAL_IDS:", moving_visual_ids)

    assert fixed_visual_ids
    assert moving_visual_ids

    joint_addrs = []

    for name in JOINTS:
        jid = mujoco.mj_name2id(
            m, mujoco.mjtObj.mjOBJ_JOINT, name
        )
        assert jid >= 0
        joint_addrs.append(int(m.jnt_qposadr[jid]))

    gripper_aid = mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_ACTUATOR, "gripper"
    )

    low, high = m.actuator_ctrlrange[gripper_aid]

    object_adr = int(m.jnt_qposadr[object_jid])

    camera_ids = {
        name: mujoco.mj_name2id(
            m, mujoco.mjtObj.mjOBJ_CAMERA, name
        )
        for name in ("front_cam", "wrist_cam")
    }

    assert all(x >= 0 for x in camera_ids.values())

    renderer = mujoco.Renderer(
        m, height=480, width=640
    )

    # 显式保留 Group 0、1、2 的可见性。
    scene_option = mujoco.MjvOption()
    scene_option.geomgroup[:] = [1, 1, 1, 0, 0, 0]

    version_records = []

    for step in STEPS:

        i = step - 1

        d.qpos[joint_addrs[:5]] = np.deg2rad(
            states[i, :5]
        )

        d.qpos[joint_addrs[5]] = (
            low + np.clip(states[i, 5], 0, 100)
            / 100.0 * (high - low)
        )

        d.qpos[object_adr:object_adr+3] = objects[i]

        d.qpos[object_adr+3:object_adr+7] = (
            m.qpos0[object_adr+3:object_adr+7]
        )

        mujoco.mj_forward(m, d)

        for camera in ("front_cam", "wrist_cam"):

            renderer.update_scene(
                d,
                camera=camera,
                scene_option=scene_option,
            )

            renderer.enable_segmentation_rendering()

            seg = renderer.render().copy()

            renderer.disable_segmentation_rendering()

            assert seg.shape == (480, 640, 2)

            ids = seg[:, :, 0]
            types = seg[:, :, 1]

            geom_mask = (
                types == int(mujoco.mjtObj.mjOBJ_GEOM)
            )

            object_mask = (
                geom_mask & (ids == object_gid)
            )

            fixed_mask = (
                geom_mask & np.isin(ids, fixed_visual_ids)
            )

            moving_mask = (
                geom_mask & np.isin(ids, moving_visual_ids)
            )

            op = int(object_mask.sum())
            fp = int(fixed_mask.sum())
            mp = int(moving_mask.sum())

            row = {
                "version": version,
                "step": step,
                "camera": camera,
                "object_pixels": op,
                "fixed_visual_pixels": fp,
                "moving_visual_pixels": mp,
                "object_visible": op > 0,
                "fixed_visible": fp > 0,
                "moving_visible": mp > 0,
                "all_three_visible": (
                    op > 0 and fp > 0 and mp > 0
                ),
            }

            version_records.append(row)

            print(
                f"STEP={step:3d}",
                f"CAM={camera:10s}",
                f"OBJECT={op:7d}",
                f"FIXED={fp:7d}",
                f"MOVING={mp:7d}",
                f"ALL_THREE={row['all_three_visible']}",
            )

            # 保存 V11 Wrist 关键帧分割预览。
            if version == "V11" and camera == "wrist_cam" and step in (
                90, 95, 100, 103, 150, 220
            ):
                preview = np.zeros(
                    (480, 640, 3), dtype=np.uint8
                )

                preview[object_mask] = [255, 80, 80]
                preview[fixed_mask] = [80, 255, 80]
                preview[moving_mask] = [80, 160, 255]

                Image.fromarray(preview).save(
                    OUT / f"V11_wrist_step{step}_masks.png"
                )

    summary = {}

    for camera in ("front_cam", "wrist_cam"):

        rows = [
            r for r in version_records
            if r["camera"] == camera
        ]

        summary[camera] = {
            "object_visible": sum(
                r["object_visible"] for r in rows
            ),
            "fixed_visible": sum(
                r["fixed_visible"] for r in rows
            ),
            "moving_visible": sum(
                r["moving_visible"] for r in rows
            ),
            "all_three_visible": sum(
                r["all_three_visible"] for r in rows
            ),
            "sample_count": len(rows),
        }

    results[version] = {
        "records": version_records,
        "summary": summary,
    }

    renderer.close()

report = {
    "stage": "B386.9.45",
    "episode": 27,
    "method": "MuJoCo visual geometry segmentation",
    "visual_geometry_group": 2,
    "results": results,
    "limitations": [
        "Keyframe sampling only.",
        "No occlusion-free guarantee.",
        "Object orientation uses scene initial quaternion.",
        "Simulation camera extrinsics are not real-camera calibration.",
    ],
    "physics_steps": 0,
    "act_inference": False,
    "ppo_training": False,
    "xml_modified": False,
    "real_robot_connection": False,
    "torque_enable": False,
    "active_scale": 0.0,
}

path = OUT / "visual_geometry_audit_report.json"

path.write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8",
)

print("\n========== FINAL SUMMARY ==========")

for version, result in results.items():
    print("\nVERSION:", version)

    for camera, values in result["summary"].items():
        print(camera, values)

print("\nREPORT_SAVED:", path)

print("\n========== SAFETY ==========")
print("PHYSICS_STEPS: 0")
print("ACT_INFERENCE: NO")
print("PPO_TRAINING: NO")
print("XML_MODIFIED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")

print("\nB386_9_45_COMPLETE")
