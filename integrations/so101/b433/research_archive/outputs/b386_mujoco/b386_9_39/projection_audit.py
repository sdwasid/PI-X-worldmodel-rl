import os
import json
import itertools
from pathlib import Path

import mujoco
import numpy as np
import pyarrow.parquet as pq

assert os.environ.get("ACTIVE_SCALE") == "0.0"

SCENE = (
    Path.home()
    / "mujoco_menagerie/robotstudio_so101"
    / "scene_b386_act70_visual_v9.xml"
)

PARQUET = (
    Path.home()
    / ".cache/huggingface/lerobot/local"
    / "so101_pick_place_left_to_right_final75"
    / "data/chunk-000/file-000.parquet"
)

OUT = Path("outputs/b386_mujoco/b386_9_39")
OUT.mkdir(parents=True, exist_ok=True)

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

cid = mujoco.mj_name2id(
    m, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam"
)

oid = mujoco.mj_name2id(
    m, mujoco.mjtObj.mjOBJ_GEOM, "b386_object_geom"
)

assert cid >= 0 and oid >= 0
assert m.geom_type[oid] == mujoco.mjtGeom.mjGEOM_BOX

joint_names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

qaddrs = []

for name in joint_names:
    jid = mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_JOINT, name
    )
    assert jid >= 0
    qaddrs.append(int(m.jnt_qposadr[jid]))

aid = mujoco.mj_name2id(
    m, mujoco.mjtObj.mjOBJ_ACTUATOR, "gripper"
)

low, high = m.actuator_ctrlrange[aid]

table = pq.read_table(
    PARQUET,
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

assert len(indices) == 359

half_size = m.geom_size[oid].copy()

corners_local = np.asarray([
    np.array(signs, dtype=float) * half_size
    for signs in itertools.product((-1, 1), repeat=3)
])

fovy = np.deg2rad(m.cam_fovy[cid])
focal = 480 / (2 * np.tan(fovy / 2))


def project(point):
    camera_rotation = d.cam_xmat[cid].reshape(3, 3)
    camera_position = d.cam_xpos[cid]

    p = camera_rotation.T @ (point - camera_position)

    depth = float(-p[2])

    if depth <= 1e-8:
        return None, depth

    u = 320 + focal * p[0] / depth
    v = 240 - focal * p[1] / depth

    return [float(u), float(v)], depth


# Find likely gripper geometry.
gripper_geoms = []

for gid in range(m.ngeom):
    name = mujoco.mj_id2name(
        m, mujoco.mjtObj.mjOBJ_GEOM, gid
    ) or ""

    if gid != oid and any(
        key in name.lower()
        for key in ("jaw", "finger", "gripper")
    ):
        gripper_geoms.append((gid, name))

print("========== B386.9.39 PROJECTION AUDIT ==========")
print("SCENE: V9")
print("OBJECT_SIZE_MM:",
      np.round(2 * half_size * 1000, 2).tolist())
print("WRIST_FOVY_DEG:",
      round(float(np.rad2deg(fovy)), 3))

print("\nGRIPPER_GEOM_CANDIDATES:")
for gid, name in gripper_geoms:
    print(gid, name)

if not gripper_geoms:
    print("NO_MATCHING_GEOM_NAMES: geometry naming must be checked")

records = []

for step in (90, 95, 100, 103):

    idx = int(indices[step - 1])

    state = np.asarray(
        table["observation.state"][idx].as_py(),
        dtype=float,
    )

    d.qpos[qaddrs[:5]] = np.deg2rad(state[:5])

    d.qpos[qaddrs[5]] = (
        low + np.clip(state[5], 0, 100)
        / 100.0 * (high - low)
    )

    mujoco.mj_forward(m, d)

    object_position = d.geom_xpos[oid].copy()
    object_rotation = d.geom_xmat[oid].reshape(3, 3)

    corners_world = (
        corners_local @ object_rotation.T
        + object_position
    )

    projections = [
        project(p) for p in corners_world
    ]

    valid = [
        p for p, depth in projections
        if p is not None
    ]

    depths = [
        depth for _, depth in projections
    ]

    if valid:
        uv = np.asarray(valid)

        bounds = [
            float(uv[:, 0].min()),
            float(uv[:, 1].min()),
            float(uv[:, 0].max()),
            float(uv[:, 1].max()),
        ]

        width = bounds[2] - bounds[0]
        height = bounds[3] - bounds[1]

        exceeds_image = bool(
            bounds[0] < 0
            or bounds[1] < 0
            or bounds[2] > 640
            or bounds[3] > 480
        )
    else:
        bounds = None
        width = None
        height = None
        exceeds_image = None

    camera_position = d.cam_xpos[cid].copy()

    # Closest distance from camera to oriented box.
    object_local_camera = (
        object_rotation.T @
        (camera_position - object_position)
    )

    outside = np.maximum(
        np.abs(object_local_camera) - half_size,
        0,
    )

    surface_distance = float(
        np.linalg.norm(outside)
    )

    gripper_info = []

    for gid, name in gripper_geoms:

        pixel, depth = project(
            d.geom_xpos[gid]
        )

        center_inside = bool(
            pixel is not None
            and 0 <= pixel[0] < 640
            and 0 <= pixel[1] < 480
        )

        gripper_info.append({
            "name": name,
            "center_inside_fov": center_inside,
            "pixel": pixel,
            "depth_m": float(depth),
        })

    row = {
        "step": step,
        "object_bbox_pixels": bounds,
        "bbox_width_pixels": width,
        "bbox_height_pixels": height,
        "bbox_exceeds_image": exceeds_image,
        "corners_in_front": int(
            sum(depth > 0 for depth in depths)
        ),
        "closest_surface_distance_mm": (
            surface_distance * 1000
        ),
        "camera_inside_object_box": bool(
            surface_distance < 1e-9
        ),
        "gripper_geom_centers": gripper_info,
    }

    records.append(row)

    print(f"\n===== STEP {step} =====")
    print(
        "OBJECT_BBOX_PIXELS:",
        None if bounds is None
        else np.round(bounds, 1).tolist()
    )
    print(
        "BBOX_WIDTH_HEIGHT:",
        None if width is None
        else [round(width, 1), round(height, 1)]
    )
    print("EXCEEDS_IMAGE:", exceeds_image)
    print("CORNERS_IN_FRONT:", row["corners_in_front"], "/8")
    print(
        "CLOSEST_SURFACE_DISTANCE_MM:",
        round(surface_distance * 1000, 2)
    )
    print(
        "CAMERA_INSIDE_OBJECT_BOX:",
        row["camera_inside_object_box"]
    )

    for item in gripper_info:
        print(
            "GRIPPER_GEOM:",
            item["name"],
            "CENTER_VISIBLE:",
            item["center_inside_fov"]
        )

report_path = OUT / "projection_audit.json"

report_path.write_text(
    json.dumps({
        "stage": "B386.9.39",
        "records": records,
        "limitations": [
            "Object is held at the scene pose.",
            "Gripper visibility uses geom centers only.",
            "Projection does not model occlusion.",
            "Real camera extrinsics are not calibrated.",
        ],
        "physics_steps": 0,
        "act_inference": False,
        "active_scale": 0.0,
    }, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

print("\n===== SAFETY =====")
print("PHYSICS_STEPS: 0")
print("ACT_INFERENCE: NO")
print("XML_MODIFIED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")
print("REPORT_SAVED:", report_path)
print("B386_9_39_COMPLETE")
