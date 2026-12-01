import json
import hashlib
import numpy as np
import mujoco
from pathlib import Path
from collections import Counter

ROOT = Path.home() / "Projects/SO101-ACT-Residual-PPO"

SCENE = ROOT / (
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/scene_b388_1_gap50.xml"
)

OUT = ROOT / "outputs/b407_mujoco/b407_12/b407_12_48"
OUT.mkdir(parents=True, exist_ok=True)

REAL_DIR = ROOT / "outputs/b407_mujoco/b407_12/b407_12_41"

print("========== B407.12.48 START ==========")

assert SCENE.is_file(), f"SCENE MISSING: {SCENE}"

xml_hash = hashlib.sha256(SCENE.read_bytes()).hexdigest()

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

# EP37 reference state
STATE = [
    -14.505494, -59.868134, 32.395603,
    97.978020, 16.351648, 50.212994
]

JOINTS = [
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper"
]

for name, value in zip(JOINTS, STATE):
    jid = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, name
    )
    assert jid >= 0, f"JOINT MISSING: {name}"

    addr = int(model.jnt_qposadr[jid])

    data.qpos[addr] = (
        0.7894891866084001
        if name == "gripper"
        else np.deg2rad(value)
    )

# Restore object
ojid = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_JOINT,
    "b386_object_freejoint"
)
assert ojid >= 0

addr = int(model.jnt_qposadr[ojid])

data.qpos[addr:addr+7] = [
    0.2728, 0.1656, 0.053, 1, 0, 0, 0
]

mujoco.mj_forward(model, data)

gid = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom"
)
assert gid >= 0

center = data.geom_xpos[gid].copy()
rotation = data.geom_xmat[gid].reshape(3,3).copy()
half = model.geom_size[gid].copy()

signs = np.array([
    [-1,-1,-1], [-1,-1,1],
    [-1,1,-1], [-1,1,1],
    [1,-1,-1], [1,-1,1],
    [1,1,-1], [1,1,1]
], dtype=float)

corners = signs * half
world_corners = corners @ rotation.T + center

report = {
    "stage": "B407.12.48",
    "scene": str(SCENE),
    "scene_sha256": xml_hash,
    "reference_episode": 37,
    "target_geom_id": int(gid),
    "target_center": center.tolist(),
    "target_half_size": half.tolist(),
    "cameras": {},
    "safety": {
        "xml_modified": False,
        "simulation_stepped": False,
        "hardware_connected": False,
        "torque_enabled": False,
        "action_executed": False,
        "active_scale": 0.0
    }
}

print("\n===== SCENE =====")
print("XML:", SCENE)
print("SHA256:", xml_hash)
print("INITIAL COLLISIONS:", data.ncon)
print("TARGET:", center.tolist())

CAMERAS = ["front_cam", "wrist_cam"]

with mujoco.Renderer(
    model, height=480, width=640
) as renderer:

    for name in CAMERAS:

        print("\n" + "="*55)
        print("CAMERA:", name)

        cid = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_CAMERA, name
        )
        assert cid >= 0

        bid = int(model.cam_bodyid[cid])
        body_name = mujoco.mj_id2name(
            model, mujoco.mjtObj.mjOBJ_BODY, bid
        )

        cam_pos_local = model.cam_pos[cid].copy()
        cam_quat_local = model.cam_quat[cid].copy()

        cam_pos_world = data.cam_xpos[cid].copy()
        cam_R = data.cam_xmat[cid].reshape(3,3).copy()

        body_R = data.xmat[bid].reshape(3,3).copy()
        body_pos = data.xpos[bid].copy()

        predicted_world_pos = (
            body_pos + body_R @ cam_pos_local
        )

        position_error = float(
            np.linalg.norm(
                predicted_world_pos - cam_pos_world
            )
        )

        # Camera projection
        fovy = np.deg2rad(model.cam_fovy[cid])
        fy = 480 / (2*np.tan(fovy/2))
        fx = fy

        camera_xyz = (
            world_corners - cam_pos_world
        ) @ cam_R

        projected = []

        for p in camera_xyz:
            depth = -p[2]

            if depth <= 0:
                projected.append(None)
            else:
                projected.append([
                    float(fx*p[0]/depth + 320),
                    float(-fy*p[1]/depth + 240)
                ])

        valid = [p for p in projected if p is not None]

        bbox = None

        if valid:
            arr = np.asarray(valid)
            bbox = [
                float(arr[:,0].min()),
                float(arr[:,1].min()),
                float(arr[:,0].max()),
                float(arr[:,1].max())
            ]

        # Actual segmentation
        renderer.enable_segmentation_rendering()

        try:
            renderer.update_scene(data, camera=name)
            seg = np.asarray(renderer.render()).copy()
        finally:
            renderer.disable_segmentation_rendering()

        assert seg.shape == (480,640,2), seg.shape

        mask = seg[:,:,0] == gid
        ys, xs = np.where(mask)

        actual = None

        if len(xs):
            actual = {
                "pixels": int(len(xs)),
                "bbox": [
                    int(xs.min()), int(ys.min()),
                    int(xs.max()), int(ys.max())
                ],
                "centroid": [
                    float(xs.mean()), float(ys.mean())
                ]
            }

        # Occluder / other geometry statistics
        counts = {}

        if bbox is not None:

            x0 = max(0, int(np.floor(bbox[0])))
            y0 = max(0, int(np.floor(bbox[1])))
            x1 = min(639, int(np.ceil(bbox[2])))
            y1 = min(479, int(np.ceil(bbox[3])))

            region = seg[y0:y1+1, x0:x1+1, 0]

            values, frequencies = np.unique(
                region, return_counts=True
            )

            ranking = sorted(
                zip(values.tolist(), frequencies.tolist()),
                key=lambda x: x[1],
                reverse=True
            )

            for object_id, count in ranking[:12]:

                if object_id < 0:
                    object_name = "BACKGROUND"
                else:
                    object_name = mujoco.mj_id2name(
                        model,
                        mujoco.mjtObj.mjOBJ_GEOM,
                        int(object_id)
                    )

                counts[str(object_id)] = {
                    "name": object_name or "UNNAMED",
                    "pixels": int(count)
                }

        result = {
            "camera_id": int(cid),
            "parent_body_id": bid,
            "parent_body_name": body_name,
            "local_position": cam_pos_local.tolist(),
            "local_quaternion_wxyz": cam_quat_local.tolist(),
            "world_position": cam_pos_world.tolist(),
            "world_rotation": cam_R.tolist(),
            "parent_transform_position_error": position_error,
            "fovy": float(model.cam_fovy[cid]),
            "focal_length_pixels": [fx, fy],
            "target_camera_coordinates": camera_xyz.tolist(),
            "projected_corners": projected,
            "projected_bbox": bbox,
            "actual_segmentation": actual,
            "geometry_in_projected_region": counts
        }

        report["cameras"][name] = result

        print("PARENT:", body_name, bid)
        print("LOCAL POSITION:", cam_pos_local)
        print("LOCAL QUATERNION:", cam_quat_local)
        print("WORLD POSITION:", cam_pos_world)
        print("POSITION TRANSFORM ERROR:", position_error)
        print("FOVY:", model.cam_fovy[cid])
        print("PROJECTED BBOX:", bbox)
        print("ACTUAL MASK:", actual)
        print("GEOMETRY IN PROJECTED REGION:")
        print(json.dumps(counts, indent=2))

        assert position_error < 1e-5, (
            f"CAMERA_TRANSFORM_MISMATCH:{name}"
        )

# Save report
report_path = OUT / "B407_12_48_REPORT.json"

report_path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n===== FINAL =====")
print("CAMERA_COUNT:", len(report["cameras"]))
print("CAMERA_TRANSFORM_VALIDATION: PASS")
print("REPORT:", report_path)
print("XML_MODIFIED: FALSE")
print("SIMULATION_STEPPED: FALSE")
print("HARDWARE_CONNECTED: FALSE")
print("TORQUE_ENABLE: FALSE")
print("ACTION_EXECUTED: FALSE")
print("ACTIVE_SCALE: 0.0")
print("========== B407.12.48 COMPLETE ==========")
