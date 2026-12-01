import json
import numpy as np
import mujoco
from pathlib import Path

ROOT = Path.home() / "Projects/SO101-ACT-Residual-PPO"

SCENE = ROOT / (
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/scene_b388_1_gap50.xml"
)

OUT = ROOT / "outputs/b407_mujoco/b407_12/b407_12_47"
OUT.mkdir(parents=True, exist_ok=True)

print("========== B407.12.47.8 START ==========")

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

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
    assert jid >= 0
    addr = int(model.jnt_qposadr[jid])
    data.qpos[addr] = (
        0.7894891866084001 if name == "gripper"
        else np.deg2rad(value)
    )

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

gid = 60
assert int(model.geom_type[gid]) == int(
    mujoco.mjtGeom.mjGEOM_BOX
)

center = data.geom_xpos[gid].copy()
R_geom = data.geom_xmat[gid].reshape(3,3).copy()
half = model.geom_size[gid].copy()

# BOX 八个顶点
signs = np.array([
    [-1,-1,-1], [-1,-1,1],
    [-1,1,-1], [-1,1,1],
    [1,-1,-1], [1,-1,1],
    [1,1,-1], [1,1,1]
], dtype=float)

local_corners = signs * half
world_corners = local_corners @ R_geom.T + center

results = {
    "stage": "B407.12.47.8",
    "target_center": center.tolist(),
    "target_half_size": half.tolist(),
    "cameras": {}
}

with mujoco.Renderer(
    model, height=480, width=640
) as renderer:

    for name in ["front_cam", "wrist_cam"]:

        cid = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_CAMERA, name
        )
        assert cid >= 0

        cam_pos = data.cam_xpos[cid].copy()
        cam_R = data.cam_xmat[cid].reshape(3,3).copy()

        fovy = np.deg2rad(model.cam_fovy[cid])
        fy = 480 / (2 * np.tan(fovy / 2))
        fx = fy
        cx, cy = 320.0, 240.0

        # 世界坐标转相机坐标
        camera_xyz = (world_corners - cam_pos) @ cam_R

        projected = []

        for p in camera_xyz:
            depth = -p[2]

            if depth <= 0:
                projected.append(None)
            else:
                projected.append([
                    float(fx * p[0] / depth + cx),
                    float(-fy * p[1] / depth + cy)
                ])

        valid = [
            p for p in projected if p is not None
        ]

        projection_bbox = None

        if valid:
            arr = np.asarray(valid)
            projection_bbox = [
                float(arr[:,0].min()),
                float(arr[:,1].min()),
                float(arr[:,0].max()),
                float(arr[:,1].max())
            ]

        # 实际分割
        renderer.enable_segmentation_rendering()
        try:
            renderer.update_scene(data, camera=name)
            seg = np.asarray(renderer.render()).copy()
        finally:
            renderer.disable_segmentation_rendering()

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

        # 实际深度图
        renderer.enable_depth_rendering()
        try:
            renderer.update_scene(data, camera=name)
            depth_image = np.asarray(
                renderer.render()
            ).copy()
        finally:
            renderer.disable_depth_rendering()

        depth_stats = None

        if len(xs):
            values = depth_image[ys, xs]
            depth_stats = {
                "min": float(np.min(values)),
                "median": float(np.median(values)),
                "max": float(np.max(values))
            }

        # 相机光轴方向
        forward = -cam_R[:,2]

        result = {
            "camera_position": cam_pos.tolist(),
            "camera_forward": forward.tolist(),
            "fovy": float(model.cam_fovy[cid]),
            "focal_length": [fx, fy],
            "corner_camera_coordinates": camera_xyz.tolist(),
            "corner_projection": projected,
            "projection_bbox": projection_bbox,
            "actual_segmentation": actual,
            "actual_depth": depth_stats,
        }

        results["cameras"][name] = result

        print("\n===== CAMERA:", name, "=====")
        print(json.dumps(result, indent=2))

        if actual:
            projected_center = (
                np.mean(np.asarray(valid), axis=0)
            )
            actual_center = np.asarray(
                actual["centroid"]
            )

            print(
                "CENTER_ERROR:",
                float(np.linalg.norm(
                    projected_center - actual_center
                ))
            )

report = OUT / "B407_12_47_8_REPORT.json"

report.write_text(
    json.dumps(results, indent=2),
    encoding="utf-8"
)

print("\nREPORT:", report)
print("XML_MODIFIED: FALSE")
print("SIMULATION_STEPPED: FALSE")
print("HARDWARE_CONNECTED: FALSE")
print("TORQUE_ENABLE: FALSE")
print("ACTION_EXECUTED: FALSE")
print("========== B407.12.47.8 COMPLETE ==========")
