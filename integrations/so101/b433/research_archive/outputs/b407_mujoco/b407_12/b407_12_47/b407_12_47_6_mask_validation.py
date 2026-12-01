import json
import cv2
import numpy as np
import mujoco
from pathlib import Path
from PIL import Image

ROOT = Path.home() / "Projects/SO101-ACT-Residual-PPO"
OUT = ROOT / "outputs/b407_mujoco/b407_12/b407_12_47"

SCENE = ROOT / (
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/scene_b388_1_gap50.xml"
)

STATE = [
    -14.505494, -59.868134, 32.395603,
    97.978020, 16.351648, 50.212994
]

JOINTS = [
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper"
]

W, H = 640, 480
CAMERAS = ["front_cam", "wrist_cam"]

print("========== B407.12.47.6 START ==========")

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

# Restore robot
for name, value in zip(JOINTS, STATE):
    jid = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, name
    )
    assert jid >= 0

    addr = int(model.jnt_qposadr[jid])
    data.qpos[addr] = (
        0.7894891866084001
        if name == "gripper"
        else np.deg2rad(value)
    )

# Restore tissue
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

body = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_BODY, "b386_object"
)
assert body >= 0

geom_ids = [
    i for i in range(model.ngeom)
    if int(model.geom_bodyid[i]) == body
]
assert len(geom_ids) == 1

gid = geom_ids[0]

size = model.geom_size[gid].copy()
center = data.geom_xpos[gid].copy()
rotation = data.geom_xmat[gid].reshape(3, 3)

sx, sy, sz = size

corners_local = np.array([
    [x*sx, y*sy, z*sz]
    for x in [-1, 1]
    for y in [-1, 1]
    for z in [-1, 1]
])

corners_world = center + corners_local @ rotation.T

results = {}

with mujoco.Renderer(
    model, height=H, width=W
) as renderer:

    for camera in CAMERAS:

        cid = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_CAMERA, camera
        )

        R = data.cam_xmat[cid].reshape(3, 3)
        C = data.cam_xpos[cid]

        f = H / (
            2 * np.tan(
                np.deg2rad(model.cam_fovy[cid]) / 2
            )
        )

        projected = []

        for point in corners_world:
            pc = R.T @ (point - C)
            depth = -float(pc[2])

            if depth <= 1e-8:
                continue

            u = W/2 + f * pc[0]/depth
            v = H/2 - f * pc[1]/depth

            projected.append([u, v])

        assert len(projected) == 8

        projected = np.asarray(projected, dtype=np.float32)

        # Convex hull of projected 3D corners
        hull = cv2.convexHull(projected)

        theoretical_mask = np.zeros(
            (H, W), dtype=np.uint8
        )

        polygon = np.round(hull).astype(np.int32)

        cv2.fillConvexPoly(
            theoretical_mask,
            polygon,
            255
        )

        # Actual MuJoCo segmentation
        renderer.enable_segmentation_rendering()

        try:
            renderer.update_scene(data, camera=camera)
            seg = np.asarray(renderer.render()).copy()
        finally:
            renderer.disable_segmentation_rendering()

        actual_mask = (
            (seg[:, :, 0] == gid).astype(np.uint8) * 255
        )

        # Pixel-level comparison
        a = actual_mask > 0
        b = theoretical_mask > 0

        intersection = int(np.logical_and(a, b).sum())
        union = int(np.logical_or(a, b).sum())

        actual_pixels = int(a.sum())
        theoretical_pixels = int(b.sum())

        iou = intersection / union if union else 0
        recall = intersection / actual_pixels if actual_pixels else 0
        precision = intersection / theoretical_pixels if theoretical_pixels else 0

        # Actual and theoretical bounding boxes
        ay, ax = np.where(a)
        by, bx = np.where(b)

        actual_bbox = [
            int(ax.min()), int(ay.min()),
            int(ax.max()), int(ay.max())
        ]

        theoretical_bbox = [
            int(bx.min()), int(by.min()),
            int(bx.max()), int(by.max())
        ]

        # Center-point coverage
        pc = R.T @ (center - C)
        depth = -float(pc[2])

        u = W/2 + f*pc[0]/depth
        v = H/2 - f*pc[1]/depth

        ix, iy = int(round(u)), int(round(v))

        neighborhood = actual_mask[
            max(0, iy-2):min(H, iy+3),
            max(0, ix-2):min(W, ix+3)
        ]

        center_coverage = (
            float(np.count_nonzero(neighborhood)) /
            neighborhood.size
            if neighborhood.size else 0
        )

        # Difference visualization
        overlay = np.zeros((H, W, 3), dtype=np.uint8)

        overlay[a] = [0, 255, 0]
        overlay[b] = [255, 0, 0]
        overlay[np.logical_and(a, b)] = [255, 255, 0]

        cv2.rectangle(
            overlay,
            (max(0, ix-4), max(0, iy-4)),
            (min(W-1, ix+4), min(H-1, iy+4)),
            (255, 255, 255), 1
        )

        cv2.imwrite(
            str(OUT / f"B407_12_47_6_{camera}_OVERLAY.png"),
            overlay
        )

        result = {
            "camera": camera,
            "depth": float(depth),
            "projected_center": [float(u), float(v)],
            "actual_bbox": actual_bbox,
            "theoretical_bbox_clipped": theoretical_bbox,
            "actual_pixels": actual_pixels,
            "theoretical_pixels": theoretical_pixels,
            "intersection_pixels": intersection,
            "iou": float(iou),
            "precision": float(precision),
            "recall": float(recall),
            "center_5x5_coverage": center_coverage
        }

        results[camera] = result

        print("\n===== ", camera, " =====")
        print(json.dumps(result, indent=2))

report = {
    "stage": "B407.12.47.6",
    "geom_id": gid,
    "geom_type": int(model.geom_type[gid]),
    "geom_size": size.tolist(),
    "cameras": results,
    "simulation_stepped": False,
    "hardware_connected": False,
    "torque_enabled": False,
    "action_executed": False,
    "status": "PASS"
}

path = OUT / "B407_12_47_6_REPORT.json"

path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nREPORT:", path)
print("OVERLAYS:", OUT)
print("XML_MODIFIED: FALSE")
print("SIMULATION_STEPPED: FALSE")
print("HARDWARE_CONNECTED: FALSE")
print("TORQUE_ENABLE: FALSE")
print("ACTION_EXECUTED: FALSE")
print("========== B407.12.47.6 COMPLETE ==========")
