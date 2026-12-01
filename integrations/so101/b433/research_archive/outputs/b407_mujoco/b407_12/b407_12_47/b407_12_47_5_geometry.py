import json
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

print("========== B407.12.47.5 START ==========")

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

# Restore robot state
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

body = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_BODY, "b386_object"
)
assert body >= 0

geom_ids = [
    i for i in range(model.ngeom)
    if model.geom_bodyid[i] == body
]
assert geom_ids

gid = geom_ids[0]

geom_type = int(model.geom_type[gid])
geom_size = model.geom_size[gid].copy()
geom_pos = data.geom_xpos[gid].copy()
geom_rot = data.geom_xmat[gid].reshape(3, 3).copy()

print("GEOM ID:", gid)
print("GEOM TYPE:", geom_type)
print("GEOM SIZE:", geom_size.tolist())
print("GEOM POSITION:", geom_pos.tolist())
print("GEOM ROTATION:", geom_rot.tolist())

# Construct conservative local bounding corners
sx, sy, sz = geom_size

local_corners = np.array([
    [x*sx, y*sy, z*sz]
    for x in [-1, 1]
    for y in [-1, 1]
    for z in [-1, 1]
])

world_corners = (
    geom_pos +
    local_corners @ geom_rot.T
)

def project(point, cid):
    R = data.cam_xmat[cid].reshape(3, 3)
    C = data.cam_xpos[cid]

    pc = R.T @ (point - C)
    depth = -float(pc[2])

    if depth <= 0:
        return None

    f = H / (
        2 * np.tan(np.deg2rad(model.cam_fovy[cid]) / 2)
    )

    u = W/2 + f * pc[0] / depth
    v = H/2 - f * pc[1] / depth

    return [float(u), float(v)]

results = {}

with mujoco.Renderer(
    model, height=H, width=W
) as renderer:

    for camera in CAMERAS:

        cid = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_CAMERA, camera
        )

        renderer.enable_segmentation_rendering()

        try:
            renderer.update_scene(data, camera=camera)
            seg = np.asarray(renderer.render()).copy()
        finally:
            renderer.disable_segmentation_rendering()

        mask = seg[:, :, 0] == gid

        ys, xs = np.where(mask)

        assert len(xs) > 0, f"TARGET_NOT_VISIBLE:{camera}"

        actual = [
            int(xs.min()), int(ys.min()),
            int(xs.max()), int(ys.max())
        ]

        center = geom_pos
        center_pixel = project(center, cid)

        projected = [
            project(p, cid) for p in world_corners
        ]

        valid = [
            p for p in projected
            if p is not None
        ]

        assert valid, f"NO_VALID_PROJECTIONS:{camera}"

        projected_bbox = [
            float(min(p[0] for p in valid)),
            float(min(p[1] for p in valid)),
            float(max(p[0] for p in valid)),
            float(max(p[1] for p in valid))
        ]

        px, py = center_pixel
        ix, iy = int(round(px)), int(round(py))

        center_inside_mask = (
            0 <= ix < W and
            0 <= iy < H and
            bool(mask[iy, ix])
        )

        # IoU of projected and actual bounding boxes
        ax0, ay0, ax1, ay1 = actual
        bx0, by0, bx1, by1 = projected_bbox

        ix0 = max(ax0, bx0)
        iy0 = max(ay0, by0)
        ix1 = min(ax1, bx1)
        iy1 = min(ay1, by1)

        intersection = (
            max(0, ix1-ix0) * max(0, iy1-iy0)
        )

        area_a = (ax1-ax0) * (ay1-ay0)
        area_b = max(0, bx1-bx0) * max(0, by1-by0)

        union = area_a + area_b - intersection
        iou = intersection / union if union > 0 else 0

        result = {
            "actual_bbox": actual,
            "actual_center": [
                float(xs.mean()), float(ys.mean())
            ],
            "projected_center": center_pixel,
            "projected_corners": projected,
            "projected_bbox": projected_bbox,
            "center_inside_actual_mask": center_inside_mask,
            "bbox_iou": float(iou),
            "actual_pixels": int(len(xs)),
            "projected_corners_in_front": len(valid)
        }

        results[camera] = result

        print("\n===== CAMERA:", camera, "=====")
        print(json.dumps(result, indent=2))

report = {
    "stage": "B407.12.47.5",
    "geom_id": gid,
    "geom_type": geom_type,
    "geom_size": geom_size.tolist(),
    "geom_position": geom_pos.tolist(),
    "cameras": results,
    "simulation_stepped": False,
    "hardware_connected": False,
    "torque_enabled": False,
    "action_executed": False,
    "status": "PASS"
}

path = OUT / "B407_12_47_5_REPORT.json"
path.write_text(json.dumps(report, indent=2))

print("\nREPORT:", path)
print("XML_MODIFIED: FALSE")
print("SIMULATION_STEPPED: FALSE")
print("HARDWARE_CONNECTED: FALSE")
print("TORQUE_ENABLE: FALSE")
print("ACTION_EXECUTED: FALSE")
print("========== B407.12.47.5 COMPLETE ==========")
