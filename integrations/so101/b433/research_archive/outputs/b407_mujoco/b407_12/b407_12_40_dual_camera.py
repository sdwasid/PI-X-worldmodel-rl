import json
import numpy as np
import mujoco
from pathlib import Path
from PIL import Image, ImageDraw

OUT = Path("outputs/b407_mujoco/b407_12")
SCENE = Path(
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/scene_b388_1_gap50.xml"
)

state = np.array([
    -14.505494, -59.868134, 32.395603,
    97.978020, 16.351648, 50.212994
])

object_pos = [0.2728, 0.1656, 0.053]
object_quat = [1, 0, 0, 0]

def axis_quat(axis, degrees):
    q = np.zeros(4)
    mujoco.mju_axisAngle2Quat(
        q, np.array(axis, dtype=float),
        np.deg2rad(degrees)
    )
    return q

def mul(a, b):
    q = np.zeros(4)
    mujoco.mju_mulQuat(q, a, b)
    return q

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

names = [
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper"
]

jids = [
    mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)
    for n in names
]
aids = [
    mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
    for n in names
]

qids = [model.jnt_qposadr[j] for j in jids]

mujoco.mj_resetData(model, data)

data.qpos[qids[:5]] = np.deg2rad(state[:5])

lo, hi = model.actuator_ctrlrange[aids[5]]
data.qpos[qids[5]] = lo + state[5] / 100 * (hi - lo)

ojid = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_JOINT,
    "b386_object_freejoint"
)
oa = model.jnt_qposadr[ojid]

data.qpos[oa:oa+3] = object_pos
data.qpos[oa+3:oa+7] = object_quat

mujoco.mj_forward(model, data)

assert data.ncon == 0, "INITIAL_COLLISION"

geom_id = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom"
)

wrist_id = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_CAMERA,
    "wrist_cam"
)

source_q = model.cam_quat[wrist_id].copy()

model.cam_quat[wrist_id] = mul(
    source_q,
    mul(
        axis_quat([0, 1, 0], 29),
        axis_quat([1, 0, 0], 18)
    )
)

mujoco.mj_forward(model, data)

model.vis.global_.offwidth = 640
model.vis.global_.offheight = 480

results = {}

print("========== B407.12.40 START ==========")

with mujoco.Renderer(model, height=480, width=640) as renderer:

    for camera in ["front_cam", "wrist_cam"]:

        renderer.update_scene(data, camera=camera)

        renderer.enable_segmentation_rendering()
        try:
            seg = np.asarray(renderer.render()).copy()
        finally:
            renderer.disable_segmentation_rendering()

        mask = seg[:, :, 0] == geom_id
        ys, xs = np.where(mask)

        assert len(xs) >= 100, f"{camera}: TARGET_NOT_DETECTED"

        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())

        inside = (
            x0 >= 0 and y0 >= 0
            and x1 < 640 and y1 < 480
        )

        center = [float(xs.mean()), float(ys.mean())]
        error = float(np.hypot(center[0]-320, center[1]-240))

        renderer.update_scene(data, camera=camera)
        rgb = np.asarray(renderer.render()).copy()

        Image.fromarray(
            (mask.astype(np.uint8) * 255)
        ).save(OUT / f"B407_12_40_{camera}_mask.png")

        overlay = Image.fromarray(rgb)
        draw = ImageDraw.Draw(overlay)
        draw.rectangle(
            (x0, y0, x1, y1),
            outline="red", width=3
        )
        draw.ellipse(
            (center[0]-5, center[1]-5,
             center[0]+5, center[1]+5),
            fill="yellow"
        )

        overlay.save(
            OUT / f"B407_12_40_{camera}_overlay.png"
        )

        results[camera] = {
            "pixels": len(xs),
            "bbox": [x0, y0, x1, y1],
            "center": center,
            "center_error": error,
            "inside": inside,
            "detected": True
        }

        print("\nCAMERA:", camera)
        print("PIXELS:", len(xs))
        print("BBOX:", [x0, y0, x1, y1])
        print("CENTER:", center)
        print("CENTER_ERROR:", round(error, 3))
        print("INSIDE:", inside)

        assert inside, f"{camera}: TARGET_OUTSIDE_IMAGE"

report = {
    "stage": "B407.12.40",
    "episode": 37,
    "wrist_yaw": 29,
    "wrist_pitch": 18,
    "cameras": results,
    "xml_modified": False,
    "simulation_stepped": False,
    "hardware_connected": False,
    "torque_enabled": False,
    "status": "PASS"
}

path = OUT / "B407_12_40_REPORT.json"
path.write_text(
    json.dumps(report, indent=2, ensure_ascii=False)
)

print("\nREPORT:", path)
print("DUAL_CAMERA_VISUAL_ACCEPTANCE: PASS")
print("XML_MODIFIED: FALSE")
print("SIMULATION_STEPPED: FALSE")
print("HARDWARE_CONNECTED: FALSE")
print("TORQUE_ENABLE: FALSE")
print("========== B407.12.40 COMPLETE ==========")
