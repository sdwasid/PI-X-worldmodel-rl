import json
import cv2
import numpy as np
import mujoco

from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path.cwd()

OUT = ROOT / "outputs/b407_mujoco/b407_12/b407_12_41"
OUT.mkdir(parents=True, exist_ok=True)

DATA = Path.home() / (
    ".cache/huggingface/lerobot/local/"
    "so101_pick_place_left_to_right_final75"
)

REAL = {
    "front": OUT / "B407_12_41_EP37_FRAME000_front.png",
    "wrist": OUT / "B407_12_41_EP37_FRAME000_wrist.png",
}

SCENE = ROOT / (
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/scene_b388_1_gap50.xml"
)

STATE = np.array([
    -14.505494,
    -59.868134,
     32.395603,
     97.978020,
     16.351648,
     50.212994,
], dtype=np.float64)

OBJECT = np.array([
    0.2728, 0.1656, 0.053,
    1.0, 0.0, 0.0, 0.0
], dtype=np.float64)

REPORT = OUT / "B407_12_41_4_REPORT.json"

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def quat_mul(a, b):
    result = np.zeros(4, dtype=np.float64)
    mujoco.mju_mulQuat(result, a, b)
    return result

def axis_quat(axis, degrees):
    q = np.zeros(4, dtype=np.float64)
    mujoco.mju_axisAngle2Quat(
        q,
        np.asarray(axis, dtype=np.float64),
        np.deg2rad(degrees)
    )
    return q

def image_metrics(img):
    img = np.asarray(img, dtype=np.uint8)

    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    edges = cv2.Canny(gray, 80, 160)

    histograms = []

    for channel in range(3):
        hist = cv2.calcHist(
            [img], [channel], None, [64], [0, 256]
        ).flatten()

        hist /= max(hist.sum(), 1)
        histograms.append(hist)

    return {
        "shape": list(img.shape),
        "rgb_mean": img.mean(axis=(0, 1)).tolist(),
        "rgb_std": img.std(axis=(0, 1)).tolist(),
        "rgb_min": img.min(axis=(0, 1)).tolist(),
        "rgb_max": img.max(axis=(0, 1)).tolist(),
        "gray_mean": float(gray.mean()),
        "gray_std": float(gray.std()),
        "edge_density": float(np.mean(edges > 0)),
        "histogram": np.stack(histograms).tolist(),
    }

def compare_metrics(real, sim):
    a = np.asarray(real, dtype=np.float32)
    b = np.asarray(sim, dtype=np.float32)

    rmse = float(np.sqrt(np.mean((a - b) ** 2)))
    mae = float(np.mean(np.abs(a - b)))

    hist_a = np.asarray(
        image_metrics(real)["histogram"]
    )
    hist_b = np.asarray(
        image_metrics(sim)["histogram"]
    )

    return {
        "pixel_mae": mae,
        "pixel_rmse": rmse,
        "rgb_mean_difference": (
            np.abs(
                np.asarray(real).mean(axis=(0, 1))
                - np.asarray(sim).mean(axis=(0, 1))
            ).tolist()
        ),
        "gray_mean_difference": abs(
            image_metrics(real)["gray_mean"]
            - image_metrics(sim)["gray_mean"]
        ),
        "gray_std_difference": abs(
            image_metrics(real)["gray_std"]
            - image_metrics(sim)["gray_std"]
        ),
        "edge_density_difference": abs(
            image_metrics(real)["edge_density"]
            - image_metrics(sim)["edge_density"]
        ),
        "histogram_l1": float(
            np.abs(hist_a - hist_b).sum()
        ),
    }

print("========== B407.12.41.4 START ==========")

require(SCENE.is_file(), "SCENE_MISSING")

for name, path in REAL.items():
    require(path.is_file(), f"REAL_IMAGE_MISSING:{name}")

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

joint_names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

joint_ids = [
    mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, name
    )
    for name in joint_names
]

require(
    all(j >= 0 for j in joint_ids),
    "JOINT_MISSING"
)

qpos_ids = [
    int(model.jnt_qposadr[j])
    for j in joint_ids
]

mujoco.mj_resetData(model, data)

# 恢复 EP37 真实初始关节状态
data.qpos[qpos_ids[:5]] = np.deg2rad(STATE[:5])

# B407.12.39 已验证的夹爪仿真状态
data.qpos[qpos_ids[5]] = 0.7894891866084001

# 恢复纸巾位置
object_jid = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_JOINT,
    "b386_object_freejoint"
)

require(object_jid >= 0, "OBJECT_JOINT_MISSING")

object_addr = int(model.jnt_qposadr[object_jid])

data.qpos[object_addr:object_addr + 7] = OBJECT

# 只进行前向运动学计算，不进行物理步进
mujoco.mj_forward(model, data)

print("MUJOCO_INITIALIZATION: PASS")
print("INITIAL_COLLISIONS:", data.ncon)

require(data.ncon == 0, "INITIAL_COLLISION")

camera_ids = {}

for name in ["front_cam", "wrist_cam"]:
    cid = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_CAMERA,
        name
    )
    require(cid >= 0, f"CAMERA_MISSING:{name}")
    camera_ids[name] = cid

# 仅在内存中应用已经验证的 Wrist 相机姿态
wrist_id = camera_ids["wrist_cam"]

source_q = model.cam_quat[wrist_id].copy()

q_yaw = axis_quat([0, 1, 0], 29)
q_pitch = axis_quat([1, 0, 0], 18)

model.cam_quat[wrist_id] = quat_mul(
    source_q,
    quat_mul(q_yaw, q_pitch)
)

# B407.12.41.5 FIX:
# Recompute camera transforms after changing camera quaternion.
mujoco.mj_forward(model, data)

print("WRIST_CAMERA_YAW: 29")
print("WRIST_CAMERA_PITCH: 18")
print("CAMERA_FORWARD_UPDATE: PASS")
print("UPDATED_CAMERA_QUAT:",
      model.cam_quat[wrist_id].tolist())
print("UPDATED_CAMERA_XMAT:",
      data.cam_xmat[wrist_id].tolist())

model.vis.global_.offwidth = 640
model.vis.global_.offheight = 480

sim_images = {}
sim_masks = {}
target_id = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom"
)

require(target_id >= 0, "TARGET_GEOM_MISSING")

with mujoco.Renderer(model, height=480, width=640) as renderer:

    for name, camera in [
        ("front", "front_cam"),
        ("wrist", "wrist_cam"),
    ]:

        renderer.update_scene(data, camera=camera)

        rgb = np.asarray(renderer.render()).copy()

        require(
            rgb.shape == (480, 640, 3),
            f"INVALID_RENDER:{name}"
        )

        sim_images[name] = rgb

        Image.fromarray(rgb).save(
            OUT / f"B407_12_41_4_SIM_{name}.png"
        )

        renderer.enable_segmentation_rendering()

        seg = np.asarray(renderer.render()).copy()

        renderer.disable_segmentation_rendering()

        mask = seg[:, :, 0] == target_id

        sim_masks[name] = mask

        ys, xs = np.where(mask)

        require(len(xs) > 0, f"TARGET_NOT_VISIBLE:{name}")

        bbox = [
            int(xs.min()),
            int(ys.min()),
            int(xs.max()),
            int(ys.max())
        ]

        print(
            f"{name.upper()} TARGET:",
            "PIXELS=", len(xs),
            "BBOX=", bbox
        )

        Image.fromarray(
            (mask * 255).astype(np.uint8)
        ).save(
            OUT / f"B407_12_41_4_SIM_{name}_mask.png"
        )

results = {}

for name in ["front", "wrist"]:

    real = np.asarray(
        Image.open(REAL[name]).convert("RGB")
    )

    sim = sim_images[name]

    require(real.shape == sim.shape, f"SHAPE_MISMATCH:{name}")

    real_metrics = image_metrics(real)
    sim_metrics = image_metrics(sim)

    difference = cv2.absdiff(real, sim)

    # 放大差异图，仅用于可视化
    difference = np.clip(
        difference.astype(np.float32) * 2.0,
        0, 255
    ).astype(np.uint8)

    Image.fromarray(difference).save(
        OUT / f"B407_12_41_4_{name}_difference.png"
    )

    comparison = Image.new(
        "RGB", (1920, 480), (255, 255, 255)
    )

    comparison.paste(Image.fromarray(real), (0, 0))
    comparison.paste(Image.fromarray(sim), (640, 0))
    comparison.paste(Image.fromarray(difference), (1280, 0))

    draw = ImageDraw.Draw(comparison)
    draw.text((10, 10), "REAL", fill="red")
    draw.text((650, 10), "MUJOCO", fill="red")
    draw.text((1290, 10), "ABS DIFFERENCE x2", fill="red")

    comparison.save(
        OUT / f"B407_12_41_4_{name}_comparison.png"
    )

    results[name] = {
        "real": real_metrics,
        "simulation": sim_metrics,
        "comparison": compare_metrics(real, sim),
        "target_mask_pixels": int(sim_masks[name].sum()),
    }

    print(f"\n===== {name.upper()} METRICS =====")

    print("REAL RGB MEAN:", real_metrics["rgb_mean"])
    print("SIM RGB MEAN:", sim_metrics["rgb_mean"])

    print("REAL GRAY STD:", real_metrics["gray_std"])
    print("SIM GRAY STD:", sim_metrics["gray_std"])

    print("REAL EDGE DENSITY:", real_metrics["edge_density"])
    print("SIM EDGE DENSITY:", sim_metrics["edge_density"])

    print("PIXEL MAE:", results[name]["comparison"]["pixel_mae"])
    print("PIXEL RMSE:", results[name]["comparison"]["pixel_rmse"])

report = {
    "stage": "B407.12.41.4",
    "episode": 37,
    "frame": 0,
    "real_resolution": [640, 480],
    "simulation_resolution": [640, 480],
    "wrist_yaw": 29,
    "wrist_pitch": 18,
    "initial_collisions": int(data.ncon),
    "target_geom_id": int(target_id),
    "results": results,
    "xml_modified": False,
    "simulation_stepped": False,
    "action_executed": False,
    "hardware_connected": False,
    "torque_enabled": False,
    "active_scale": 0.0,
    "status": "PASS",
}

REPORT.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nREPORT:", REPORT)
print("DUAL_CAMERA_COMPARISON: PASS")
print("XML_MODIFIED: FALSE")
print("SIMULATION_STEPPED: FALSE")
print("ACTION_EXECUTED: FALSE")
print("HARDWARE_CONNECTED: FALSE")
print("TORQUE_ENABLE: FALSE")
print("ACTIVE_SCALE: 0.0")
print("========== B407.12.41.4 COMPLETE ==========")
