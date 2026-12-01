import json
import numpy as np
import mujoco
from pathlib import Path
from PIL import Image

ROOT = Path.cwd()
OUT = ROOT / "outputs/b407_mujoco/b407_12/b407_12_53_7_18_10"

SCENE = ROOT / (
    "outputs/b407_mujoco/b407_12/b407_12_53/"
    "scene_b407_12_53_2_bin2_left_candidate.xml"
)

CONFIG = ROOT / (
    "outputs/b407_mujoco/b407_12/b407_12_53_7_18_7/"
    "WRIST_BEST_CAMERA_CONFIG.json"
)

cfg = json.loads(CONFIG.read_text())
p = cfg["parameters"]

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

cid = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam"
)

assert cid >= 0

gid = 48
assert model.ngeom > gid
assert int(model.geom_bodyid[gid]) == 7

print("MUJOCO:", mujoco.__version__)
print("CAMERA:", cid)
print("MOUNT GEOM:", gid)
print("MOUNT NAME:", mujoco.mj_id2name(
    model, mujoco.mjtObj.mjOBJ_GEOM, gid
))
print("MOUNT SIZE:", model.geom_size[gid])
print("MOUNT POS:", model.geom_pos[gid])

# Apply W0169
base_pos = model.cam_pos[cid].copy()
base_quat = model.cam_quat[cid].copy()

from scipy.spatial.transform import Rotation

model.cam_pos[cid] = (
    base_pos + np.asarray(p["offset_mm"]) / 1000
)

q = Rotation.from_quat([
    base_quat[1], base_quat[2],
    base_quat[3], base_quat[0]
]) * Rotation.from_euler(
    "xyz",
    [p["pitch"], p["yaw"], p["roll"]],
    degrees=True
)

q = q.as_quat()
model.cam_quat[cid] = [q[3], q[0], q[1], q[2]]

sensor = model.cam_sensorsize[cid]
focal = sensor[1] / (
    2 * np.tan(np.deg2rad(p["fovy"]) / 2)
)

intrinsic = model.cam_intrinsic[cid].copy()
model.cam_intrinsic[cid] = [
    focal, focal, intrinsic[2], intrinsic[3]
]

mujoco.mj_forward(model, data)

def render(label, hide_mount):

    option = mujoco.MjvOption()

    if hide_mount:
        # Isolate Geom 48 without hiding the other robot geometry.
        model.geom_group[gid] = 5
        option.geomgroup[5] = 0

    else:
        model.geom_group[gid] = 2
        option.geomgroup[5] = 1

    renderer = mujoco.Renderer(
        model, height=480, width=640
    )

    renderer.update_scene(
        data,
        camera="wrist_cam",
        scene_option=option
    )

    rgb = renderer.render().copy()
    Image.fromarray(rgb).save(
        OUT / f"{label}_RGB.png"
    )

    renderer.enable_segmentation_rendering()
    renderer.update_scene(
        data,
        camera="wrist_cam",
        scene_option=option
    )

    seg = renderer.render().copy()
    renderer.close()

    ids = seg[:, :, 0]
    types = seg[:, :, 1]

    results = {}

    groups = {
        "tissue": [60],
        "camera_mount": [48],
        "gripper": [
            i for i in range(model.ngeom)
            if int(model.geom_bodyid[i]) in (6, 8)
            and int(model.geom_group[i]) in (2, 3)
        ],
        "bin1": [2, 3, 4, 5, 6],
        "bin2": [7, 8, 9, 10, 11]
    }

    for name, geom_ids in groups.items():
        mask = np.zeros((480, 640), dtype=bool)

        for i in geom_ids:
            mask |= (
                (ids == i)
                & (types == int(mujoco.mjtObj.mjOBJ_GEOM))
            )

        results[name] = int(mask.sum())

    print(label, results)

    return results

baseline = render("BASELINE_MOUNT_VISIBLE", False)
hidden = render("MOUNT_HIDDEN_DIAGNOSTIC", True)

report = {
    "stage": "B407.12.53.7.18.10",
    "baseline": baseline,
    "mount_hidden": hidden,
    "gripper_pixel_gain": (
        hidden["gripper"] - baseline["gripper"]
    ),
    "tissue_pixel_gain": (
        hidden["tissue"] - baseline["tissue"]
    ),
    "simulation_stepped": False,
    "hardware_connected": False,
    "torque_enable": False,
    "active_scale": 0.0
}

(OUT / "MOUNT_OCCLUSION_REPORT.json").write_text(
    json.dumps(report, indent=2)
)

print("\n========== FINAL ==========")
print(json.dumps(report, indent=2))
print("STATUS: PASS")
print("SIMULATION_STEPPED: FALSE")
print("HARDWARE_CONNECTED: FALSE")
print("ACTIVE_SCALE: 0.0")
