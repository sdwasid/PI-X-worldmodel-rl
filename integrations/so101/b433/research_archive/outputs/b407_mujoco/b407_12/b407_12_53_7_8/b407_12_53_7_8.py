from pathlib import Path
from scipy.spatial.transform import Rotation
import json
import hashlib

import cv2
import numpy as np
import mujoco

ROOT = Path.home() / "Projects/SO101-ACT-Residual-PPO"

SCENE = ROOT / (
    "outputs/b407_mujoco/b407_12/b407_12_53/"
    "scene_b407_12_53_2_bin2_left_candidate.xml"
)

LABELS = ROOT / (
    "outputs/b407_mujoco/b407_12/b407_12_53/"
    "B407_12_53_3_MULTIOBJECT_LABELS.json"
)

SOURCE_REPORT = ROOT / (
    "outputs/b407_mujoco/b407_12/b407_12_53_7_7/"
    "B407_12_53_7_7_REPORT.json"
)

REAL_DIR = ROOT / "outputs/b407_mujoco/b407_12/b407_12_41"

OUT = ROOT / "outputs/b407_mujoco/b407_12/b407_12_53_7_8"
OUT.mkdir(parents=True, exist_ok=True)

JOINTS = [
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper"
]

STATE = [
    -14.505494, -59.868134, 32.395603,
    97.978020, 16.351648, 50.212994
]

GRIPPER_QPOS = 0.7894891866084001

CAMERAS = {
    "front": "front_cam",
    "wrist": "wrist_cam"
}

OBJECTS = ["tissue", "bin1", "bin2", "gripper"]

print("========== B407.12.53.7.8 START ==========")

for p in [SCENE, LABELS, SOURCE_REPORT]:
    assert p.is_file(), f"MISSING:{p}"

labels = json.loads(LABELS.read_text())
source = json.loads(SOURCE_REPORT.read_text())

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

scene_hash = hashlib.sha256(SCENE.read_bytes()).hexdigest()

assert scene_hash == source["scene_sha256"], "SCENE_HASH_MISMATCH"

# Restore EP37
for name, value in zip(JOINTS, STATE):

    jid = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, name
    )

    assert jid >= 0

    addr = int(model.jnt_qposadr[jid])

    data.qpos[addr] = (
        GRIPPER_QPOS
        if name == "gripper"
        else np.deg2rad(value)
    )

oid = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_JOINT,
    "b386_object_freejoint"
)

assert oid >= 0

addr = int(model.jnt_qposadr[oid])

data.qpos[addr:addr+7] = [
    0.2728, 0.1656, 0.053, 1, 0, 0, 0
]

mujoco.mj_forward(model, data)

assert data.ncon == 0

# Geometry groups
def body_under(body_id, ancestor_id):

    current = body_id

    while current != 0:

        if current == ancestor_id:
            return True

        current = int(model.body_parentid[current])

    return False

gripper_bid = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_BODY, "gripper"
)

groups = {
    "tissue": [],
    "bin1": [],
    "bin2": [],
    "gripper": []
}

for gid in range(model.ngeom):

    name = mujoco.mj_id2name(
        model, mujoco.mjtObj.mjOBJ_GEOM, gid
    ) or ""

    bid = int(model.geom_bodyid[gid])

    if name == "b386_object_geom":
        groups["tissue"].append(gid)

    elif name.startswith("b386_visual_bin1_"):
        groups["bin1"].append(gid)

    elif name.startswith("b386_visual_bin2_"):
        groups["bin2"].append(gid)

    elif body_under(bid, gripper_bid):
        groups["gripper"].append(gid)

# Candidate sets
selections = {}

for camera in CAMERAS:

    result = source["results"][camera]

    selections[camera] = [
        ("BALANCED", result["balanced_top10"][0])
    ]

    for obj in OBJECTS:

        selections[camera].append(
            (
                "BEST_" + obj.upper(),
                result["object_best_top5"][obj][0]
            )
        )

# Real image paths
image_paths = {
    "front": REAL_DIR / "B407_12_41_EP37_FRAME000_front.png",
    "wrist": REAL_DIR / "B407_12_41_EP37_FRAME000_wrist.png"
}

output_report = {
    "stage": "B407.12.53.7.8",
    "scene_sha256": scene_hash,
    "results": {},
    "safety": {
        "xml_modified": False,
        "simulation_stepped": False,
        "hardware_connected": False,
        "torque_enabled": False,
        "action_executed": False,
        "active_scale": 0.0
    }
}

def bbox(mask):

    ys, xs = np.where(mask)

    if len(xs) == 0:
        return None

    return [
        int(xs.min()),
        int(ys.min()),
        int(xs.max()) + 1,
        int(ys.max()) + 1
    ]

def draw_box(img, box, color, text):

    if box is None:
        return

    x1, y1, x2, y2 = box

    cv2.rectangle(
        img,
        (x1, y1),
        (x2-1, y2-1),
        color,
        2
    )

    cv2.putText(
        img,
        text,
        (x1, max(18, y1-5)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        color,
        1,
        cv2.LINE_AA
    )

with mujoco.Renderer(
    model, height=480, width=640
) as renderer:

    renderer.enable_segmentation_rendering()

    try:

        for camera in CAMERAS:

            print("\n========== CAMERA:", camera, "==========")

            real = cv2.imread(str(image_paths[camera]))

            assert real is not None, f"REAL_IMAGE_MISSING:{camera}"
            assert real.shape[:2] == (480, 640)

            cid = mujoco.mj_name2id(
                model,
                mujoco.mjtObj.mjOBJ_CAMERA,
                CAMERAS[camera]
            )

            assert cid >= 0

            base_quat = model.cam_quat[cid].copy()

            base_xyzw = [
                base_quat[1],
                base_quat[2],
                base_quat[3],
                base_quat[0]
            ]

            output_report["results"][camera] = {}

            for title, candidate in selections[camera]:

                delta = Rotation.from_euler(
                    "xyz",
                    [
                        candidate["pitch"],
                        candidate["yaw"],
                        candidate["roll"]
                    ],
                    degrees=True
                )

                rotation = (
                    Rotation.from_quat(base_xyzw) * delta
                )

                q = rotation.as_quat()

                model.cam_quat[cid] = [
                    q[3], q[0], q[1], q[2]
                ]

                model.cam_fovy[cid] = candidate["fovy"]

                mujoco.mj_forward(model, data)

                renderer.update_scene(
                    data, camera=CAMERAS[camera]
                )

                seg = np.asarray(renderer.render()).copy()

                assert seg.shape == (480, 640, 2)

                overlay = real.copy()

                metrics = {}

                # Draw real boxes first.
                for obj in OBJECTS:

                    annotation = labels[
                        "annotations"
                    ][camera][obj]

                    real_box = (
                        annotation["bbox_xyxy"]
                        if annotation["visible"]
                        else None
                    )

                    draw_box(
                        overlay,
                        real_box,
                        (0, 255, 0),
                        "REAL_" + obj
                    )

                # Draw simulated boxes.
                for obj in OBJECTS:

                    mask = np.isin(
                        seg[:, :, 0],
                        groups[obj]
                    )

                    sim_box = bbox(mask)

                    real_box = labels[
                        "annotations"
                    ][camera][obj]["bbox_xyxy"]

                    if not labels[
                        "annotations"
                    ][camera][obj]["visible"]:
                        real_box = None

                    draw_box(
                        overlay,
                        sim_box,
                        (0, 0, 255),
                        "SIM_" + obj
                    )

                    metrics[obj] = {
                        "real_bbox": real_box,
                        "sim_bbox": sim_box,
                        "pixels": int(mask.sum()),
                        "iou": candidate["metrics"][obj]["iou"],
                        "center_error": candidate["metrics"][obj]["center_error"]
                    }

                header = (
                    f"{camera} {title} "
                    f"P:{candidate['pitch']} "
                    f"Y:{candidate['yaw']} "
                    f"R:{candidate['roll']} "
                    f"F:{candidate['fovy']}"
                )

                cv2.putText(
                    overlay,
                    header[:95],
                    (8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.43,
                    (255, 255, 0),
                    1,
                    cv2.LINE_AA
                )

                filename = (
                    f"{camera}_{title}_OVERLAY.png"
                )

                path = OUT / filename

                assert cv2.imwrite(
                    str(path), overlay
                )

                output_report["results"][camera][title] = {
                    "parameters": {
                        "pitch": candidate["pitch"],
                        "yaw": candidate["yaw"],
                        "roll": candidate["roll"],
                        "fovy": candidate["fovy"]
                    },
                    "metrics": metrics,
                    "overlay": str(path)
                }

                print("\n", title)

                print(
                    "PARAMETERS:",
                    candidate["pitch"],
                    candidate["yaw"],
                    candidate["roll"],
                    candidate["fovy"]
                )

                for obj in OBJECTS:

                    m = metrics[obj]

                    print(
                        obj,
                        "IOU:", round(m["iou"], 5),
                        "ERROR:", round(m["center_error"], 2),
                        "SIM_BBOX:", m["sim_bbox"],
                        "REAL_BBOX:", m["real_bbox"]
                    )

                print("OVERLAY:", path)

    finally:
        renderer.disable_segmentation_rendering()

report_path = OUT / "B407_12_53_7_8_REPORT.json"

report_path.write_text(
    json.dumps(output_report, indent=2),
    encoding="utf-8"
)

print("\n========== FINAL ==========")
print("CAMERAS:", len(CAMERAS))
print("OVERLAY_COUNT:", 10)
print("REPORT:", report_path)
print("OVERLAY_DIRECTORY:", OUT)
print("SOURCE_XML_MODIFIED: FALSE")
print("SIMULATION_STEPPED: FALSE")
print("HARDWARE_CONNECTED: FALSE")
print("TORQUE_ENABLE: FALSE")
print("ACTION_EXECUTED: FALSE")
print("ACTIVE_SCALE: 0.0")
print("========== B407.12.53.7.8 COMPLETE ==========")
