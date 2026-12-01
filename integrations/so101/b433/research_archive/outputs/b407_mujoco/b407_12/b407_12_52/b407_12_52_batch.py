from pathlib import Path
from itertools import product
import hashlib
import json
import csv
import math

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path.home() / "Projects/SO101-ACT-Residual-PPO"

OUT = ROOT / "outputs/b407_mujoco/b407_12/b407_12_52"
OUT.mkdir(parents=True, exist_ok=True)

SCENE = ROOT / (
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/scene_b388_1_gap50.xml"
)

LABELS = ROOT / (
    "outputs/b407_mujoco/b407_12/b407_12_50/"
    "B407_12_50_REAL_LABELS.json"
)

assert SCENE.is_file(), "SCENE_MISSING"
assert LABELS.is_file(), "LABELS_MISSING"

xml_hash_before = hashlib.sha256(
    SCENE.read_bytes()
).hexdigest()

label_data = json.loads(
    LABELS.read_text(encoding="utf-8")
)

assert label_data["episode"] == 37
assert label_data["frame"] == 0

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

mujoco.mj_resetData(model, data)

STATE = [
    -14.505494,
    -59.868134,
    32.395603,
    97.978020,
    16.351648,
    50.212994,
]

JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

for name, value in zip(JOINTS, STATE):

    jid = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        name
    )

    assert jid >= 0, f"JOINT_MISSING:{name}"

    addr = int(model.jnt_qposadr[jid])

    data.qpos[addr] = (
        0.7894891866084001
        if name == "gripper"
        else math.radians(value)
    )

jid = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_JOINT,
    "b386_object_freejoint"
)

assert jid >= 0

addr = int(model.jnt_qposadr[jid])

data.qpos[addr:addr+7] = [
    0.2728,
    0.1656,
    0.053,
    1, 0, 0, 0
]

mujoco.mj_forward(model, data)

gid = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom"
)

assert gid >= 0

target_world = data.geom_xpos[gid].copy()

W, H = 640, 480

def normalize(v):
    v = np.asarray(v, dtype=float)
    return v / max(np.linalg.norm(v), 1e-12)

def bbox_from_mask(mask):
    ys, xs = np.where(mask)

    if len(xs) == 0:
        return None

    return [
        int(xs.min()),
        int(ys.min()),
        int(xs.max()),
        int(ys.max())
    ]

def bbox_iou(a, b):
    if a is None or b is None:
        return 0.0

    x0 = max(a[0], b[0])
    y0 = max(a[1], b[1])
    x1 = min(a[2], b[2])
    y1 = min(a[3], b[3])

    iw = max(0, x1-x0+1)
    ih = max(0, y1-y0+1)

    inter = iw * ih

    area_a = (
        (a[2]-a[0]+1) *
        (a[3]-a[1]+1)
    )

    area_b = (
        (b[2]-b[0]+1) *
        (b[3]-b[1]+1)
    )

    return float(
        inter / max(1, area_a+area_b-inter)
    )

def bbox_center(box):
    return np.array([
        (box[0]+box[2])/2,
        (box[1]+box[3])/2
    ], dtype=float)

def minimal_rotation(a, b):
    a = normalize(a)
    b = normalize(b)

    cross = np.cross(a, b)
    dot = float(np.clip(np.dot(a, b), -1, 1))

    if np.linalg.norm(cross) < 1e-10:
        if dot > 0:
            return Rotation.identity()

        axis = normalize(
            np.cross(
                a,
                [1, 0, 0]
                if abs(a[0]) < 0.9
                else [0, 1, 0]
            )
        )

        return Rotation.from_rotvec(
            axis * math.pi
        )

    axis = normalize(cross)
    angle = math.atan2(
        np.linalg.norm(cross),
        dot
    )

    return Rotation.from_rotvec(
        axis * angle
    )

def ray_from_pixel(u, v, fovy):
    fy = H / (
        2 * math.tan(math.radians(fovy)/2)
    )

    return normalize([
        (u-W/2)/fy,
        -(v-H/2)/fy,
        -1
    ])

def score_metrics(real_box, sim_box, pixels):
    if sim_box is None:
        return {
            "iou": 0.0,
            "center_error_px": None,
            "size_error": None,
            "score": -1e9,
            "visible_pixels": 0,
            "sim_bbox": None,
        }

    iou = bbox_iou(real_box, sim_box)

    center_error = float(np.linalg.norm(
        bbox_center(real_box) -
        bbox_center(sim_box)
    ))

    real_size = np.array([
        real_box[2]-real_box[0]+1,
        real_box[3]-real_box[1]+1
    ], dtype=float)

    sim_size = np.array([
        sim_box[2]-sim_box[0]+1,
        sim_box[3]-sim_box[1]+1
    ], dtype=float)

    size_error = float(np.mean(
        np.abs(np.log(
            np.maximum(sim_size, 1) /
            np.maximum(real_size, 1)
        ))
    ))

    # IoU 优先，中心误差次之
    score = (
        100*iou
        - 0.15*center_error
        - 5*size_error
    )

    return {
        "iou": float(iou),
        "center_error_px": center_error,
        "size_error": size_error,
        "score": float(score),
        "visible_pixels": int(pixels),
        "sim_bbox": sim_box,
    }

def render_seg(renderer, camera):
    renderer.enable_segmentation_rendering()

    try:
        renderer.update_scene(
            data,
            camera=camera
        )

        seg = np.asarray(
            renderer.render()
        ).copy()

    finally:
        renderer.disable_segmentation_rendering()

    mask = seg[:, :, 0] == gid

    return (
        bbox_from_mask(mask),
        int(mask.sum())
    )

def render_rgb(renderer, camera):
    renderer.update_scene(data, camera=camera)

    return np.asarray(
        renderer.render()
    ).copy()

def draw_overlay(real_image, real_box, sim_box, title):
    img = real_image.copy()

    cv2.rectangle(
        img,
        (real_box[0], real_box[1]),
        (real_box[2], real_box[3]),
        (0, 255, 0),
        2
    )

    if sim_box is not None:
        cv2.rectangle(
            img,
            (sim_box[0], sim_box[1]),
            (sim_box[2], sim_box[3]),
            (0, 0, 255),
            2
        )

    cv2.putText(
        img,
        title,
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    return img

print("========== B407.12.52 START ==========")
print("TARGET_WORLD:", target_world.tolist())
print("INITIAL_COLLISIONS:", data.ncon)
print("XML_HASH:", xml_hash_before)

report = {
    "stage": "B407.12.52",
    "episode": 37,
    "frame": 0,
    "target_world": target_world.tolist(),
    "scene_sha256_before": xml_hash_before,
    "cameras": {},
    "limitations": [
        "Only EP37 frame 0 has manual ground-truth boxes",
        "2D box alignment does not uniquely identify camera extrinsics",
        "Camera translation is held fixed",
        "Real and simulated object identities must match",
        "No candidate is approved for deployment"
    ],
}

all_rows = []

with mujoco.Renderer(
    model,
    height=H,
    width=W
) as renderer:

    for camera, key in [
        ("front_cam", "front"),
        ("wrist_cam", "wrist")
    ]:

        print("\n===== CAMERA:", camera, "=====")

        annotation = label_data["annotations"][key]

        assert annotation["image_size"] == [W, H]

        real_box = annotation["bbox_xyxy"]
        real_center = bbox_center(real_box)

        real_image = cv2.imread(
            annotation["image"]
        )

        assert real_image is not None
        assert real_image.shape[:2] == (H, W)

        cid = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_CAMERA,
            camera
        )

        assert cid >= 0

        original_quat = model.cam_quat[cid].copy()
        original_fovy = float(model.cam_fovy[cid])

        original_world_R = Rotation.from_matrix(
            data.cam_xmat[cid].reshape(3,3)
        )

        camera_pos = data.cam_xpos[cid].copy()

        bid = int(model.cam_bodyid[cid])

        parent_world_R = Rotation.from_matrix(
            data.xmat[bid].reshape(3,3)
        )

        target_direction = normalize(
            target_world - camera_pos
        )

        base_box, base_pixels = render_seg(
            renderer, camera
        )

        baseline = score_metrics(
            real_box,
            base_box,
            base_pixels
        )

        baseline_rgb = render_rgb(
            renderer, camera
        )

        best = None

        # 3×3 目标中心偏移 × 3 roll × 3 FOV
        pixel_offsets = [
            (-40, -30), (-40, 0), (-40, 30),
            (0, -30), (0, 0), (0, 30),
            (40, -30), (40, 0), (40, 30),
        ]

        rolls = [-15, 0, 15]
        fov_deltas = [-6, 0, 6]

        for (du, dv), roll, dfov in product(
            pixel_offsets,
            rolls,
            fov_deltas
        ):

            fovy = original_fovy + dfov

            desired_ray_local = ray_from_pixel(
                real_center[0] + du,
                real_center[1] + dv,
                fovy
            )

            current_ray_world = (
                original_world_R.apply(
                    desired_ray_local
                )
            )

            correction = minimal_rotation(
                current_ray_world,
                target_direction
            )

            aligned_world_R = (
                correction * original_world_R
            )

            roll_rotation = Rotation.from_rotvec(
                target_direction *
                math.radians(roll)
            )

            candidate_world_R = (
                roll_rotation * aligned_world_R
            )

            candidate_local_R = (
                parent_world_R.inv() *
                candidate_world_R
            )

            # scipy: xyzw; MuJoCo: wxyz
            q_xyzw = candidate_local_R.as_quat()

            q_wxyz = np.array([
                q_xyzw[3],
                q_xyzw[0],
                q_xyzw[1],
                q_xyzw[2]
            ])

            model.cam_quat[cid] = q_wxyz
            model.cam_fovy[cid] = fovy

            mujoco.mj_forward(model, data)

            sim_box, pixels = render_seg(
                renderer,
                camera
            )

            metrics = score_metrics(
                real_box,
                sim_box,
                pixels
            )

            row = {
                "camera": camera,
                "offset_u": du,
                "offset_v": dv,
                "roll_deg": roll,
                "fov_delta": dfov,
                "fovy": fovy,
                "quaternion_wxyz": q_wxyz.tolist(),
                **metrics
            }

            all_rows.append(row)

            if (
                sim_box is not None
                and (
                    best is None
                    or row["score"] > best["score"]
                )
            ):
                best = row.copy()

        # 只有真正提升 IoU 才作为候选
        accept_candidate = (
            best is not None
            and best["iou"] > baseline["iou"]
            and best["score"] > baseline["score"]
        )

        if accept_candidate:
            selected = best
        else:
            selected = {
                "camera": camera,
                "offset_u": 0,
                "offset_v": 0,
                "roll_deg": 0,
                "fov_delta": 0,
                "fovy": original_fovy,
                "quaternion_wxyz": original_quat.tolist(),
                **baseline
            }

        model.cam_quat[cid] = np.asarray(
            selected["quaternion_wxyz"]
        )

        model.cam_fovy[cid] = selected["fovy"]

        mujoco.mj_forward(model, data)

        selected_box, selected_pixels = render_seg(
            renderer, camera
        )

        selected_rgb = render_rgb(
            renderer, camera
        )

        selected_metrics = score_metrics(
            real_box,
            selected_box,
            selected_pixels
        )

        # 必须验证重新渲染与记录一致
        assert abs(
            selected_metrics["iou"] -
            selected["iou"]
        ) < 1e-8

        overlay = np.concatenate([
            draw_overlay(
                real_image,
                real_box,
                baseline["sim_bbox"],
                f"BASE IoU={baseline['iou']:.3f}"
            ),
            draw_overlay(
                real_image,
                real_box,
                selected_metrics["sim_bbox"],
                f"SELECTED IoU={selected_metrics['iou']:.3f}"
            )
        ], axis=1)

        overlay_path = OUT / (
            f"B407_12_52_{camera}_OVERLAY.png"
        )

        assert cv2.imwrite(
            str(overlay_path),
            overlay
        )

        rgb_compare = np.concatenate([
            cv2.cvtColor(
                baseline_rgb,
                cv2.COLOR_RGB2BGR
            ),
            cv2.cvtColor(
                selected_rgb,
                cv2.COLOR_RGB2BGR
            )
        ], axis=1)

        rgb_path = OUT / (
            f"B407_12_52_{camera}_SIM_RGB.png"
        )

        assert cv2.imwrite(
            str(rgb_path),
            rgb_compare
        )

        report["cameras"][camera] = {
            "real_bbox": real_box,
            "baseline": baseline,
            "best_candidate": best,
            "selected": selected,
            "candidate_selected": bool(accept_candidate),
            "overlay_image": str(overlay_path),
            "sim_rgb_image": str(rgb_path)
        }

        print("REAL_BBOX:", real_box)
        print("BASE_IOU:", round(baseline["iou"], 5))
        print(
            "BASE_CENTER_ERROR:",
            baseline["center_error_px"]
        )
        print("CANDIDATE_SELECTED:", accept_candidate)
        print("SELECTED_IOU:", round(
            selected_metrics["iou"], 5
        ))
        print(
            "SELECTED_CENTER_ERROR:",
            selected_metrics["center_error_px"]
        )
        print("SELECTED_FOVY:", selected["fovy"])
        print("SELECTED_ROLL:", selected["roll_deg"])

        # 恢复原始配置
        model.cam_quat[cid] = original_quat
        model.cam_fovy[cid] = original_fovy

        mujoco.mj_forward(model, data)

csv_path = OUT / "B407_12_52_CANDIDATES.csv"

fields = [
    "camera",
    "offset_u",
    "offset_v",
    "roll_deg",
    "fov_delta",
    "fovy",
    "iou",
    "center_error_px",
    "size_error",
    "score",
    "visible_pixels"
]

with csv_path.open(
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=fields
    )

    writer.writeheader()

    for row in all_rows:
        writer.writerow({
            k: row.get(k)
            for k in fields
        })

xml_hash_after = hashlib.sha256(
    SCENE.read_bytes()
).hexdigest()

assert xml_hash_before == xml_hash_after, (
    "ORIGINAL_XML_CHANGED"
)

report["scene_sha256_after"] = xml_hash_after
report["candidate_count"] = len(all_rows)

report_path = OUT / "B407_12_52_REPORT.json"

report_path.write_text(
    json.dumps(
        report,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

print("\n========== FINAL ==========")
print("TOTAL_CANDIDATES:", len(all_rows))

for camera in ["front_cam", "wrist_cam"]:
    r = report["cameras"][camera]

    print(
        camera,
        "BASE_IOU=", round(r["baseline"]["iou"], 5),
        "SELECTED_IOU=", round(r["selected"]["iou"], 5),
        "CENTER_ERROR=",
        r["selected"]["center_error_px"],
        "CANDIDATE_SELECTED=",
        r["candidate_selected"]
    )

print("REPORT:", report_path)
print("CSV:", csv_path)
print("XML_MODIFIED: FALSE")
print("SIMULATION_STEPPED: FALSE")
print("HARDWARE_CONNECTED: FALSE")
print("TORQUE_ENABLE: FALSE")
print("ACTION_EXECUTED: FALSE")
print("ACTIVE_SCALE: 0.0")
print("========== B407.12.52 COMPLETE ==========")
