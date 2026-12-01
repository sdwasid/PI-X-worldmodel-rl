from pathlib import Path
from itertools import product
import csv
import hashlib
import json
import math

import cv2
import mujoco
import numpy as np

ROOT = Path.home() / "Projects/SO101-ACT-Residual-PPO"

OUT = ROOT / "outputs/b407_mujoco/b407_12/b407_12_49"
OUT.mkdir(parents=True, exist_ok=True)

SCENE = ROOT / (
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/scene_b388_1_gap50.xml"
)

IMG_DIR = ROOT / "outputs/b407_mujoco/b407_12/b407_12_41"

REAL = {
    "front_cam": IMG_DIR / "B407_12_41_EP37_FRAME000_front.png",
    "wrist_cam": IMG_DIR / "B407_12_41_EP37_FRAME000_wrist.png",
}

STATE = np.array([
    -14.505494,
    -59.868134,
    32.395603,
    97.978020,
    16.351648,
    50.212994,
], dtype=float)

JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

OBJECT = np.array([
    0.2728, 0.1656, 0.053,
    1.0, 0.0, 0.0, 0.0,
])

# 有界搜索：只调整相机姿态和 FOV，不移动机器人或物体
SEARCH = {
    "front_cam": {
        "yaw": [-10, -5, 0, 5, 10],
        "pitch": [-10, -5, 0, 5, 10],
        "fov_delta": [-6, 0, 6],
        "min_pixels": 100,
    },
    "wrist_cam": {
        "yaw": [-30, -15, 0, 15, 30],
        "pitch": [-24, -12, 0, 12, 24],
        "fov_delta": [-8, 0, 8],
        "min_pixels": 500,
    },
}

H, W = 240, 320

print("========== B407.12.49 START ==========")

assert SCENE.is_file(), "SCENE_MISSING"

for name, path in REAL.items():
    assert path.is_file(), f"REAL_IMAGE_MISSING:{name}"

scene_hash_before = hashlib.sha256(
    SCENE.read_bytes()
).hexdigest()

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

mujoco.mj_resetData(model, data)

for name, value in zip(JOINTS, STATE):
    jid = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, name
    )
    assert jid >= 0, f"JOINT_MISSING:{name}"

    addr = int(model.jnt_qposadr[jid])
    data.qpos[addr] = (
        0.7894891866084001
        if name == "gripper"
        else np.deg2rad(value)
    )

object_jid = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_JOINT,
    "b386_object_freejoint",
)
assert object_jid >= 0

object_addr = int(model.jnt_qposadr[object_jid])
data.qpos[object_addr:object_addr + 7] = OBJECT

mujoco.mj_forward(model, data)

gid = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_GEOM,
    "b386_object_geom",
)
assert gid >= 0

print("MUJOCO_INITIALIZATION: PASS")
print("INITIAL_COLLISIONS:", data.ncon)

def axis_quat(axis, degrees):
    angle = math.radians(degrees) / 2
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    return np.array([
        math.cos(angle),
        *(axis * math.sin(angle)),
    ])

def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b

    return np.array([
        w1*w2-x1*x2-y1*y2-z1*z2,
        w1*x2+x1*w2+y1*z2-z1*y2,
        w1*y2-x1*z2+y1*w2+z1*x2,
        w1*z2+x1*y2-y1*x2+z1*w2,
    ])

def rotate_local(base, yaw, pitch):
    # 相机局部坐标旋转：Z yaw、X pitch
    qy = axis_quat([0, 0, 1], yaw)
    qp = axis_quat([1, 0, 0], pitch)

    q = quat_mul(quat_mul(base, qy), qp)
    return q / np.linalg.norm(q)

def load_rgb(path):
    bgr = cv2.imread(str(path))
    assert bgr is not None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return cv2.resize(rgb, (W, H))

def image_metrics(real, sim):
    a = real.astype(np.float32)
    b = sim.astype(np.float32)

    mae = float(np.mean(np.abs(a-b)))
    rmse = float(np.sqrt(np.mean((a-b)**2)))

    ga = cv2.cvtColor(real, cv2.COLOR_RGB2GRAY)
    gb = cv2.cvtColor(sim, cv2.COLOR_RGB2GRAY)

    ea = cv2.Canny(ga, 60, 140)
    eb = cv2.Canny(gb, 60, 140)

    edge_density_real = float(np.mean(ea > 0))
    edge_density_sim = float(np.mean(eb > 0))

    return {
        "mae": mae,
        "rmse": rmse,
        "gray_mean_diff": float(
            abs(ga.mean() - gb.mean())
        ),
        "gray_std_diff": float(
            abs(ga.std() - gb.std())
        ),
        "edge_density_diff": abs(
            edge_density_real-edge_density_sim
        ),
    }

def segment_target(renderer, camera):
    renderer.enable_segmentation_rendering()
    try:
        renderer.update_scene(data, camera=camera)
        seg = np.asarray(renderer.render()).copy()
    finally:
        renderer.disable_segmentation_rendering()

    mask = seg[:, :, 0] == gid
    ys, xs = np.where(mask)

    if len(xs) == 0:
        return {
            "pixels": 0,
            "bbox": None,
            "center": None,
            "border_touch": True,
        }

    return {
        "pixels": int(len(xs)),
        "bbox": [
            int(xs.min()), int(ys.min()),
            int(xs.max()), int(ys.max()),
        ],
        "center": [
            float(xs.mean()),
            float(ys.mean()),
        ],
        "border_touch": bool(
            xs.min() == 0 or
            ys.min() == 0 or
            xs.max() == W-1 or
            ys.max() == H-1
        ),
    }

def evaluate(renderer, camera, real):
    renderer.update_scene(data, camera=camera)
    sim = np.asarray(renderer.render()).copy()

    metrics = image_metrics(real, sim)
    target = segment_target(renderer, camera)

    return sim, metrics, target

records = []
report = {
    "stage": "B407.12.49",
    "scene": str(SCENE),
    "scene_sha256_before": scene_hash_before,
    "episode": 37,
    "frame": 0,
    "search": SEARCH,
    "cameras": {},
    "safety": {
        "active_scale": 0.0,
        "simulation_stepped": False,
        "hardware_connected": False,
        "torque_enabled": False,
        "action_executed": False,
        "original_xml_modified": False,
    },
}

with mujoco.Renderer(
    model, height=H, width=W
) as renderer:

    for camera in ["front_cam", "wrist_cam"]:

        print("\n===== CAMERA:", camera, "=====")

        cid = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_CAMERA, camera
        )
        assert cid >= 0

        original_quat = model.cam_quat[cid].copy()
        original_fov = float(model.cam_fovy[cid])

        real = load_rgb(REAL[camera])
        settings = SEARCH[camera]

        candidates = []

        grid = list(product(
            settings["yaw"],
            settings["pitch"],
            settings["fov_delta"],
        ))

        print("CANDIDATES:", len(grid))

        for yaw, pitch, fov_delta in grid:

            model.cam_quat[cid] = rotate_local(
                original_quat, yaw, pitch
            )
            model.cam_fovy[cid] = (
                original_fov + fov_delta
            )

            # 更新运动学，不执行物理步进
            mujoco.mj_forward(model, data)

            sim, metrics, target = evaluate(
                renderer, camera, real
            )

            valid = (
                target["pixels"] >= settings["min_pixels"]
                and not target["border_touch"]
            )

            # 图像相似度只是候选排名依据，
            # 不是已完成真实相机外参标定的证据。
            score = (
                metrics["mae"]
                + 0.15 * metrics["gray_mean_diff"]
                + 0.15 * metrics["gray_std_diff"]
                + 50.0 * metrics["edge_density_diff"]
            )

            item = {
                "camera": camera,
                "yaw": yaw,
                "pitch": pitch,
                "fov_delta": fov_delta,
                "fovy": float(model.cam_fovy[cid]),
                "quaternion": model.cam_quat[cid].tolist(),
                "valid": bool(valid),
                "score": float(score),
                "target": target,
                **metrics,
            }

            candidates.append(item)
            records.append(item)

        # 恢复原始相机参数，单独计算基线
        model.cam_quat[cid] = original_quat
        model.cam_fovy[cid] = original_fov
        mujoco.mj_forward(model, data)

        base_image, base_metrics, base_target = evaluate(
            renderer, camera, real
        )

        valid_candidates = [
            x for x in candidates if x["valid"]
        ]

        valid_candidates.sort(key=lambda x: x["score"])

        baseline_score = (
            base_metrics["mae"]
            + 0.15 * base_metrics["gray_mean_diff"]
            + 0.15 * base_metrics["gray_std_diff"]
            + 50.0 * base_metrics["edge_density_diff"]
        )

        best = (
            valid_candidates[0]
            if valid_candidates
            else None
        )

        # 只有候选得分严格优于基线才推荐
        improved = (
            best is not None
            and best["score"] < baseline_score
        )

        selected = best if improved else None

        print("BASELINE_MAE:", round(
            base_metrics["mae"], 4
        ))
        print("BASELINE_SCORE:", round(
            baseline_score, 4
        ))
        print("VALID_CANDIDATES:", len(valid_candidates))

        if selected is not None:
            print("BEST_YAW:", selected["yaw"])
            print("BEST_PITCH:", selected["pitch"])
            print("BEST_FOVY:", selected["fovy"])
            print("BEST_MAE:", round(
                selected["mae"], 4
            ))
            print("BEST_SCORE:", round(
                selected["score"], 4
            ))

            model.cam_quat[cid] = np.asarray(
                selected["quaternion"]
            )
            model.cam_fovy[cid] = selected["fovy"]
            mujoco.mj_forward(model, data)

            best_image, _, best_target = evaluate(
                renderer, camera, real
            )
        else:
            print("NO_VALID_IMPROVEMENT")
            best_image = base_image.copy()
            best_target = base_target

        # 保存原始 / 基线 / 候选对比图
        comparison = np.concatenate([
            real,
            base_image,
            best_image,
        ], axis=1)

        output_image = OUT / (
            f"B407_12_49_{camera}_COMPARISON.png"
        )

        cv2.imwrite(
            str(output_image),
            cv2.cvtColor(
                comparison, cv2.COLOR_RGB2BGR
            ),
        )

        report["cameras"][camera] = {
            "baseline": {
                "metrics": base_metrics,
                "score": baseline_score,
                "target": base_target,
                "quaternion": original_quat.tolist(),
                "fovy": original_fov,
            },
            "valid_candidates": len(valid_candidates),
            "best_candidate": best,
            "selected_candidate": selected,
            "selected_target": best_target,
            "top5": valid_candidates[:5],
            "comparison_image": str(output_image),
        }

        # 每台相机完成后恢复原始参数
        model.cam_quat[cid] = original_quat
        model.cam_fovy[cid] = original_fov
        mujoco.mj_forward(model, data)

# CSV
csv_path = OUT / "B407_12_49_RESULTS.csv"

fields = [
    "camera", "yaw", "pitch", "fov_delta",
    "fovy", "valid", "score",
    "mae", "rmse", "gray_mean_diff",
    "gray_std_diff", "edge_density_diff",
]

with csv_path.open(
    "w", newline="", encoding="utf-8"
) as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()

    for row in records:
        writer.writerow({
            key: row[key] for key in fields
        })

scene_hash_after = hashlib.sha256(
    SCENE.read_bytes()
).hexdigest()

assert scene_hash_before == scene_hash_after, (
    "XML_HASH_CHANGED"
)

report["scene_sha256_after"] = scene_hash_after
report["candidate_count"] = len(records)

report_path = OUT / "B407_12_49_REPORT.json"

report_path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8",
)

print("\n========== FINAL ==========")
print("TOTAL_CANDIDATES:", len(records))

for camera in ["front_cam", "wrist_cam"]:
    r = report["cameras"][camera]
    print("\nCAMERA:", camera)
    print(
        "BASELINE_MAE:",
        round(r["baseline"]["metrics"]["mae"], 4)
    )

    best = r["selected_candidate"]

    if best is None:
        print("SELECTED: BASELINE")
    else:
        print("SELECTED: CANDIDATE")
        print(
            "YAW:", best["yaw"],
            "PITCH:", best["pitch"],
            "FOVY:", best["fovy"]
        )
        print("CANDIDATE_MAE:", round(best["mae"], 4))

print("\nJSON:", report_path)
print("CSV:", csv_path)
print("XML_MODIFIED: FALSE")
print("SIMULATION_STEPPED: FALSE")
print("HARDWARE_CONNECTED: FALSE")
print("TORQUE_ENABLE: FALSE")
print("ACTION_EXECUTED: FALSE")
print("ACTIVE_SCALE: 0.0")
print("========== B407.12.49 COMPLETE ==========")
