import json
import numpy as np
import mujoco
from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path.cwd()
OUT = ROOT / "outputs/b407_mujoco/b407_12"
SCENE = ROOT / "outputs/b386_mujoco/b386_9_84/scene_v15_shifted_wall/scene_b388_1_gap50.xml"

EP37_STATE = np.array([
    -14.505494, -59.868134, 32.395603,
    97.978020, 16.351648, 50.212994
], dtype=float)

OBJECT_POS = np.array([0.2728, 0.1656, 0.053])
OBJECT_QUAT = np.array([1.0, 0.0, 0.0, 0.0])

def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)

def quat_mul(a, b):
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, a, b)
    return out

def axis_quat(axis, deg):
    q = np.zeros(4)
    mujoco.mju_axisAngle2Quat(
        q, np.asarray(axis, dtype=float), np.deg2rad(deg)
    )
    return q

def detect(renderer, geom_id):
    renderer.enable_segmentation_rendering()
    try:
        seg = np.asarray(renderer.render()).copy()
    finally:
        renderer.disable_segmentation_rendering()

    mask = seg[:, :, 0] == geom_id
    ys, xs = np.where(mask)

    if len(xs) == 0:
        return None

    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())

    return {
        "bbox": [x0, y0, x1, y1],
        "center": [float(xs.mean()), float(ys.mean())],
        "pixels": int(len(xs)),
        "coverage": float(len(xs) / (640 * 480)),
        "inside": bool(x0 >= 0 and y0 >= 0 and x1 < 640 and y1 < 480),
        "center_error": float(np.hypot(xs.mean()-320, ys.mean()-240))
    }

print("========== B407.12.39 FIXED START ==========")

require(SCENE.is_file(), "SCENE_MISSING")

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

names = (
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper"
)

jids = [
    mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)
    for n in names
]
aids = [
    mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
    for n in names
]

require(all(x >= 0 for x in jids + aids), "JOINT_ACTUATOR_MISSING")

qids = np.array([model.jnt_qposadr[j] for j in jids], dtype=int)

# 恢复 EP37 六关节状态
mujoco.mj_resetData(model, data)

data.qpos[qids[:5]] = np.deg2rad(EP37_STATE[:5])

# gripper: normalized 0-100 -> actuator control range
grip_lo, grip_hi = model.actuator_ctrlrange[aids[5]]
require(grip_hi > grip_lo, "INVALID_GRIPPER_RANGE")

grip_qpos = grip_lo + (
    EP37_STATE[5] / 100.0
) * (grip_hi - grip_lo)

data.qpos[qids[5]] = grip_qpos

# 恢复物体自由关节
obj_jid = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_JOINT, "b386_object_freejoint"
)
require(obj_jid >= 0, "OBJECT_FREEJOINT_MISSING")

obj_addr = int(model.jnt_qposadr[obj_jid])
data.qpos[obj_addr:obj_addr+3] = OBJECT_POS
data.qpos[obj_addr+3:obj_addr+7] = OBJECT_QUAT

mujoco.mj_forward(model, data)

require(data.ncon == 0, "EP37_INITIAL_COLLISION")

camera_id = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam"
)
geom_id = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_GEOM, "b386_object_geom"
)

require(camera_id >= 0, "WRIST_CAMERA_MISSING")
require(geom_id >= 0, "TARGET_GEOM_MISSING")

source_q = model.cam_quat[camera_id].copy()

model.vis.global_.offwidth = 640
model.vis.global_.offheight = 480

print("EPISODE: 37")
print("RESTORED_STATE:", EP37_STATE.tolist())
print("RESTORED_OBJECT:", OBJECT_POS.tolist())
print("GRIPPER_QPOS:", float(grip_qpos))
print("INITIAL_COLLISIONS:", data.ncon)
print("TARGET_GEOM_ID:", geom_id)

results = []

with mujoco.Renderer(model, height=480, width=640) as renderer:

    # 先验证原始相机能否看到目标
    renderer.update_scene(data, camera="wrist_cam")
    baseline = detect(renderer, geom_id)

    print("\n===== BASELINE VALIDATION =====")
    print("BASELINE:", baseline)

    require(
        baseline is not None and baseline["pixels"] >= 100,
        "BASELINE_TARGET_NOT_VISIBLE_STOP_SEARCH"
    )

    # 保存基线图
    renderer.disable_segmentation_rendering()
    renderer.update_scene(data, camera="wrist_cam")
    Image.fromarray(np.asarray(renderer.render()).copy()).save(
        OUT / "B407_12_39_BASELINE.png"
    )

    # 精细搜索
    print("\n===== FINE SEARCH =====")

    for yaw in range(24, 37):
        for pitch in range(14, 27):

            delta = quat_mul(
                axis_quat([0, 1, 0], yaw),
                axis_quat([1, 0, 0], pitch)
            )

            model.cam_quat[camera_id] = quat_mul(source_q, delta)
            mujoco.mj_forward(model, data)

            renderer.update_scene(data, camera="wrist_cam")
            r = detect(renderer, geom_id)

            if r is None or r["pixels"] < 100:
                continue

            r.update({
                "yaw_deg": yaw,
                "pitch_deg": pitch
            })

            results.append(r)

valid = [r for r in results if r["inside"]]
valid.sort(key=lambda r: (
    r["center_error"], -r["pixels"]
))

print("\nTOTAL_CANDIDATES: 169")
print("RENDERED_VALID:", len(results))
print("FULLY_VISIBLE:", len(valid))

for i, r in enumerate(valid[:15]):
    print(
        i,
        "YAW=", r["yaw_deg"],
        "PITCH=", r["pitch_deg"],
        "CENTER=", np.round(r["center"], 2).tolist(),
        "PIXELS=", r["pixels"],
        "ERROR=", round(r["center_error"], 2)
    )

require(len(valid) > 0, "NO_FULLY_VISIBLE_CANDIDATE")

best = valid[0]

model.cam_quat[camera_id] = quat_mul(
    source_q,
    quat_mul(
        axis_quat([0, 1, 0], best["yaw_deg"]),
        axis_quat([1, 0, 0], best["pitch_deg"])
    )
)

mujoco.mj_forward(model, data)

with mujoco.Renderer(model, height=480, width=640) as renderer:
    renderer.update_scene(data, camera="wrist_cam")
    rgb = np.asarray(renderer.render()).copy()

preview = Image.fromarray(rgb)
draw = ImageDraw.Draw(preview)

x0, y0, x1, y1 = best["bbox"]
draw.rectangle((x0, y0, x1, y1), outline="red", width=3)

preview_path = OUT / "B407_12_39_WRIST_BEST.png"
preview.save(preview_path)

report = {
    "stage": "B407.12.39",
    "episode": 37,
    "initial_state": EP37_STATE.tolist(),
    "object_position": OBJECT_POS.tolist(),
    "baseline": baseline,
    "total_candidates": 169,
    "valid_candidates": len(valid),
    "best_candidate": best,
    "top_candidates": valid[:15],
    "preview": str(preview_path),
    "xml_modified": False,
    "simulation_stepped": False,
    "hardware_connected": False,
    "torque_enabled": False,
    "status": "PASS"
}

report_path = OUT / "B407_12_39_REPORT.json"
report_path.write_text(
    json.dumps(report, indent=2, ensure_ascii=False)
)

print("\n===== FINAL =====")
print("BEST:", json.dumps(best, ensure_ascii=False))
print("PREVIEW:", preview_path)
print("REPORT:", report_path)
print("XML_MODIFIED: FALSE")
print("SIMULATION_STEPPED: FALSE")
print("HARDWARE_CONNECTED: FALSE")
print("TORQUE_ENABLE: FALSE")
print("========== B407.12.39 COMPLETE ==========")
