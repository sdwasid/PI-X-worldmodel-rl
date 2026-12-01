import os
import json
from pathlib import Path

import mujoco
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

assert os.environ.get("ACTIVE_SCALE") == "0.0"

SCENE = (
    Path.home()
    / "mujoco_menagerie/robotstudio_so101"
    / "scene_b386_act70_visual_v9.xml"
)

PARQUET = (
    Path.home()
    / ".cache/huggingface/lerobot/local"
    / "so101_pick_place_left_to_right_final75"
    / "data/chunk-000/file-000.parquet"
)

OUT = Path("outputs/b386_mujoco/b386_9_47")
OUT.mkdir(parents=True, exist_ok=True)

assert SCENE.exists(), SCENE
assert PARQUET.exists(), PARQUET

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)

cid = mujoco.mj_name2id(
    m, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam"
)

oid = mujoco.mj_name2id(
    m, mujoco.mjtObj.mjOBJ_GEOM, "b386_object_geom"
)

fixed_body = mujoco.mj_name2id(
    m, mujoco.mjtObj.mjOBJ_BODY, "gripper"
)

moving_body = mujoco.mj_name2id(
    m, mujoco.mjtObj.mjOBJ_BODY,
    "moving_jaw_so101_v1"
)

assert min(cid, oid, fixed_body, moving_body) >= 0

# Only visual geometry belonging to the two jaws.
fixed_ids = [
    i for i in range(m.ngeom)
    if m.geom_bodyid[i] == fixed_body
    and m.geom_group[i] == 2
]

moving_ids = [
    i for i in range(m.ngeom)
    if m.geom_bodyid[i] == moving_body
    and m.geom_group[i] == 2
]

assert fixed_ids and moving_ids

print("========== B386.9.47 START ==========")
print("BASE_SCENE: V9")
print("OBJECT_ID:", oid)
print("FIXED_VISUAL_IDS:", fixed_ids)
print("MOVING_VISUAL_IDS:", moving_ids)

joint_names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

qaddrs = []

for name in joint_names:
    jid = mujoco.mj_name2id(
        m, mujoco.mjtObj.mjOBJ_JOINT, name
    )
    assert jid >= 0
    qaddrs.append(int(m.jnt_qposadr[jid]))

aid = mujoco.mj_name2id(
    m, mujoco.mjtObj.mjOBJ_ACTUATOR, "gripper"
)
assert aid >= 0

low, high = m.actuator_ctrlrange[aid]

table = pq.read_table(
    PARQUET,
    columns=[
        "episode_index",
        "frame_index",
        "observation.state",
    ],
)

episodes = np.asarray(
    table["episode_index"].to_numpy(), dtype=int
)

frames = np.asarray(
    table["frame_index"].to_numpy(), dtype=int
)

indices = np.flatnonzero(episodes == 27)
indices = indices[np.argsort(frames[indices])]

assert len(indices) == 359

STEPS = [
    1, 90, 95, 100, 103,
    130, 150, 170, 183,
    200, 220, 240, 359,
]

states = {}

for step in STEPS:
    idx = indices[step - 1]

    state = np.asarray(
        table["observation.state"][idx].as_py(),
        dtype=float,
    )

    states[step] = state

# Camera quaternion uses MuJoCo WXYZ convention.
base_quat = m.cam_quat[cid].copy()


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b

    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ])


def axis_quat(axis, degrees):
    half = np.deg2rad(degrees) / 2
    q = np.zeros(4)
    q[0] = np.cos(half)
    q[axis + 1] = np.sin(half)
    return q


def candidate_quat(yaw, pitch):
    qz = axis_quat(2, yaw)
    qy = axis_quat(1, pitch)

    delta = qmul(qz, qy)
    result = qmul(delta, base_quat)

    return result / np.linalg.norm(result)


# Rendering configuration:
# group 0: object
# group 2: robot visual geometry
option = mujoco.MjvOption()
option.geomgroup[:] = [1, 1, 1, 0, 0, 0]

renderer = mujoco.Renderer(
    m,
    height=480,
    width=640,
)

renderer.enable_segmentation_rendering()

geom_type = int(mujoco.mjtObj.mjOBJ_GEOM)

THRESHOLDS = {
    "object": 50,
    "fixed_jaw": 15,
    "moving_jaw": 15,
}


def evaluate(yaw, pitch):

    quat = candidate_quat(yaw, pitch)
    m.cam_quat[cid] = quat

    records = []

    for step in STEPS:

        state = states[step]

        d.qpos[qaddrs[:5]] = np.deg2rad(state[:5])

        d.qpos[qaddrs[5]] = (
            low
            + np.clip(state[5], 0, 100)
            / 100.0 * (high - low)
        )

        d.qvel[:] = 0

        mujoco.mj_forward(m, d)

        renderer.update_scene(
            d,
            camera="wrist_cam",
            scene_option=option,
        )

        seg = renderer.render()

        assert seg.ndim == 3 and seg.shape[2] >= 2

        ids = seg[:, :, 0]
        types = seg[:, :, 1]

        is_geom = types == geom_type

        obj_pixels = int(np.count_nonzero(
            is_geom & (ids == oid)
        ))

        fixed_pixels = int(np.count_nonzero(
            is_geom & np.isin(ids, fixed_ids)
        ))

        moving_pixels = int(np.count_nonzero(
            is_geom & np.isin(ids, moving_ids)
        ))

        obj_ok = obj_pixels >= THRESHOLDS["object"]
        fixed_ok = fixed_pixels >= THRESHOLDS["fixed_jaw"]
        moving_ok = moving_pixels >= THRESHOLDS["moving_jaw"]

        records.append({
            "step": step,
            "object_pixels": obj_pixels,
            "fixed_pixels": fixed_pixels,
            "moving_pixels": moving_pixels,
            "object_visible": obj_ok,
            "fixed_visible": fixed_ok,
            "moving_visible": moving_ok,
            "all_three_visible": (
                obj_ok and fixed_ok and moving_ok
            ),
        })

    all_three = sum(
        r["all_three_visible"] for r in records
    )

    class_hits = sum(
        r["object_visible"]
        + r["fixed_visible"]
        + r["moving_visible"]
        for r in records
    )

    quality = sum(
        min(r["object_pixels"] / 200, 1)
        + min(r["fixed_pixels"] / 50, 1)
        + min(r["moving_pixels"] / 50, 1)
        for r in records
    )

    score = all_three * 10000 + class_hits * 100 + quality

    return {
        "yaw_deg": float(yaw),
        "pitch_deg": float(pitch),
        "quaternion_wxyz": quat.tolist(),
        "all_three_frames": int(all_three),
        "class_hits": int(class_hits),
        "score": float(score),
        "records": records,
    }


# Baseline V9.
baseline = evaluate(0, 0)

print("\n===== V9 BASELINE =====")
print("ALL_THREE:", baseline["all_three_frames"], "/13")
print("CLASS_HITS:", baseline["class_hits"], "/39")

# Coarse search.
coarse_results = []

for yaw in range(-20, 21, 5):
    for pitch in range(-20, 21, 5):
        result = evaluate(yaw, pitch)
        coarse_results.append(result)

coarse_best = max(
    coarse_results,
    key=lambda x: x["score"]
)

print("\n===== COARSE SEARCH =====")
print("BEST_YAW:", coarse_best["yaw_deg"])
print("BEST_PITCH:", coarse_best["pitch_deg"])
print("ALL_THREE:", coarse_best["all_three_frames"], "/13")

# Fine search around coarse optimum.
fine_results = []

for yaw in range(
    int(coarse_best["yaw_deg"]) - 4,
    int(coarse_best["yaw_deg"]) + 5,
):
    for pitch in range(
        int(coarse_best["pitch_deg"]) - 4,
        int(coarse_best["pitch_deg"]) + 5,
    ):
        fine_results.append(evaluate(yaw, pitch))

best = max(
    [baseline] + coarse_results + fine_results,
    key=lambda x: x["score"]
)

print("\n===== FINAL OPTIMIZATION =====")
print("BEST_YAW:", best["yaw_deg"])
print("BEST_PITCH:", best["pitch_deg"])
print("BEST_ALL_THREE:", best["all_three_frames"], "/13")
print("BASELINE_ALL_THREE:", baseline["all_three_frames"], "/13")

print("\n===== FRAME DETAILS =====")

for row in best["records"]:
    print(
        "STEP:", row["step"],
        "OBJECT:", row["object_pixels"],
        "FIXED:", row["fixed_pixels"],
        "MOVING:", row["moving_pixels"],
        "ALL_THREE:", row["all_three_visible"],
    )

# Save best camera orientation in memory only.
m.cam_quat[cid] = np.asarray(
    best["quaternion_wxyz"]
)

# Render selected RGB images.
renderer.disable_segmentation_rendering()

image_paths = []

for step in (90, 100, 103, 150):

    state = states[step]

    d.qpos[qaddrs[:5]] = np.deg2rad(state[:5])
    d.qpos[qaddrs[5]] = (
        low
        + np.clip(state[5], 0, 100)
        / 100.0 * (high - low)
    )

    mujoco.mj_forward(m, d)

    renderer.update_scene(
        d,
        camera="wrist_cam",
        scene_option=option,
    )

    rgb = renderer.render().copy()

    path = OUT / f"v12_wrist_step{step}.png"
    Image.fromarray(rgb).save(path)
    image_paths.append(str(path))

renderer.close()

report = {
    "stage": "B386.9.47",
    "base_scene": "V9",
    "selected_steps": STEPS,
    "thresholds": THRESHOLDS,
    "baseline": baseline,
    "best": best,
    "coarse_candidates": len(coarse_results),
    "fine_candidates": len(fine_results),
    "rendered_images": image_paths,
    "physics_steps": 0,
    "act_inference": False,
    "ppo_training": False,
    "xml_modified": False,
    "real_robot_connection": False,
    "torque_enable": False,
    "active_scale": 0.0,
}

report_path = OUT / "joint_camera_optimization.json"

report_path.write_text(
    json.dumps(report, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

print("\n===== SAFETY =====")
print("PHYSICS_STEPS: 0")
print("ACT_INFERENCE: NO")
print("PPO_TRAINING: NO")
print("XML_MODIFIED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")

print("\nREPORT_SAVED:", report_path)
print("B386_9_47_COMPLETE")
