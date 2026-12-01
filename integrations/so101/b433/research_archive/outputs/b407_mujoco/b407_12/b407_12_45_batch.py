from pathlib import Path
import json
import csv
import time

import cv2
import numpy as np
import torch
import mujoco

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.configs import PreTrainedConfig
from lerobot.policies import get_policy_class, make_pre_post_processors
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.inference.sync import SyncInferenceEngine

print("========== B407.12.45 START ==========")

ROOT = Path.home() / "Projects/SO101-ACT-Residual-PPO"
LEROBOT = Path.home() / "Downloads/lerobot061-src"

DATASET_DIR = Path.home() / ".cache/huggingface/lerobot/local/so101_pick_place_left_to_right_final75"
POLICY_DIR = LEROBOT / "outputs/baselines/act75_stable"

SCENE = (
    ROOT / "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/scene_b388_1_gap50.xml"
)

OUT = ROOT / "outputs/b407_mujoco/b407_12/b407_12_45"
OUT.mkdir(parents=True, exist_ok=True)

EPISODE = 37
FRAME_COUNT = 30

STATE_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

ACTION_KEYS = [x + ".pos" for x in STATE_NAMES]

LOWER = np.array([-110, -100, -96.83, -99.03, -157.21])
UPPER = np.array([110, 100, 96.83, 99.03, 157.21])

# B407.12.41.4 已验收的 Wrist 相机姿态
WRIST_QUAT = np.array([
    0.6650621014299851,
    0.319393488686153,
    -0.2681388961454722,
    -0.6195011969321031
])

def to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)

def image_to_rgb(x):
    x = to_numpy(x)

    if x.ndim == 3 and x.shape[0] == 3:
        x = np.transpose(x, (1, 2, 0))

    if x.dtype != np.uint8:
        if x.max() <= 1.0:
            x = x * 255.0
        x = np.clip(x, 0, 255).astype(np.uint8)

    assert x.shape == (480, 640, 3), x.shape
    return np.ascontiguousarray(x)

def quaternion_axis(axis, degree):
    q = np.zeros(4)
    mujoco.mju_axisAngle2Quat(
        q,
        np.asarray(axis, dtype=np.float64),
        np.deg2rad(degree)
    )
    return q

# ====================================================
# 1. DATASET
# ====================================================

assert DATASET_DIR.is_dir(), DATASET_DIR
assert POLICY_DIR.is_dir(), POLICY_DIR
assert SCENE.is_file(), SCENE

print("\n===== DATASET LOAD =====")

dataset = LeRobotDataset(
    repo_id="local/so101_pick_place_left_to_right_final75",
    root=DATASET_DIR,
)

episodes = dataset.meta.episodes

if hasattr(episodes, "to_pandas"):
    episodes_df = episodes.to_pandas()
else:
    import pandas as pd
    episodes_df = pd.DataFrame(episodes)

row = episodes_df[
    episodes_df["episode_index"] == EPISODE
]

assert len(row) == 1, "EPISODE_METADATA_ERROR"

start = int(row.iloc[0]["dataset_from_index"])
end = int(row.iloc[0]["dataset_to_index"])

available = end - start

assert available >= FRAME_COUNT, (
    f"EPISODE_TOO_SHORT: {available}"
)

print("EPISODE:", EPISODE)
print("GLOBAL_START:", start)
print("GLOBAL_END:", end)
print("FRAMES:", FRAME_COUNT)

# ====================================================
# 2. MUJOCO INITIALIZATION
# ====================================================

print("\n===== MUJOCO INITIALIZATION =====")

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

joint_ids = {}

for name in STATE_NAMES:
    jid = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        name
    )
    assert jid >= 0, f"JOINT_MISSING:{name}"
    joint_ids[name] = jid

qpos_ids = {
    name: int(model.jnt_qposadr[jid])
    for name, jid in joint_ids.items()
}

# EP37 初始物体位置保持固定
object_jid = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_JOINT,
    "b386_object_freejoint"
)

assert object_jid >= 0, "OBJECT_JOINT_MISSING"

object_addr = int(model.jnt_qposadr[object_jid])

data.qpos[object_addr:object_addr + 7] = [
    0.2728, 0.1656, 0.053,
    1.0, 0.0, 0.0, 0.0
]

wrist_id = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_CAMERA,
    "wrist_cam"
)

assert wrist_id >= 0, "WRIST_CAMERA_MISSING"

model.cam_quat[wrist_id] = WRIST_QUAT

front_id = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_CAMERA,
    "front_cam"
)

assert front_id >= 0, "FRONT_CAMERA_MISSING"

mujoco.mj_forward(model, data)

assert data.ncon == 0, f"INITIAL_COLLISION:{data.ncon}"

print("MUJOCO INITIALIZATION: PASS")
print("INITIAL COLLISIONS:", data.ncon)

# ====================================================
# 3. ACT LOAD
# ====================================================

print("\n===== ACT LOAD =====")

cfg = PreTrainedConfig.from_pretrained(POLICY_DIR)

assert cfg.type == "act"

policy_class = get_policy_class(cfg.type)
assert policy_class is ACTPolicy

device = "cuda" if torch.cuda.is_available() else "cpu"

policy = policy_class.from_pretrained(
    POLICY_DIR,
    config=cfg
)

policy.to(device)
policy.eval()

preprocessor, postprocessor = make_pre_post_processors(
    policy_cfg=cfg,
    pretrained_path=POLICY_DIR,
    pretrained_revision=None,
    dataset_stats=None,
    preprocessor_overrides={
        "device_processor": {"device": device}
    }
)

FEATURES = {
    "observation.state": {
        "dtype": "float32",
        "shape": (6,)
    },
    "observation.images.front": {
        "dtype": "video",
        "shape": (3, 480, 640)
    },
    "observation.images.wrist": {
        "dtype": "video",
        "shape": (3, 480, 640)
    },
    "action": {
        "dtype": "float32",
        "shape": (6,),
        "names": ACTION_KEYS
    }
}

engine = SyncInferenceEngine(
    policy=policy,
    preprocessor=preprocessor,
    postprocessor=postprocessor,
    dataset_features=FEATURES,
    ordered_action_keys=ACTION_KEYS,
    task="pick tissue from left box to right box",
    device=device,
    robot_type="so100_follower"
)

print("ACT MODEL: PASS")
print("DEVICE:", device)

# ====================================================
# 4. MULTI-FRAME INFERENCE
# ====================================================

print("\n===== MULTI-FRAME INFERENCE =====")

records = []

render_front = mujoco.Renderer(
    model,
    height=480,
    width=640
)

render_wrist = mujoco.Renderer(
    model,
    height=480,
    width=640
)

def render_camera(renderer, camera):
    renderer.update_scene(data, camera=camera)
    return np.asarray(renderer.render()).copy()

try:
    for frame in range(FRAME_COUNT):

        global_index = start + frame

        sample = dataset[global_index]

        state = to_numpy(
            sample["observation.state"]
        ).astype(np.float32).reshape(6)

        real_front = image_to_rgb(
            sample["observation.images.front"]
        )

        real_wrist = image_to_rgb(
            sample["observation.images.wrist"]
        )

        assert np.isfinite(state).all()

        # 同步恢复每一帧真实机械臂关节状态
        for i, name in enumerate(STATE_NAMES[:5]):
            data.qpos[qpos_ids[name]] = np.deg2rad(
                float(state[i])
            )

        # 保持固定夹爪仿真开度
        data.qpos[qpos_ids["gripper"]] = (
            0.7894891866084001
        )

        # 仅计算正向运动学，不执行物理步进
        mujoco.mj_forward(model, data)

        sim_front = render_camera(
            render_front, "front_cam"
        )

        sim_wrist = render_camera(
            render_wrist, "wrist_cam"
        )

        # 物体保持 EP37 初始位置
        # 不将此结果解释为完整动态场景重建

        inputs = {
            "A_REAL_REAL": (real_front, real_wrist),
            "B_SIM_FRONT": (sim_front, real_wrist),
            "C_SIM_WRIST": (real_front, sim_wrist),
            "D_SIM_SIM": (sim_front, sim_wrist),
        }

        actions = {}

        for name, (f, w) in inputs.items():

            engine.reset()

            obs = {
                "observation.state": state.copy(),
                "observation.images.front": f.copy(),
                "observation.images.wrist": w.copy()
            }

            t0 = time.perf_counter()

            with torch.no_grad():
                output = engine.get_action(obs)

            elapsed = (
                time.perf_counter() - t0
            ) * 1000

            action = (
                output.detach()
                .float()
                .cpu()
                .numpy()
                .reshape(-1)
            )

            assert action.shape == (6,)
            assert np.isfinite(action).all()

            actions[name] = action

            records.append({
                "frame": frame,
                "global_index": global_index,
                "input": name,
                "state": state.tolist(),
                "action": action.tolist(),
                "inference_ms": elapsed,
                "joint_limits_valid": bool(
                    np.all(action[:5] >= LOWER)
                    and np.all(action[:5] <= UPPER)
                )
            })

        baseline = actions["A_REAL_REAL"]

        for name, action in actions.items():
            delta = action - baseline

            records[-4 + list(inputs).index(name)]["delta"] = (
                delta.tolist()
            )
            records[-4 + list(inputs).index(name)]["mae"] = (
                float(np.mean(np.abs(delta)))
            )
            records[-4 + list(inputs).index(name)]["max_delta"] = (
                float(np.max(np.abs(delta)))
            )

        if frame % 5 == 0 or frame == FRAME_COUNT - 1:
            print(
                f"FRAME {frame:02d}/{FRAME_COUNT-1} "
                f"REAL_SIM_MAE="
                f"{np.mean(np.abs(actions['D_SIM_SIM']-baseline)):.4f}"
            )

finally:
    render_front.close()
    render_wrist.close()

# ====================================================
# 5. AGGREGATE METRICS
# ====================================================

print("\n===== AGGREGATE METRICS =====")

summary = {}

for name in [
    "A_REAL_REAL",
    "B_SIM_FRONT",
    "C_SIM_WRIST",
    "D_SIM_SIM"
]:

    subset = [
        x for x in records
        if x["input"] == name
    ]

    maes = np.array([
        x.get("mae", 0.0)
        for x in subset
    ])

    summary[name] = {
        "frames": len(subset),
        "mean_mae": float(maes.mean()),
        "max_frame_mae": float(maes.max()),
        "mean_inference_ms": float(
            np.mean([x["inference_ms"] for x in subset])
        ),
        "all_joint_limits_valid": all(
            x["joint_limits_valid"] for x in subset
        )
    }

    print(name, summary[name])

# 动作连续性：同一输入下相邻帧预测动作变化
continuity = {}

for name in [
    "A_REAL_REAL",
    "B_SIM_FRONT",
    "C_SIM_WRIST",
    "D_SIM_SIM"
]:

    subset = sorted(
        [x for x in records if x["input"] == name],
        key=lambda x: x["frame"]
    )

    actions = np.asarray([
        x["action"] for x in subset
    ])

    step_delta = np.diff(actions, axis=0)

    continuity[name] = {
        "mean_adjacent_action_delta": float(
            np.mean(np.abs(step_delta))
        ),
        "max_adjacent_action_delta": float(
            np.max(np.abs(step_delta))
        )
    }

    print("CONTINUITY", name, continuity[name])

# ====================================================
# 6. SAVE OUTPUTS
# ====================================================

csv_path = OUT / "B407_12_45_RESULTS.csv"

with csv_path.open("w", newline="") as fp:
    writer = csv.writer(fp)

    writer.writerow([
        "frame",
        "global_index",
        "input",
        "mae",
        "max_delta",
        "inference_ms",
        "joint_limits_valid",
        *ACTION_KEYS
    ])

    for x in records:
        writer.writerow([
            x["frame"],
            x["global_index"],
            x["input"],
            x.get("mae", 0),
            x.get("max_delta", 0),
            x["inference_ms"],
            x["joint_limits_valid"],
            *x["action"]
        ])

report = {
    "stage": "B407.12.45",
    "episode": EPISODE,
    "frame_count": FRAME_COUNT,
    "dataset": str(DATASET_DIR),
    "policy": str(POLICY_DIR),
    "device": device,
    "summary": summary,
    "continuity": continuity,
    "records": records,
    "limitations": [
        "MuJoCo object remains at EP37 initial position.",
        "This is not a dynamic object trajectory reconstruction.",
        "No physics stepping was performed.",
        "No real robot action was executed."
    ],
    "safety": {
        "active_scale": 0.0,
        "simulation_stepped": False,
        "hardware_connected": False,
        "torque_enabled": False,
        "action_executed": False
    },
    "status": "PASS"
}

json_path = OUT / "B407_12_45_REPORT.json"

json_path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

md = [
    "# B407.12.45 多帧 ACT 视觉鲁棒性实验",
    "",
    f"- Episode: {EPISODE}",
    f"- Frames: {FRAME_COUNT}",
    f"- Device: {device}",
    "",
    "## 汇总结果",
    "",
    "|输入|帧数|平均动作MAE|最大单帧MAE|",
    "|---|---:|---:|---:|"
]

for name, value in summary.items():
    md.append(
        f"|{name}|{value['frames']}|"
        f"{value['mean_mae']:.5f}|"
        f"{value['max_frame_mae']:.5f}|"
    )

md.extend([
    "",
    "## 安全状态",
    "",
    "- ACTIVE_SCALE=0.0",
    "- HARDWARE_CONNECTED=FALSE",
    "- TORQUE_ENABLE=FALSE",
    "- SIMULATION_STEPPED=FALSE",
    "- ACTION_EXECUTED=FALSE",
    "",
    "## 实验限制",
    "",
    "- 仿真物体保持初始位置。",
    "- 本实验不代表动态物体轨迹重建。",
    "- 未执行物理步进。"
])

md_path = OUT / "B407_12_45_SUMMARY.md"
md_path.write_text("\n".join(md), encoding="utf-8")

print("\n========== FINAL ==========")
print("FRAMES:", FRAME_COUNT)
print("INFERENCE RECORDS:", len(records))
print("JSON:", json_path)
print("CSV:", csv_path)
print("MD:", md_path)
print("STATUS: PASS")
print("SIMULATION_STEPPED: FALSE")
print("HARDWARE_CONNECTED: FALSE")
print("TORQUE_ENABLE: FALSE")
print("ACTION_EXECUTED: FALSE")
print("========== B407.12.45 COMPLETE ==========")
