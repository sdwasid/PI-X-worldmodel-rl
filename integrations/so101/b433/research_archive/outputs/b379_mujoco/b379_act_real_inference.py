import json
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch
from PIL import Image

HOME = Path.home()
SRC = HOME / "Downloads/lerobot061-src"

# 使用训练 ACT-70 时的 LeRobot 源码。
sys.path.insert(0, str(SRC / "src"))

from lerobot.policies.act.modeling_act import ACTPolicy
from safetensors.torch import load_file

from b379_act_sim_adapter import act_to_mujoco

POLICY = (
    SRC
    / "outputs/act_so101_left_to_right_70_20k"
    / "checkpoints/020000/pretrained_model"
)

SCENE = (
    HOME
    / "mujoco_menagerie/robotstudio_so101/scene_act_b379.xml"
)

OUT = Path("outputs/b379_mujoco")
OUT.mkdir(parents=True, exist_ok=True)

JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("DEVICE:", device)
    print("POLICY:", POLICY)

    # 1. 加载真实 ACT-70 检查点。
    policy = ACTPolicy.from_pretrained(str(POLICY))
    policy = policy.to(device)
    policy.eval()

    stats = load_file(
        str(
            POLICY
            / "policy_preprocessor_step_3_normalizer_processor.safetensors"
        ),
        device="cpu",
    )

    def find_stat(feature, stat):
        suffix = f"{feature}.{stat}"
        matches = [
            value
            for key, value in stats.items()
            if key == suffix or key.endswith("." + suffix)
        ]
        if len(matches) != 1:
            raise RuntimeError(
                f"NORMALIZATION_STAT_NOT_UNIQUE: {suffix}"
            )
        return matches[0].to(device=device, dtype=torch.float32)

    def normalize_feature(value, feature):
        mean = find_stat(feature, "mean")
        std = find_stat(feature, "std")
        return (value - mean) / std.clamp(min=1e-8)

    def unnormalize_action(value):
        mean = find_stat("action", "mean")
        std = find_stat("action", "std")
        return value * std.clamp(min=1e-8) + mean

    print("ACT_MODEL_LOAD_PASS")

    # 2. 加载 MuJoCo。
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)

    mujoco.mj_forward(model, data)

    # 3. 读取六关节状态。
    qpos_ids = []

    for name in JOINTS:
        jid = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            name,
        )

        assert jid >= 0, name
        qpos_ids.append(int(model.jnt_qposadr[jid]))

    # 当前采用候选逆映射：
    # 前五关节弧度 -> 角度；
    # 夹爪弧度 -> 0~100。
    # 尚未验证与真机校准零点完全一致。
    state = np.zeros(6, dtype=np.float32)

    state[:5] = np.rad2deg(
        data.qpos[qpos_ids[:5]]
    )

    aid = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_ACTUATOR,
        "gripper",
    )

    low, high = model.actuator_ctrlrange[aid]

    state[5] = (
        (data.qpos[qpos_ids[5]] - low)
        / (high - low)
        * 100.0
    )

    state[5] = np.clip(state[5], 0.0, 100.0)

    print("SIM_STATE:", state.tolist())

    # 4. 获取 MuJoCo 双摄像头图像。
    renderer = mujoco.Renderer(
        model,
        height=480,
        width=640,
    )

    images = {}

    for name in ["front", "wrist"]:
        renderer.update_scene(
            data,
            camera=f"{name}_cam",
        )

        rgb = renderer.render().copy()

        assert rgb.shape == (480, 640, 3)

        images[name] = (
            torch.from_numpy(rgb)
            .permute(2, 0, 1)
            .float()
            / 255.0
        )

        Image.fromarray(rgb).save(
            OUT / f"act_input_{name}.png"
        )

    renderer.close()

    print("SIM_DUAL_CAMERA_PASS")

    # 5. 构造 ACT 原始输入。
    observation = {
        "observation.state": torch.from_numpy(state),
        "observation.images.front": images["front"],
        "observation.images.wrist": images["wrist"],
    }

    # 6. 预处理、真实神经网络推理、后处理。
    policy.reset()

    with torch.inference_mode():
        processed = {
            "observation.state": normalize_feature(
                observation["observation.state"].to(device),
                "observation.state",
            ).unsqueeze(0),
        }

        for name in ["front", "wrist"]:
            key = f"observation.images.{name}"
            processed[key] = normalize_feature(
                observation[key].to(device),
                key,
            ).unsqueeze(0)

        action = policy.select_action(processed)

        action = unnormalize_action(action)

    action = action.detach().cpu().numpy().reshape(-1)

    assert action.shape == (6,), action.shape
    assert np.isfinite(action).all()

    print("ACT_REAL_INFERENCE_PASS")
    print("ACT_PREDICTED_ACTION:", action.tolist())

    # 7. 安全动作映射。
    ctrl = act_to_mujoco(action, model)

    assert np.isfinite(ctrl).all()

    print("SAFE_MUJOCO_CTRL:", ctrl.tolist())

    # 8. 短时仿真。
    for _ in range(100):
        data.ctrl[:] = ctrl
        mujoco.mj_step(model, data)

    assert np.isfinite(data.qpos).all()
    assert np.isfinite(data.qvel).all()

    print("SIMULATION_100_STEPS_PASS")

    report = {
        "stage": "B379.5.6",
        "policy": str(POLICY),
        "device": device,
        "input_state": state.tolist(),
        "act_predicted_action": action.tolist(),
        "mujoco_control": ctrl.tolist(),
        "simulation_steps": 100,
        "simulation_time": float(data.time),
        "active_scale": 0.0,
        "mapping_status": "PROVISIONAL",
        "result": "B379_5_6_REAL_ACT_INFERENCE_PASS",
    }

    path = OUT / "b379_act_real_inference_report.json"

    path.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        )
    )

    print("REPORT:", path)
    print("B379_5_6_REAL_ACT_INFERENCE_PASS")


if __name__ == "__main__":
    main()
