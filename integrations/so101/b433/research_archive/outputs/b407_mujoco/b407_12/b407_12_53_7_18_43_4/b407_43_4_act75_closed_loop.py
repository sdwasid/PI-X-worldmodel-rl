import csv
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch

HOME = Path.home()
SRC = HOME / "Downloads/lerobot061-src"
sys.path.insert(0, str(SRC / "src"))

from lerobot.policies.act.modeling_act import ACTPolicy
from safetensors.torch import load_file
import sys
sys.path.insert(0, str(Path.cwd() / "outputs/b379_mujoco"))
from b379_act_sim_adapter import act_to_mujoco

OUT = Path("outputs/b407_mujoco/b407_12/b407_12_53_7_18_43_4")
POLICY = Path.home() / "Downloads/lerobot061-src/outputs/act_so101_left_to_right_75_20k/checkpoints/020000/pretrained_model"
SCENE = Path("/home/pc-workzl/Projects/SO101-ACT-Residual-PPO/outputs/b386_mujoco/b386_9_84/scene_v15_shifted_wall/scene_b388_1_gap50.xml")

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

    policy = ACTPolicy.from_pretrained(str(POLICY)).to(device)
    policy.eval()
    policy.reset()

    stats = load_file(
        str(POLICY / (
            "policy_preprocessor_step_3_"
            "normalizer_processor.safetensors"
        )),
        device="cpu",
    )

    def stat(feature, name):
        suffix = f"{feature}.{name}"
        matches = [
            v for k, v in stats.items()
            if k == suffix or k.endswith("." + suffix)
        ]
        if len(matches) != 1:
            raise RuntimeError(f"STAT_NOT_UNIQUE: {suffix}")
        return matches[0].to(device=device, dtype=torch.float32)

    def normalize(value, feature):
        return (
            value - stat(feature, "mean")
        ) / stat(feature, "std").clamp(min=1e-8)

    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    qids = []
    for name in JOINTS:
        jid = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, name
        )
        assert jid >= 0
        qids.append(int(model.jnt_qposadr[jid]))

    gripper_aid = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_ACTUATOR, "gripper"
    )
    g_low, g_high = model.actuator_ctrlrange[gripper_aid]

    renderer = mujoco.Renderer(
        model, height=480, width=640
    )

    records = []
    predicted_actions = []

    for iteration in range(5):
        # 每轮重新读取仿真状态。
        state = np.zeros(6, dtype=np.float32)
        state[:5] = np.rad2deg(data.qpos[qids[:5]])
        state[5] = np.clip(
            (data.qpos[qids[5]] - g_low)
            / (g_high - g_low) * 100.0,
            0.0, 100.0
        )

        obs = {
            "observation.state": normalize(
                torch.from_numpy(state).to(device),
                "observation.state"
            ).unsqueeze(0)
        }

        for name in ["front", "wrist"]:
            renderer.update_scene(
                data, camera=f"{name}_cam"
            )
            rgb = renderer.render().copy()

            image = (
                torch.from_numpy(rgb)
                .permute(2, 0, 1)
                .float()
                .to(device)
                / 255.0
            )

            key = f"observation.images.{name}"
            obs[key] = normalize(
                image, key
            ).unsqueeze(0)

        # 使用 ACT 已训练的模型进行推理。
        with torch.inference_mode():
            action = policy.select_action(obs)
            action = (
                action * stat("action", "std")
                + stat("action", "mean")
            )

        action = action.detach().cpu().numpy().reshape(-1)

        if action.shape != (6,) or not np.isfinite(action).all():
            raise RuntimeError("INVALID_ACT_ACTION")

        ctrl = act_to_mujoco(action, model)

        predicted_actions.append(action.copy())

        for _ in range(20):
            data.ctrl[:] = ctrl
            mujoco.mj_step(model, data)

        if not np.isfinite(data.qpos).all():
            raise RuntimeError("INVALID_SIMULATION_STATE")

        records.append(
            [iteration, float(data.time)]
            + state.tolist()
            + action.tolist()
            + ctrl.tolist()
        )

        print(
            f"ITERATION={iteration + 1}/5",
            f"TIME={data.time:.3f}",
            "PASS"
        )

    renderer.close()

    csv_path = OUT / "b379_act_closed_loop.csv"

    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["iteration", "simulation_time"]
            + [f"state_{n}" for n in JOINTS]
            + [f"act_{n}" for n in JOINTS]
            + [f"ctrl_{n}" for n in JOINTS]
        )
        writer.writerows(records)

    report = {
        "stage": "B407.43.3.4",
        "policy": str(POLICY),
        "iterations": 5,
        "simulation_steps": 100,
        "simulation_time": float(data.time),
        "finite_actions": True,
        "finite_simulation_state": True,
        "mapping_status": "PROVISIONAL",
        "policy_version": "ACT75",
        "target_scene": str(SCENE),
        "active_scale": 0.0,
        "result": "B379_6_CLOSED_LOOP_SMOKE_PASS",
    }

    report_path = OUT / "b379_act_closed_loop_report.json"
    report_path.write_text(json.dumps(report, indent=2))

    print("CSV:", csv_path)
    print("REPORT:", report_path)
    print("B379_6_CLOSED_LOOP_SMOKE_PASS")


if __name__ == "__main__":
    main()
