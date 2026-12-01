import os
import sys
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import mujoco

ROOT = Path.cwd()
LEROBOT = Path.home() / "Downloads/lerobot061-src"
POLICY = LEROBOT / (
    "outputs/act_so101_left_to_right_75_20k/"
    "checkpoints/020000/pretrained_model"
)
PPO_PATH = LEROBOT / (
    "outputs/residual_ppo_obs2054_pair_update8e_lr2e6_20261011.zip"
)
SCENE = ROOT / (
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/scene_b388_1_gap50.xml"
)
CALIBRATION = ROOT / (
    "outputs/b407_mujoco/b407_12/"
    "b407_12_53_7_18_43_4/../"
    "b407_12_53_7_18_41/ACT_VELOCITY_CALIBRATION.json"
)

OUT = ROOT / "outputs/b407_mujoco/b407_12/b407_12_53_7_18_43_5"
OUT.mkdir(parents=True, exist_ok=True)

ACTIVE_SCALE = 0.0
assert float(os.environ.get("ACTIVE_SCALE", "0.0")) == 0.0

HOLD_FRAMES = 10
CONTROL_HZ = 30
TOTAL_FRAMES = 30

JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

RESIDUAL_SCALE = np.array(
    [0.5, 2.0, 1.0, 0.5, 0.3, 0.5],
    dtype=np.float32,
)

RESIDUAL_LIMITS = np.array(
    [0.5, 2.0, 1.0, 0.5, 0.3, 0.5],
    dtype=np.float32,
)

sys.path.insert(0, str(LEROBOT / "src"))
sys.path.insert(0, str(ROOT / "outputs/b379_mujoco"))

from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.rollout.residual_observation import (
    build_residual_observation,
)
from lerobot.rollout.residual_macro import ResidualMacroHold
from safetensors.torch import load_file
from stable_baselines3 import PPO

from b379_act_sim_adapter import act_to_mujoco


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def fit_calibration(action, previous, config):
    velocity = np.abs(action - previous)
    result = np.zeros(6, dtype=np.float64)

    for j, name in enumerate(JOINTS):
        model = config["joints"][name]

        index = int(np.digitize(
            velocity[j],
            [
                model["velocity_q1"],
                model["velocity_q2"],
            ],
        ))

        params = model["bins"][index]

        result[j] = (
            action[j] * params["scale"]
            + params["bias"]
        )

    return result


def main():
    print("=" * 60)
    print("B407.43.3.5.5 JOINT CLOSED LOOP")
    print("=" * 60)

    check(POLICY.exists(), "ACT_CHECKPOINT_MISSING")
    check(PPO_PATH.exists(), "PPO_CHECKPOINT_MISSING")
    check(SCENE.exists(), "MUJOCO_SCENE_MISSING")
    check(CALIBRATION.exists(), "CALIBRATION_MISSING")

    calibration = json.loads(
        CALIBRATION.read_text()
    )

    check(
        calibration["deployment_candidate"] is True,
        "CALIBRATION_NOT_DEPLOYMENT_CANDIDATE",
    )

    print("INPUTS: PASS")

    torch.set_num_threads(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("DEVICE:", device)

    # 1. ACT
    act = ACTPolicy.from_pretrained(
        str(POLICY)
    ).to(device)

    act.eval()
    act.reset()

    stats = load_file(
        str(
            POLICY /
            "policy_preprocessor_step_3_normalizer_processor.safetensors"
        ),
        device="cpu",
    )

    def stat(feature, name):
        suffix = f"{feature}.{name}"
        matches = [
            v for k, v in stats.items()
            if k == suffix or k.endswith("." + suffix)
        ]
        check(
            len(matches) == 1,
            f"ACT_STAT_INVALID: {suffix}",
        )
        return matches[0].to(
            device=device,
            dtype=torch.float32,
        )

    def normalize(value, feature):
        return (
            value - stat(feature, "mean")
        ) / stat(feature, "std").clamp(min=1e-8)

    print("ACT: PASS")

    # 2. PPO
    ppo = PPO.load(
        str(PPO_PATH),
        device="cpu",
    )

    check(
        ppo.observation_space.shape == (2054,),
        "PPO_OBSERVATION_SHAPE_INVALID",
    )
    check(
        ppo.action_space.shape == (6,),
        "PPO_ACTION_SHAPE_INVALID",
    )

    macro = ResidualMacroHold(
        hold_frames=HOLD_FRAMES
    )

    print("PPO: PASS")
    print("MACRO HOLD:", HOLD_FRAMES)

    # 3. MuJoCo
    model = mujoco.MjModel.from_xml_path(
        str(SCENE)
    )
    data = mujoco.MjData(model)

    mujoco.mj_forward(model, data)

    qids = []

    for name in JOINTS:
        jid = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            name,
        )
        check(jid >= 0, f"MISSING_JOINT: {name}")
        qids.append(int(model.jnt_qposadr[jid]))

    gripper_aid = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_ACTUATOR,
        "gripper",
    )

    g_low, g_high = model.actuator_ctrlrange[gripper_aid]

    renderer = mujoco.Renderer(
        model,
        height=480,
        width=640,
    )

    dt = float(model.opt.timestep)

    check(
        abs(dt - 0.005) < 1e-9,
        "UNEXPECTED_MUJOCO_TIMESTEP",
    )

    # 4. Joint closed loop
    records = []
    previous_action = None

    physics_schedule = [6, 7, 7]

    act_times = []
    ppo_times = []

    ppo_sample_count = 0
    total_physics_steps = 0

    start = time.perf_counter()

    try:
        for frame in range(TOTAL_FRAMES):

            # Read current simulation state.
            state = np.zeros(6, dtype=np.float32)

            state[:5] = np.rad2deg(
                data.qpos[qids[:5]]
            )

            state[5] = np.clip(
                (data.qpos[qids[5]] - g_low)
                / (g_high - g_low) * 100.0,
                0.0,
                100.0,
            )

            # Render both camera views.
            images = {}

            for name in ["front", "wrist"]:
                renderer.update_scene(
                    data,
                    camera=f"{name}_cam",
                )

                images[name] = renderer.render().copy()

            # ACT observation.
            act_obs = {
                "observation.state": normalize(
                    torch.from_numpy(state).to(device),
                    "observation.state",
                ).unsqueeze(0)
            }

            for name in ["front", "wrist"]:
                image = (
                    torch.from_numpy(images[name])
                    .permute(2, 0, 1)
                    .float()
                    .to(device)
                    / 255.0
                )

                key = f"observation.images.{name}"

                act_obs[key] = normalize(
                    image,
                    key,
                ).unsqueeze(0)

            t0 = time.perf_counter()

            with torch.inference_mode():
                action_t = act.select_action(act_obs)

                action_t = (
                    action_t * stat("action", "std")
                    + stat("action", "mean")
                )

            act_time = time.perf_counter() - t0
            act_times.append(act_time)

            raw_action = (
                action_t.detach()
                .cpu()
                .numpy()
                .reshape(-1)
                .astype(np.float64)
            )

            check(
                raw_action.shape == (6,)
                and np.isfinite(raw_action).all(),
                "INVALID_ACT_ACTION",
            )

            if previous_action is None:
                previous_action = raw_action.copy()

            calibrated = fit_calibration(
                raw_action,
                previous_action,
                calibration,
            )

            previous_action = raw_action.copy()

            # PPO observation: same builder as shadow inference.
            obs_frame = {
                "shoulder_pan.pos": float(state[0]),
                "shoulder_lift.pos": float(state[1]),
                "elbow_flex.pos": float(state[2]),
                "wrist_flex.pos": float(state[3]),
                "wrist_roll.pos": float(state[4]),
                "gripper.pos": float(state[5]),
                "front": images["front"],
                "wrist": images["wrist"],
            }

            ppo_obs = build_residual_observation(
                obs_frame
            )

            check(
                ppo_obs.shape == (2054,)
                and np.isfinite(ppo_obs).all(),
                "INVALID_PPO_OBSERVATION",
            )

            # PPO makes one decision every 10 frames.
            sampled = int(macro.needs_sample)

            if sampled:
                t0 = time.perf_counter()

                obs_tensor, _ = ppo.policy.obs_to_tensor(
                    ppo_obs.reshape(1, -1)
                )

                with torch.no_grad():
                    raw_ppo, value, log_prob = ppo.policy(
                        obs_tensor,
                        deterministic=False,
                    )

                ppo_time = time.perf_counter() - t0
                ppo_times.append(ppo_time)

                raw_ppo = (
                    raw_ppo.cpu()
                    .numpy()
                    .reshape(6)
                    .astype(np.float32)
                )

                check(
                    np.isfinite(raw_ppo).all(),
                    "INVALID_PPO_ACTION",
                )

                normalized = np.clip(
                    raw_ppo,
                    -1.0,
                    1.0,
                ).astype(np.float32)

                macro.set_new_action(normalized)
                ppo_sample_count += 1

            # Hold the PPO action across frames.
            normalized_ppo = macro.next_frame()

            candidate = (
                normalized_ppo * RESIDUAL_SCALE
            )

            candidate = np.clip(
                candidate,
                -RESIDUAL_LIMITS,
                RESIDUAL_LIMITS,
            )

            active_residual = (
                candidate * ACTIVE_SCALE
            )

            final_action = (
                calibrated + active_residual
            )

            check(
                np.isfinite(final_action).all(),
                "INVALID_FINAL_ACTION",
            )

            check(
                np.allclose(final_action, calibrated),
                "ZERO_ACTIVE_FUSION_FAILED",
            )

            ctrl = act_to_mujoco(
                final_action,
                model,
            )

            # 30 Hz average scheduling:
            # 6, 7, 7 physics steps per 3 control frames.
            physics_steps = physics_schedule[
                frame % 3
            ]

            data.ctrl[:] = ctrl

            for _ in range(physics_steps):
                mujoco.mj_step(model, data)

            total_physics_steps += physics_steps

            check(
                np.isfinite(data.qpos).all()
                and np.isfinite(data.qvel).all(),
                "INVALID_SIMULATION_STATE",
            )

            records.append([
                frame,
                float(data.time),
                *state.tolist(),
                *raw_action.tolist(),
                *calibrated.tolist(),
                *normalized_ppo.tolist(),
                *candidate.tolist(),
                *active_residual.tolist(),
                *final_action.tolist(),
                *ctrl.tolist(),
                sampled,
                macro.decision_count,
                physics_steps,
            ])

            if (frame + 1) % 5 == 0:
                print(
                    f"FRAME={frame + 1}/{TOTAL_FRAMES}",
                    f"TIME={data.time:.3f}",
                    f"PPO_DECISIONS={ppo_sample_count}",
                    "PASS",
                )

    finally:
        renderer.close()

    elapsed = time.perf_counter() - start

    # 5. Save results.
    columns = (
        ["frame", "simulation_time"]
        + [f"state_{n}" for n in JOINTS]
        + [f"act_raw_{n}" for n in JOINTS]
        + [f"act_calibrated_{n}" for n in JOINTS]
        + [f"ppo_normalized_{i}" for i in range(6)]
        + [f"ppo_candidate_{n}" for n in JOINTS]
        + [f"active_residual_{n}" for n in JOINTS]
        + [f"final_action_{n}" for n in JOINTS]
        + [f"mujoco_ctrl_{n}" for n in JOINTS]
        + [
            "ppo_sampled",
            "ppo_decision_count",
            "physics_steps",
        ]
    )

    csv_path = OUT / "JOINT_CLOSED_LOOP.csv"

    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(records)

    effective_simulation_hz = (
        TOTAL_FRAMES / float(data.time)
    )

    report = {
        "stage": "B407.43.3.5.5",
        "status": "PASS",
        "frames": TOTAL_FRAMES,
        "control_hz_simulated": effective_simulation_hz,
        "target_control_hz": CONTROL_HZ,
        "mujoco_timestep": dt,
        "physics_steps": total_physics_steps,
        "simulation_time": float(data.time),
        "wall_clock_seconds": elapsed,
        "wall_clock_control_fps": TOTAL_FRAMES / elapsed,
        "act_inference_mean_ms": (
            float(np.mean(act_times)) * 1000
        ),
        "ppo_inference_mean_ms": (
            float(np.mean(ppo_times)) * 1000
        ),
        "ppo_decisions": ppo_sample_count,
        "ppo_hold_frames": HOLD_FRAMES,
        "act_calibration": "B407.41",
        "ppo_observation_dimension": 2054,
        "ppo_action_dimension": 6,
        "active_scale": ACTIVE_SCALE,
        "active_residual_zero": True,
        "final_equals_calibrated_act": True,
        "hardware_connected": False,
        "torque_enable": False,
        "simulation_stepped": True,
        "csv": str(csv_path),
    }

    report_path = OUT / "JOINT_CLOSED_LOOP_REPORT.json"

    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    timing_path = OUT / "JOINT_CLOSED_LOOP_TIMING.json"

    timing_path.write_text(
        json.dumps({
            "act_inference_ms": [
                x * 1000 for x in act_times
            ],
            "ppo_inference_ms": [
                x * 1000 for x in ppo_times
            ],
            "wall_clock_seconds": elapsed,
            "simulated_seconds": float(data.time),
            "simulated_control_hz": effective_simulation_hz,
            "wall_clock_control_fps": TOTAL_FRAMES / elapsed,
        }, indent=2),
        encoding="utf-8",
    )

    print("\n========== FINAL ==========")
    print("ACT: PASS")
    print("CALIBRATION: PASS")
    print("PPO: PASS")
    print("MACRO HOLD: PASS")
    print("2054 -> 6: PASS")
    print("ZERO ACTIVE FUSION: PASS")
    print("CONTROL FREQUENCY:", effective_simulation_hz)
    print("PPO DECISIONS:", ppo_sample_count)
    print("SIMULATION TIME:", data.time)
    print("REPORT:", report_path)
    print("CSV:", csv_path)
    print("STATUS: PASS")

    print("\n========== SAFETY ==========")
    print("ACTIVE_SCALE=0.0")
    print("HARDWARE_CONNECTED=FALSE")
    print("TORQUE_ENABLE=FALSE")
    print("SIMULATION_STEPPED=TRUE")


if __name__ == "__main__":
    main()
