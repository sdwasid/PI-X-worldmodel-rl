#!/usr/bin/env python3
"""B407.43.3.5.20 ACT-75 + Residual PPO physical interaction evaluation.

This is simulation-only. ACTIVE_SCALE is hard-locked to 0.0.
Runs a 900-frame simulation-only physical interaction evaluation.
"""
import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parents[5]
# The script is stored under outputs/b407_mujoco/b407_12/B407_43_3_5_18.
# Resolve the repository root robustly from the current working directory.
ROOT = Path.cwd()
LEROBOT_SRC = Path.home() / "Downloads/lerobot061-src/src"
if str(LEROBOT_SRC) not in sys.path:
    sys.path.insert(0, str(LEROBOT_SRC))
PROJECT_SRC = ROOT / "src"
if str(PROJECT_SRC) not in sys.path:
    sys.path.insert(0, str(PROJECT_SRC))

from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.rollout.residual_macro import ResidualMacroHold
from so101_residual.residual_observation import build_residual_observation
from so101_residual.residual_control import RESIDUAL_LIMITS, ACTIVE_SCALE
from so101_residual.shadow_residual import RESIDUAL_SCALE

JOINTS = [
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper",
]
ANGULAR_JOINTS = 5
CONTROL_HZ = 30.0
PHYSICS_SCHEDULE = (6, 7, 7)
HOLD_FRAMES = 10
DT_EXPECTED = 0.005

DATASET = Path.home() / (
    ".cache/huggingface/lerobot/local/"
    "so101_pick_place_left_to_right_final75"
)
ACT_PATH = Path.home() / (
    "Downloads/lerobot061-src/outputs/"
    "act_so101_left_to_right_75_20k/checkpoints/"
    "020000/pretrained_model"
)
PPO_PATH = Path.home() / (
    "Downloads/lerobot061-src/outputs/"
    "residual_ppo_obs2054_pair_update8e_lr2e6_20261011.zip"
)
SCENE = ROOT / (
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/scene_b388_1_gap50.xml"
)
MAPPING_PATH = ROOT / (
    "outputs/b407_mujoco/b407_12/"
    "B407_43_3_5_15/ACT_MUJOCO_MAPPING.json"
)
CALIBRATION_PATH = ROOT / (
    "outputs/b407_mujoco/b407_12/"
    "b407_12_53_7_18_41/ACT_VELOCITY_CALIBRATION.json"
)
OUT = ROOT / "outputs/b407_mujoco/b407_12/B407_43_3_5_20"


def require(condition, message):
    if not condition:
        raise RuntimeError("FAIL: " + message)


def finite_stats(values):
    a = np.asarray(values, dtype=np.float64)
    if a.size == 0:
        return {"count": 0, "mean_ms": None, "p95_ms": None, "max_ms": None}
    ms = a * 1000.0
    return {
        "count": int(ms.size),
        "mean_ms": float(np.mean(ms)),
        "p95_ms": float(np.percentile(ms, 95)),
        "max_ms": float(np.max(ms)),
    }


def get_joint_ids(model):
    qids, jids, aids = [], [], []
    for name in JOINTS:
        jid = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, name
        )
        aid = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_ACTUATOR, name
        )
        require(jid >= 0 and aid >= 0, f"MISSING_JOINT_ACTUATOR_{name}")
        require(model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_HINGE,
                f"NON_HINGE_JOINT_{name}")
        require(bool(model.jnt_limited[jid]), f"UNLIMITED_JOINT_{name}")
        require(bool(model.actuator_ctrllimited[aid]),
                f"UNLIMITED_ACTUATOR_{name}")
        qids.append(int(model.jnt_qposadr[jid]))
        jids.append(int(jid))
        aids.append(int(aid))
    return np.asarray(qids), np.asarray(jids), np.asarray(aids)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=int, choices=(900,), default=900)
    args = parser.parse_args()
    total_frames = args.frames

    # Fail closed: this stage is strictly zero-active and simulation-only.
    require(float(ACTIVE_SCALE) == 0.0, "ACTIVE_SCALE_MUST_BE_ZERO")
    require(os.environ.get("HARDWARE_APPROVED", "0") != "1",
            "HARDWARE_APPROVAL_MUST_NOT_BE_SET")
    require(DATASET.exists(), "DATASET_MISSING")
    require(ACT_PATH.exists(), "ACT_CHECKPOINT_MISSING")
    require(PPO_PATH.exists(), "PPO_CHECKPOINT_MISSING")
    require(SCENE.exists(), "MUJOCO_SCENE_MISSING")
    require(MAPPING_PATH.exists(), "MAPPING_CONFIG_MISSING")
    require(CALIBRATION_PATH.exists(), "CALIBRATION_CONFIG_MISSING")

    OUT.mkdir(parents=True, exist_ok=True)
    run_tag = str(total_frames)
    csv_path = OUT / f"PHYSICAL_INTERACTION_{run_tag}.csv"
    report_path = OUT / f"PHYSICAL_INTERACTION_{run_tag}_REPORT.json"

    print("=" * 68)
    print(f"B407.43.3.5.20 ACT + PPO PHYSICAL INTERACTION ({total_frames} FRAMES)")
    print("=" * 68)
    print("ACTIVE_SCALE:", ACTIVE_SCALE)
    print("HARDWARE_CONNECTED: FALSE")
    print("TORQUE_ENABLE: FALSE")
    print("DEVICE CHECK PENDING")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("DEVICE:", device)

    # Load frozen ACT and its checkpoint-owned official processor pipelines.
    act = ACTPolicy.from_pretrained(str(ACT_PATH))
    act.eval()
    act.to(device)
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=act.config,
        pretrained_path=ACT_PATH,
    )
    print("ACT: PASS")
    print("OFFICIAL PREPROCESSOR: PASS")
    print("OFFICIAL POSTPROCESSOR: PASS")

    # Load PPO on the same inference device.
    ppo = PPO.load(str(PPO_PATH), device=str(device))
    ppo.policy.set_training_mode(False)
    require(tuple(ppo.observation_space.shape) == (2054,),
            "PPO_OBSERVATION_SHAPE_NOT_2054")
    require(tuple(ppo.action_space.shape) == (6,),
            "PPO_ACTION_SHAPE_NOT_6")
    print("PPO: PASS (2054 -> 6)")

    # Load frozen ACT<->MuJoCo coordinate mapping.
    mapping = json.loads(MAPPING_PATH.read_text())
    require(mapping.get("status") == "PASS", "MAPPING_NOT_PASS")
    require(mapping.get("joint_order") == JOINTS, "JOINT_ORDER_MISMATCH")
    offsets_dict = mapping["offsets_deg"]
    offsets = np.asarray([offsets_dict[n] for n in JOINTS], dtype=np.float64)
    require(np.isfinite(offsets).all(), "NONFINITE_OFFSETS")

    # Load velocity-conditioned calibration candidate.
    calibration_cfg = json.loads(CALIBRATION_PATH.read_text())
    require(calibration_cfg.get("method") ==
            "velocity_conditioned_piecewise_affine",
            "CALIBRATION_METHOD_MISMATCH")
    require(calibration_cfg.get("deployment_candidate") is True,
            "CALIBRATION_NOT_DEPLOYMENT_CANDIDATE")
    calibration = calibration_cfg["joints"]
    require(all(n in calibration for n in JOINTS),
            "CALIBRATION_JOINT_MISSING")

    # Dataset is used only to initialize EP00's recorded robot state.
    parquet_files = sorted((DATASET / "data").glob("**/*.parquet"))
    require(bool(parquet_files), "DATASET_PARQUET_MISSING")
    df = pd.concat(
        [pd.read_parquet(p) for p in parquet_files],
        ignore_index=True,
    )
    require(len(df) == 26923, "UNEXPECTED_FINAL75_FRAME_COUNT")
    ep0 = df[df["episode_index"] == 0].sort_values("frame_index")
    require(len(ep0) > 0, "EP00_MISSING")
    initial_act = np.asarray(
        ep0.iloc[0]["observation.state"], dtype=np.float64
    )
    require(initial_act.shape == (6,) and np.isfinite(initial_act).all(),
            "INVALID_EP00_INITIAL_STATE")

    # Load MuJoCo scene and validate six controlled joints / two cameras.
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    require(model.nu == 6, "MUJOCO_ACTUATOR_COUNT_NOT_6")
    require(abs(float(model.opt.timestep) - DT_EXPECTED) < 1e-12,
            "UNEXPECTED_MUJOCO_TIMESTEP")
    qids, jids, aids = get_joint_ids(model)
    for cam in ("front_cam", "wrist_cam"):
        cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam)
        require(cid >= 0, f"MISSING_CAMERA_{cam}")

    g_low, g_high = model.jnt_range[jids[5]]

    def act_to_mujoco(action):
        action = np.asarray(action, dtype=np.float64)
        require(action.shape == (6,), "INVALID_ACT_ACTION_SHAPE")
        require(np.isfinite(action).all(), "NONFINITE_ACT_ACTION")
        q = np.zeros(6, dtype=np.float64)
        q[:5] = np.deg2rad(action[:5] + offsets[:5])
        q[5] = g_low + np.clip(action[5], 0.0, 100.0) / 100.0 * (g_high - g_low)
        return q

    def mujoco_to_act(qpos):
        qpos = np.asarray(qpos, dtype=np.float64)
        require(qpos.shape == (6,), "INVALID_MUJOCO_QPOS_SHAPE")
        require(np.isfinite(qpos).all(), "NONFINITE_MUJOCO_QPOS")
        out = np.zeros(6, dtype=np.float64)
        out[:5] = np.rad2deg(qpos[:5]) - offsets[:5]
        out[5] = np.clip((qpos[5] - g_low) / (g_high - g_low) * 100.0,
                         0.0, 100.0)
        return out

    # Initialize controlled joints from the first recorded EP00 state.
    data.qpos[qids] = act_to_mujoco(initial_act)
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)
    recovered_initial = mujoco_to_act(data.qpos[qids])
    initial_error = float(np.max(np.abs(recovered_initial - initial_act)))
    require(initial_error < 1e-5, "EP00_INITIALIZATION_ROUNDTRIP_FAILED")
    require(np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all(),
            "INITIAL_MUJOCO_STATE_NONFINITE")
    print("SCENE / JOINTS / CAMERAS: PASS")
    print("EP00 INITIALIZATION: PASS", f"MAX_ERROR={initial_error:.3e}")

    renderer = mujoco.Renderer(model, height=480, width=640)
    macro = ResidualMacroHold(hold_frames=HOLD_FRAMES)
    previous_raw_action = None
    act_times, ppo_times = [], []
    rows = []
    total_physics_steps = 0
    object_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_BODY, "b386_object"
    )
    require(object_id >= 0, "OBJECT_BODY_MISSING")
    object_geom_ids = set(
        int(gid) for gid in range(model.ngeom)
        if int(model.geom_bodyid[gid]) == object_id
    )
    require(bool(object_geom_ids), "OBJECT_GEOMETRY_MISSING")
    initial_object_xyz = data.xpos[object_id].copy()
    initial_object_z = float(initial_object_xyz[2])
    object_contact_steps = 0
    object_contact_events = 0
    object_contact_frames = 0
    object_robot_contact_steps = 0
    max_object_contact_normal_force = 0.0
    contact_partner_steps = {}
    object_z_samples = []
    object_lift_frames = 0
    object_robot_contact_frames = 0

    # The exact source module provides the same residual scaling used by
    # the existing shadow PPO implementation.
    residual_scale = np.asarray(RESIDUAL_SCALE, dtype=np.float32)
    residual_limits = np.asarray(RESIDUAL_LIMITS, dtype=np.float32)
    require(residual_scale.shape == (6,), "RESIDUAL_SCALE_SHAPE_INVALID")
    require(residual_limits.shape == (6,), "RESIDUAL_LIMITS_SHAPE_INVALID")
    require(np.isfinite(residual_scale).all() and np.isfinite(residual_limits).all(),
            "NONFINITE_RESIDUAL_CONFIG")

    start = time.perf_counter()
    try:
        for frame in range(total_frames):
            # Current MuJoCo state expressed in the ACT dataset coordinates.
            state = mujoco_to_act(data.qpos[qids]).astype(np.float32)

            # Render the two views at the current simulation state.
            images = {}
            for name in ("front", "wrist"):
                renderer.update_scene(data, camera=f"{name}_cam")
                images[name] = renderer.render().copy()
                require(images[name].shape == (480, 640, 3),
                        f"{name.upper()}_IMAGE_SHAPE_INVALID")
                require(images[name].dtype == np.uint8,
                        f"{name.upper()}_IMAGE_DTYPE_INVALID")

            # Official LeRobot preprocessing owns normalization/device moves.
            raw_obs = {
                "observation.state": torch.from_numpy(state.copy()),
                "observation.images.front": (
                    torch.from_numpy(images["front"].copy())
                    .permute(2, 0, 1).float() / 255.0
                ),
                "observation.images.wrist": (
                    torch.from_numpy(images["wrist"].copy())
                    .permute(2, 0, 1).float() / 255.0
                ),
            }

            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.inference_mode():
                act_obs = preprocessor(raw_obs)
                normalized_action = act.select_action(act_obs)
                action_tensor = postprocessor(normalized_action)
            if device.type == "cuda":
                torch.cuda.synchronize()
            act_times.append(time.perf_counter() - t0)

            if isinstance(action_tensor, dict):
                action_tensor = action_tensor["action"]
            if isinstance(action_tensor, torch.Tensor):
                raw_action = action_tensor.detach().cpu().numpy().reshape(-1)
            else:
                raw_action = np.asarray(action_tensor).reshape(-1)
            raw_action = raw_action.astype(np.float64)
            require(raw_action.shape == (6,), "ACT_ACTION_SHAPE_INVALID")
            require(np.isfinite(raw_action).all(), "ACT_ACTION_NONFINITE")

            # Velocity-conditioned piecewise-affine calibration.
            if previous_raw_action is None:
                previous_raw_action = raw_action.copy()
            velocity = np.abs(raw_action - previous_raw_action)
            calibrated = np.zeros(6, dtype=np.float64)
            for j, name in enumerate(JOINTS):
                cfg = calibration[name]
                bin_index = int(np.digitize(
                    velocity[j],
                    [cfg["velocity_q1"], cfg["velocity_q2"]],
                ))
                bin_index = max(0, min(2, bin_index))
                params = cfg["bins"][bin_index]
                calibrated[j] = (
                    raw_action[j] * float(params["scale"])
                    + float(params["bias"])
                )
            previous_raw_action = raw_action.copy()
            require(np.isfinite(calibrated).all(),
                    "CALIBRATED_ACT_ACTION_NONFINITE")

            # Build the exact 2054-D PPO observation from the same two views.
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
            ppo_obs = build_residual_observation(obs_frame)
            require(ppo_obs.shape == (2054,), "PPO_OBSERVATION_SHAPE_INVALID")
            require(np.isfinite(ppo_obs).all(), "PPO_OBSERVATION_NONFINITE")

            sampled = int(macro.needs_sample)
            if sampled:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                obs_tensor, _ = ppo.policy.obs_to_tensor(
                    ppo_obs.reshape(1, -1)
                )
                with torch.no_grad():
                    raw_ppo, _, _ = ppo.policy(
                        obs_tensor, deterministic=False
                    )
                if device.type == "cuda":
                    torch.cuda.synchronize()
                ppo_times.append(time.perf_counter() - t0)

                raw_ppo = raw_ppo.detach().cpu().numpy().reshape(6).astype(np.float32)
                require(np.isfinite(raw_ppo).all(), "PPO_ACTION_NONFINITE")
                normalized_ppo_new = np.clip(raw_ppo, -1.0, 1.0).astype(np.float32)
                macro.set_new_action(normalized_ppo_new)

            normalized_ppo = macro.next_frame()
            candidate = np.clip(
                normalized_ppo * residual_scale,
                -residual_limits,
                residual_limits,
            ).astype(np.float32)
            active_residual = candidate * float(ACTIVE_SCALE)
            final_action = calibrated + active_residual
            require(np.isfinite(final_action).all(), "FINAL_ACTION_NONFINITE")
            require(np.allclose(final_action, calibrated, atol=0.0, rtol=0.0),
                    "ZERO_ACTIVE_FUSION_FAILED")

            ctrl = act_to_mujoco(final_action)
            for i, name in enumerate(JOINTS):
                low, high = model.jnt_range[jids[i]]
                alo, ahi = model.actuator_ctrlrange[aids[i]]
                require(
                    ctrl[i] >= max(low, alo) - 1e-8
                    and ctrl[i] <= min(high, ahi) + 1e-8,
                    f"JOINT_LIMIT_VIOLATION_{name}",
                )

            physics_steps = PHYSICS_SCHEDULE[frame % 3]
            data.ctrl[aids] = ctrl
            frame_object_contact = False
            frame_robot_contact = False
            for _ in range(physics_steps):
                mujoco.mj_step(model, data)
                # Accumulate object contacts on every physics substep, not
                # merely once per 30-Hz control frame.
                for ci in range(data.ncon):
                    contact = data.contact[ci]
                    g1, g2 = int(contact.geom1), int(contact.geom2)
                    if g1 not in object_geom_ids and g2 not in object_geom_ids:
                        continue
                    frame_object_contact = True
                    object_contact_steps += 1
                    object_contact_events += 1
                    other_gid = g2 if g1 in object_geom_ids else g1
                    other_geom = mujoco.mj_id2name(
                        model, mujoco.mjtObj.mjOBJ_GEOM, other_gid
                    ) or f"geom_{other_gid}"
                    other_bid = int(model.geom_bodyid[other_gid])
                    other_body = mujoco.mj_id2name(
                        model, mujoco.mjtObj.mjOBJ_BODY, other_bid
                    ) or f"body_{other_bid}"
                    partner = f"{other_body}/{other_geom}"
                    contact_partner_steps[partner] = (
                        contact_partner_steps.get(partner, 0) + 1
                    )
                    # Contact force is expressed in the contact frame;
                    # component 0 is the normal component.
                    force6 = np.zeros(6, dtype=np.float64)
                    mujoco.mj_contactForce(model, data, ci, force6)
                    max_object_contact_normal_force = max(
                        max_object_contact_normal_force,
                        max(0.0, float(force6[0])),
                    )
                    # Robot links are non-world bodies. Exclude the object
                    # itself and static support/environment body names.
                    robot_tokens = (
                        "shoulder", "elbow", "wrist", "gripper",
                        "jaw", "so101", "arm", "link",
                    )
                    is_robot_body = any(
                        token in other_body.lower() for token in robot_tokens
                    )
                    if is_robot_body and other_bid != object_id:
                        frame_robot_contact = True
                        object_robot_contact_steps += 1

            total_physics_steps += physics_steps

            require(np.isfinite(data.qpos).all(), "MUJOCO_QPOS_NONFINITE")
            require(np.isfinite(data.qvel).all(), "MUJOCO_QVEL_NONFINITE")
            require(np.isfinite(data.ctrl).all(), "MUJOCO_CTRL_NONFINITE")

            object_xyz = data.xpos[object_id].copy()
            object_z_samples.append(float(object_xyz[2]))
            if float(object_xyz[2]) >= initial_object_z + 0.02:
                object_lift_frames += 1
            if frame_object_contact:
                object_contact_frames += 1
            if frame_robot_contact:
                object_robot_contact_frames += 1
            rows.append([
                frame, float(data.time), *state.tolist(),
                *raw_action.tolist(), *calibrated.tolist(),
                *normalized_ppo.tolist(), *candidate.tolist(),
                *active_residual.tolist(), *final_action.tolist(),
                *ctrl.tolist(), sampled, macro.decision_count,
                physics_steps, int(data.ncon), *object_xyz.tolist(),
                float(object_xyz[0] - initial_object_xyz[0]),
                float(object_xyz[1] - initial_object_xyz[1]),
                float(object_xyz[2] - initial_object_xyz[2]),
                int(frame_object_contact), int(frame_robot_contact),
                object_contact_steps, object_robot_contact_steps,
            ])

            if (frame + 1) % 5 == 0 or frame == total_frames - 1:
                print(
                    f"FRAME={frame + 1}/{total_frames}",
                    f"TIME={data.time:.3f}",
                    f"PPO_DECISIONS={macro.decision_count}",
                    "PASS",
                )
    finally:
        renderer.close()

    elapsed = time.perf_counter() - start
    expected_decisions = int(math.ceil(total_frames / HOLD_FRAMES))
    expected_sim_time = total_frames / CONTROL_HZ
    effective_hz = total_frames / float(data.time)
    require(macro.decision_count == expected_decisions,
            "PPO_MACRO_DECISION_COUNT_MISMATCH")
    require(abs(float(data.time) - expected_sim_time) <= 1e-9,
            "SIMULATION_TIME_MISMATCH")
    require(abs(effective_hz - CONTROL_HZ) < 1e-8,
            "SIMULATED_CONTROL_FREQUENCY_MISMATCH")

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
        + ["ppo_sampled", "ppo_decision_count", "physics_steps",
           "ncon", "object_x", "object_y", "object_z",
           "object_dx", "object_dy", "object_dz",
           "object_contact_this_frame", "robot_object_contact_this_frame",
           "cumulative_object_contact_physics_steps",
           "cumulative_robot_object_contact_physics_steps"]
    )
    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(rows)

    object_z_array = np.asarray(object_z_samples, dtype=np.float64)
    peak_lift_m = float(np.max(object_z_array) - initial_object_z)
    final_lift_m = float(object_z_array[-1] - initial_object_z)
    tail_n = min(30, len(object_z_array))
    tail_lift_frames = int(np.sum(
        object_z_array[-tail_n:] >= initial_object_z + 0.02
    ))
    # These are transparent event indicators, not a trained success detector.
    lift_detected = bool(peak_lift_m >= 0.02)
    robot_contact_detected = bool(object_robot_contact_steps > 0)
    sustained_lift_detected = bool(tail_lift_frames >= max(1, int(0.8 * tail_n)))
    grasp_success_claimed = bool(
        lift_detected and robot_contact_detected and sustained_lift_detected
    )
    report = {
        "stage": "B407.43.3.5.20",
        "status": "PASS",
        "execution_pass": True,
        "grasp_success_claimed": grasp_success_claimed,
        "grasp_success_thresholds": {
            "peak_lift_m_min": 0.02,
            "tail_window_control_frames": tail_n,
            "tail_lift_fraction_min": 0.8,
            "requires_robot_object_contact": True,
            "note": "Heuristic event flags only; inspect video/contact geometry before treating as validated grasp success."
        },
        "object_body": "b386_object",
        "object_geom_ids": sorted(object_geom_ids),
        "initial_object_xyz_m": initial_object_xyz.tolist(),
        "final_object_xyz_m": data.xpos[object_id].tolist(),
        "peak_object_lift_m": peak_lift_m,
        "final_object_lift_m": final_lift_m,
        "lift_detected_20mm": lift_detected,
        "sustained_lift_last_30_frames": sustained_lift_detected,
        "tail_lift_frames": tail_lift_frames,
        "object_contact_physics_steps": object_contact_steps,
        "robot_object_contact_physics_steps": object_robot_contact_steps,
        "object_contact_control_frames": int(sum(
            1 for r in rows if r[-4]
        )),
        "robot_object_contact_control_frames": int(sum(
            1 for r in rows if r[-3]
        )),
        "max_object_contact_normal_force_n": max_object_contact_normal_force,
        "contact_partner_physics_steps": contact_partner_steps,
        "frames": total_frames,
        "control_hz_simulated": effective_hz,
        "target_control_hz": CONTROL_HZ,
        "mujoco_timestep": float(model.opt.timestep),
        "physics_steps": total_physics_steps,
        "simulation_time": float(data.time),
        "wall_clock_seconds": elapsed,
        "wall_clock_control_fps": total_frames / elapsed,
        "act_inference": finite_stats(act_times),
        "ppo_inference": finite_stats(ppo_times),
        "ppo_macro_hold_frames": HOLD_FRAMES,
        "ppo_decisions": macro.decision_count,
        "ppo_observation_dimension": 2054,
        "ppo_action_dimension": 6,
        "act_action_dimension": 6,
        "mapping_offsets_deg": dict(zip(JOINTS, offsets.tolist())),
        "ep00_initial_roundtrip_max_error": initial_error,
        "all_values_finite": True,
        "all_joint_and_actuator_limits_respected": True,
        "zero_active_fusion": True,
        "active_scale": float(ACTIVE_SCALE),
        "hardware_connected": False,
        "torque_enable": False,
        "csv": str(csv_path),
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n========== FINAL ==========")
    print("ACT OFFICIAL PROCESSORS: PASS")
    print("ACT INFERENCE: PASS")
    print("CALIBRATION: PASS (CANDIDATE; NOT INDEPENDENTLY TESTED)")
    print("PPO 2054 -> 6: PASS")
    print("PPO MACRO HOLD: PASS")
    print("ZERO ACTIVE FUSION: PASS")
    print("JOINT / ACTUATOR LIMITS: PASS")
    print("SIMULATION CONTROL HZ:", effective_hz)
    print("PPO DECISIONS:", macro.decision_count)
    print("SIMULATION TIME:", float(data.time))
    print("CSV:", csv_path)
    print("REPORT:", report_path)
    print("OBJECT CONTACT PHYSICS STEPS:", object_contact_steps)
    print("ROBOT-OBJECT CONTACT PHYSICS STEPS:", object_robot_contact_steps)
    print("PEAK OBJECT LIFT (MM):", peak_lift_m * 1000.0)
    print("FINAL OBJECT LIFT (MM):", final_lift_m * 1000.0)
    print("SUSTAINED LIFT LAST 30 FRAMES:", sustained_lift_detected)
    print("GRASP SUCCESS HEURISTIC:", grasp_success_claimed)
    print("STATUS: PASS (EXECUTION; GRASP RESULT REPORTED SEPARATELY)")
    print("\nSAFETY")
    print("ACTIVE_SCALE=0.0")
    print("HARDWARE_CONNECTED=FALSE")
    print("TORQUE_ENABLE=FALSE")
    print("SIMULATION_STEPPED=TRUE")


if __name__ == "__main__":
    main()
