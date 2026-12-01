import os
import sys
import json
from pathlib import Path
from datetime import datetime

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path.cwd()
OUT = ROOT / "outputs/b386_mujoco"

sys.path.insert(0, str(OUT.resolve()))

from b386_act_ppo_joint_env import B386ACTPPOEnv

JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

NUM_STEPS = 30
EPS = 1e-5

print("========== B386.8.45 ACT CLIPPING AUDIT ==========")
print("ACTIVE_SCALE:", os.environ["ACTIVE_SCALE"])
print("REQUESTED_STEPS:", NUM_STEPS)
print("PPO_RESIDUAL: ALL_ZERO")

env = None
records = []

try:
    env = B386ACTPPOEnv(max_steps=NUM_STEPS)

    # 本轮明确禁用仿真残差。
    env.sim_residual_scale = 0.0

    model = env.model

    aids = []

    for name in JOINTS:
        aid = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_ACTUATOR,
            name,
        )

        assert aid >= 0, name
        aids.append(int(aid))

    assert len(set(aids)) == 6

    obs, reset_info = env.reset(seed=42)

    print("DEVICE:", env.device)
    print("OBS_SHAPE:", np.asarray(obs).shape)
    print("ACTION_SPACE:", env.action_space.shape)

    zero_residual = np.zeros(
        6, dtype=np.float32
    )

    assert env.action_space.contains(zero_residual)

    for step in range(NUM_STEPS):

        (
            obs,
            reward,
            terminated,
            truncated,
            info,
        ) = env.step(zero_residual)

        act = np.asarray(
            info["act_action"],
            dtype=np.float64,
        )

        ctrl = np.asarray(
            info["base_ctrl"],
            dtype=np.float64,
        )

        assert act.shape == (6,)
        assert ctrl.shape == (model.nu,)
        assert np.isfinite(act).all()
        assert np.isfinite(ctrl).all()

        assert np.allclose(
            np.asarray(info["ppo_residual"]),
            zero_residual,
        ), "NONZERO_RESIDUAL_DETECTED"

        # 还原适配器进行截断前的 MuJoCo 目标。
        requested = np.zeros(
            6, dtype=np.float64
        )

        requested[:5] = np.deg2rad(
            act[:5]
        )

        grip_aid = aids[5]

        grip_low, grip_high = (
            model.actuator_ctrlrange[grip_aid]
        )

        requested[5] = (
            grip_low
            + np.clip(act[5], 0, 100)
            / 100
            * (grip_high - grip_low)
        )

        errors_deg = []
        clipped = []

        for j, aid in enumerate(aids):
            executed_target = float(ctrl[aid])
            error_rad = (
                requested[j] - executed_target
            )

            error_deg = abs(
                float(np.rad2deg(error_rad))
            )

            errors_deg.append(error_deg)

            clipped.append(
                error_deg > 0.001
            )

        row = {
            "step": step + 1,
            "act_action": act.tolist(),
            "requested_rad": requested.tolist(),
            "base_ctrl": ctrl.tolist(),
            "clip_error_deg": errors_deg,
            "clipped": clipped,
            "any_clipped": bool(any(clipped)),
            "reward": float(reward),
            "terminated": bool(terminated),
            "truncated": bool(truncated),
        }

        records.append(row)

        print(
            f"STEP={step + 1:02d}",
            "WRIST_ACT_DEG=",
            round(float(act[3]), 3),
            "SHOULDER_ACT_DEG=",
            round(float(act[1]), 3),
            "GRIP_ACT=",
            round(float(act[5]), 3),
            "CLIPPED=",
            [
                JOINTS[j]
                for j in range(6)
                if clipped[j]
            ],
            "MAX_ERROR_DEG=",
            round(max(errors_deg), 4),
        )

        if terminated or truncated:
            print(
                "EPISODE_ENDED_AT_STEP:",
                step + 1,
            )
            break

    assert records, "NO_ACT_STEPS"

    n = len(records)

    any_count = sum(
        r["any_clipped"]
        for r in records
    )

    print("\n========== B386.8.45 FINAL REPORT ==========")

    print("ACT_INFERENCE_STEPS:", n)

    print(
        "ANY_JOINT_CLIPPED_STEPS:",
        any_count,
    )

    print(
        "ANY_JOINT_CLIPPED_PERCENT:",
        round(100 * any_count / n, 3),
    )

    for j, name in enumerate(JOINTS):

        count = sum(
            r["clipped"][j]
            for r in records
        )

        errors = np.array([
            r["clip_error_deg"][j]
            for r in records
        ])

        act_values = np.array([
            r["act_action"][j]
            for r in records
        ])

        print(
            "JOINT:", name,
            "CLIPPED_STEPS:", count,
            "CLIPPED_PCT:",
            round(100 * count / n, 3),
            "MAX_CLIP_ERROR_DEG:",
            round(float(errors.max()), 4),
            "ACT_MIN_MAX:",
            np.round(
                [act_values.min(), act_values.max()],
                4,
            ).tolist(),
        )

    report = {
        "stage": "B386.8.45",
        "steps": n,
        "any_clipped_count": any_count,
        "any_clipped_pct": 100 * any_count / n,
        "records": records,
        "simulation_only": True,
        "active_scale": 0.0,
        "sim_residual_scale": 0.0,
        "ppo_training": False,
        "act_autonomous_grasp_verified": False,
    }

    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    path = (
        OUT
        / f"b386_8_45_act_clipping_{stamp}.json"
    )

    with path.open("x", encoding="utf-8") as f:
        json.dump(
            report,
            f,
            indent=2,
            ensure_ascii=False,
        )

    print("REPORT_SAVED:", path)

    print("\n===== SAFETY =====")
    print("ACTIVE_SCALE: 0.0")
    print("SIM_RESIDUAL_SCALE: 0.0")
    print("PPO_RESIDUAL: ALL_ZERO")
    print("SIMULATION_ONLY: YES")
    print("ACT_WEIGHTS_MODIFIED: NO")
    print("MUJOCO_XML_MODIFIED: NO")
    print("REAL_ROBOT_CONNECTION: NO")
    print("TORQUE_ENABLE: NO")

    print("\nB386_8_45_COMPLETE")

finally:
    if env is not None:
        env.close()
