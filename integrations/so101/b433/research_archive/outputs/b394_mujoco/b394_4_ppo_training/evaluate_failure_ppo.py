import os
import sys
import json
from pathlib import Path

import numpy as np
import mujoco
from stable_baselines3 import PPO

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path.cwd()

ENV_DIR = ROOT / "outputs/b394_mujoco/b394_2_rl_env"
TRAIN_DIR = ROOT / "outputs/b394_mujoco/b394_4_ppo_training"
REWARD_DIR = ROOT / "outputs/b394_mujoco/b394_3_reward_validation"

for p in [ENV_DIR, TRAIN_DIR, REWARD_DIR]:
    sys.path.insert(0, str(p))

from mujoco_residual_env import SO101MuJoCoResidualEnv
from reward_v3_wrapper import RewardV3Wrapper

model = PPO.load(
    str(TRAIN_DIR / "B394_4_1_PPO.zip"),
    device="cpu",
)

cases = [
    ("Y_MINUS_10", 0.0, -10.0),
    ("X_PLUS_15", 15.0, 0.0),
    ("X_MINUS_20", -20.0, 0.0),
    ("X_PLUS_20", 20.0, 0.0),
    ("X_MINUS_30", -30.0, 0.0),
]

strategies = [
    ("ZERO", 0.0),
    ("PPO25", 0.25),
    ("PPO100", 1.0),
]

results = []

for case_name, dx_mm, dy_mm in cases:

    for strategy_name, scale in strategies:

        env = RewardV3Wrapper(
            SO101MuJoCoResidualEnv()
        )

        obs, _ = env.reset(seed=42)

        base = env.unwrapped
        m = base.model
        d = base.data

        object_id = mujoco.mj_name2id(
            m,
            mujoco.mjtObj.mjOBJ_BODY,
            "b386_object",
        )

        joint_id = mujoco.mj_name2id(
            m,
            mujoco.mjtObj.mjOBJ_JOINT,
            "b386_object_freejoint",
        )

        assert object_id >= 0
        assert joint_id >= 0

        adr = int(m.jnt_qposadr[joint_id])

        assert int(m.jnt_type[joint_id]) == int(
            mujoco.mjtJoint.mjJNT_FREE
        )

        # Change the object free-joint position.
        d.qpos[adr] += dx_mm / 1000.0
        d.qpos[adr + 1] += dy_mm / 1000.0

        mujoco.mj_forward(m, d)

        initial_clearance_mm = float(
            base._clearance_mm()
        )

        initial_object_z = float(
            d.xpos[object_id, 2]
        )

        print(
            "INITIALIZATION",
            case_name,
            strategy_name,
            "CLEARANCE_MM=",
            round(initial_clearance_mm, 4),
            "OBJECT_Z=",
            round(initial_object_z, 6),
            flush=True,
        )

        # Rebuild observation from the modified state.
        # The environment's own observation method is required.
        obs_method = getattr(base, "_get_obs", None)

        if obs_method is None:
            obs_method = getattr(base, "_get_observation", None)

        if obs_method is None:
            raise RuntimeError(
                "OBSERVATION_BUILDER_NOT_FOUND: "
                "inspect environment observation method"
            )

        obs = obs_method()

        # Verify the actual world-space displacement.
        actual_xyz = d.xpos[object_id].copy()

        expected_xy = np.array([
            0.2728 + dx_mm / 1000.0,
            0.1676 + dy_mm / 1000.0,
        ])

        assert np.allclose(
            actual_xyz[:2],
            expected_xy,
            atol=1e-5,
        ), "OBJECT_PERTURBATION_MISMATCH"

        total_reward = 0.0
        final_info = None

        for step in range(1400):

            if scale == 0.0:
                action = np.zeros(
                    6,
                    dtype=np.float32,
                )
            else:
                action, _ = model.predict(
                    obs,
                    deterministic=True,
                )

                action = (
                    np.asarray(
                        action,
                        dtype=np.float32,
                    ) * scale
                )

            obs, reward, terminated, truncated, info = (
                env.step(action)
            )

            total_reward += float(reward)
            final_info = info

            if terminated or truncated:
                break

        result = {
            "case": case_name,
            "dx_mm": dx_mm,
            "dy_mm": dy_mm,
            "strategy": strategy_name,
            "scale": scale,
            "reward": total_reward,
            "object_dz_mm": float(
                final_info["object_dz_mm"]
            ),
            "clearance_mm": float(
                final_info["clearance_mm"]
            ),
            "hold_ratio": float(
                final_info["hold_success_ratio"]
            ),
            "collision_frames": int(
                final_info["collision_frames"]
            ),
            "slip_mm": float(
                final_info["max_slip_mm"]
            ),
            "rotation_deg": float(
                final_info["max_rotation_deg"]
            ),
            "screen_pass": bool(
                final_info["episode_screen_pass"]
            ),
        }

        results.append(result)

        print(
            case_name,
            strategy_name,
            "REWARD=", round(total_reward, 3),
            "DZ=", round(result["object_dz_mm"], 3),
            "HOLD=", round(result["hold_ratio"], 3),
            "COLLISION=", result["collision_frames"],
            "PASS=", result["screen_pass"],
            flush=True,
        )

        env.close()

# Compare each strategy with ZERO at the same position.
comparisons = []

for case_name, _, _ in cases:

    group = [
        r for r in results
        if r["case"] == case_name
    ]

    zero = next(
        r for r in group
        if r["strategy"] == "ZERO"
    )

    for r in group:

        if r["strategy"] == "ZERO":
            continue

        comparisons.append({
            "case": case_name,
            "strategy": r["strategy"],
            "reward_delta": (
                r["reward"] - zero["reward"]
            ),
            "zero_pass": zero["screen_pass"],
            "ppo_pass": r["screen_pass"],
            "new_success": (
                not zero["screen_pass"]
                and r["screen_pass"]
            ),
            "regression": (
                zero["screen_pass"]
                and not r["screen_pass"]
            ),
        })

report = {
    "stage": "B394.6.2",
    "results": results,
    "comparisons": comparisons,
    "ppo_improvement_verified": False,
    "active_scale": 0.0,
    "hardware_connected": False,
    "torque_enable": False,
}

path = TRAIN_DIR / "B394_6_2_RESULTS.json"

path.write_text(
    json.dumps(report, indent=2)
)

print()
print("=" * 70)
print("B394.6.2 PPO FAILURE BOUNDARY")
print("=" * 70)

for strategy_name, _ in strategies:

    subset = [
        r for r in results
        if r["strategy"] == strategy_name
    ]

    passes = sum(
        r["screen_pass"]
        for r in subset
    )

    print(
        strategy_name,
        "PASS=", f"{passes}/{len(subset)}",
        "MEAN_REWARD=", round(
            float(np.mean([
                r["reward"] for r in subset
            ])),
            4,
        ),
    )

for strategy_name in ["PPO25", "PPO100"]:

    subset = [
        c for c in comparisons
        if c["strategy"] == strategy_name
    ]

    print(
        strategy_name,
        "NEW_SUCCESS=",
        sum(c["new_success"] for c in subset),
        "REGRESSION=",
        sum(c["regression"] for c in subset),
    )

print("PPO_IMPROVEMENT_VERIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", path)
print("B394.6.2 COMPLETE")
