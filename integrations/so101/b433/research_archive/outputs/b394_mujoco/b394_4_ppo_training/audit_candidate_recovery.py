import os
import sys
import json
from pathlib import Path

import mujoco
import numpy as np
from stable_baselines3 import PPO

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path.cwd()

ENV_DIR = ROOT / "outputs/b394_mujoco/b394_2_rl_env"
TRAIN_DIR = ROOT / "outputs/b394_mujoco/b394_4_ppo_training"
REWARD_DIR = ROOT / "outputs/b394_mujoco/b394_3_reward_validation"

for p in (ENV_DIR, TRAIN_DIR, REWARD_DIR):
    sys.path.insert(0, str(p))

from mujoco_residual_env import SO101MuJoCoResidualEnv
from reward_v3_wrapper import RewardV3Wrapper

model = PPO.load(
    str(TRAIN_DIR / "B394_4_1_PPO.zip"),
    device="cpu",
)

cases = [
    ("ZERO", 0.0),
    ("PPO25", 0.25),
    ("PPO100", 1.0),
]

positions = [
    ("X_PLUS_11", 11.0, 0.0),
    ("X_PLUS_12", 12.0, 0.0),
    ("X_MINUS_16", -16.0, 0.0),
]

results = []

for position_name, dx_mm, dy_mm in positions:
  for name, scale in cases:

    if name == "PPO25":
        continue

    env = RewardV3Wrapper(
        SO101MuJoCoResidualEnv()
    )

    obs, _ = env.reset(seed=42)

    base = env.unwrapped
    m = base.model
    d = base.data

    object_joint = mujoco.mj_name2id(
        m,
        mujoco.mjtObj.mjOBJ_JOINT,
        "b386_object_freejoint",
    )

    assert object_joint >= 0

    adr = int(m.jnt_qposadr[object_joint])

    d.qpos[adr] += dx_mm / 1000.0
    d.qpos[adr + 1] += dy_mm / 1000.0

    mujoco.mj_forward(m, d)

    obs = base._get_obs()

    first_dual_pose = None
    max_relative_drift_mm = 0.0

    positive_force_dual_frames = 0
    dual_frames = 0
    object_other_contact_frames = 0

    max_fixed_force_N = 0.0
    max_moving_force_N = 0.0

    total_reward = 0.0
    final_info = None

    for step in range(1400):

        if scale == 0.0:
            action = np.zeros(6, dtype=np.float32)
        else:
            action, _ = model.predict(
                obs,
                deterministic=True,
            )
            action = (
                np.asarray(action, dtype=np.float32)
                * scale
            )

        obs, reward, terminated, truncated, info = (
            env.step(action)
        )

        total_reward += float(reward)

        fixed_force = 0.0
        moving_force = 0.0
        object_other = False

        for ci in range(d.ncon):

            contact = d.contact[ci]

            if contact.dist > 0:
                continue

            a = int(contact.geom1)
            b = int(contact.geom2)

            if base.object_geom not in (a, b):
                continue

            other = (
                b if a == base.object_geom else a
            )

            geom_name = (
                mujoco.mj_id2name(
                    m,
                    mujoco.mjtObj.mjOBJ_GEOM,
                    other,
                ) or ""
            )

            force = np.zeros(6, dtype=np.float64)

            mujoco.mj_contactForce(
                m,
                d,
                ci,
                force,
            )

            normal_force = max(
                0.0,
                float(force[0]),
            )

            if geom_name.startswith("fixed_jaw"):
                fixed_force += normal_force

            elif geom_name.startswith("moving_jaw"):
                moving_force += normal_force

            elif other != base.table_geom:
                object_other = True

        if object_other:
            object_other_contact_frames += 1

        max_fixed_force_N = max(
            max_fixed_force_N,
            fixed_force,
        )

        max_moving_force_N = max(
            max_moving_force_N,
            moving_force,
        )

        if info["dual_contact"]:

            dual_frames += 1

            relative_pos, _ = env.relative_pose()

            if first_dual_pose is None:
                first_dual_pose = relative_pos.copy()

            drift_mm = float(
                np.linalg.norm(
                    relative_pos - first_dual_pose
                ) * 1000.0
            )

            max_relative_drift_mm = max(
                max_relative_drift_mm,
                drift_mm,
            )

            if (
                fixed_force > 1e-6
                and moving_force > 1e-6
            ):
                positive_force_dual_frames += 1

        final_info = info

        if terminated or truncated:
            break

    result = {
        "position": position_name,
        "dx_mm": dx_mm,
        "dy_mm": dy_mm,
        "strategy": name,
        "scale": scale,
        "reward": total_reward,
        "old_screen_pass": bool(
            final_info["episode_screen_pass"]
        ),
        "dual_frames": dual_frames,
        "positive_force_dual_frames": (
            positive_force_dual_frames
        ),
        "object_other_contact_frames": (
            object_other_contact_frames
        ),
        "max_relative_drift_mm": (
            max_relative_drift_mm
        ),
        "max_fixed_force_N": max_fixed_force_N,
        "max_moving_force_N": max_moving_force_N,
        "hold_ratio": float(
            final_info["hold_success_ratio"]
        ),
        "collision_frames": int(
            final_info["collision_frames"]
        ),
    }

    results.append(result)

    print(
        position_name,
        name,
        "OLD_PASS=", result["old_screen_pass"],
        "DUAL=", dual_frames,
        "FORCE_DUAL=", positive_force_dual_frames,
        "OTHER_CONTACT=",
        object_other_contact_frames,
        "DRIFT_MM=",
        round(max_relative_drift_mm, 4),
        "FIXED_FORCE_N=",
        round(max_fixed_force_N, 4),
        "MOVING_FORCE_N=",
        round(max_moving_force_N, 4),
        flush=True,
    )

    env.close()

path = TRAIN_DIR / "B394_6_4_RESULTS.json"

path.write_text(
    json.dumps(
        {
            "stage": "B394.6.4",
            "results": results,
            "strict_force_closure_verified": False,
            "active_scale": 0.0,
            "hardware_connected": False,
            "torque_enable": False,
        },
        indent=2,
    )
)

print()
print("=" * 70)
print("B394.6.4 CANDIDATE RECOVERY AUDIT")
print("=" * 70)

for r in results:
    print(
        r["position"],
        r["strategy"],
        "OLD_PASS=", r["old_screen_pass"],
        "DUAL=", r["dual_frames"],
        "FORCE_DUAL=",
        r["positive_force_dual_frames"],
        "OTHER_CONTACT=",
        r["object_other_contact_frames"],
        "DRIFT_MM=",
        round(r["max_relative_drift_mm"], 4),
        "FIXED_FORCE_N=",
        round(r["max_fixed_force_N"], 4),
        "MOVING_FORCE_N=",
        round(r["max_moving_force_N"], 4),
    )

print("STRICT_FORCE_CLOSURE_VERIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", path)
print("B394.6.4 COMPLETE")
