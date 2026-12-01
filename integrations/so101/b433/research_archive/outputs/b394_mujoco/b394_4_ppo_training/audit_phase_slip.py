import os
import sys
import json
from pathlib import Path

import mujoco
import numpy as np
from stable_baselines3 import PPO

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path.cwd()
BASE = ROOT / "outputs/b394_mujoco"
TRAIN = BASE / "b394_4_ppo_training"

for p in (
    BASE / "b394_2_rl_env",
    BASE / "b394_3_reward_validation",
    TRAIN,
):
    sys.path.insert(0, str(p))

from mujoco_residual_env import SO101MuJoCoResidualEnv
from reward_v3_wrapper import RewardV3Wrapper

model = PPO.load(
    str(TRAIN / "B394_4_1_PPO.zip"),
    device="cpu",
)

positions = [
    ("X_PLUS_11", 11.0, 0.0),
    ("X_PLUS_12", 12.0, 0.0),
    ("X_MINUS_16", -16.0, 0.0),
]

strategies = [
    ("ZERO", 0.0),
    ("PPO100", 1.0),
]

phases = {
    "closure": (1, 800),
    "lift": (801, 1200),
    "hold": (1201, 1400),
}

results = []

for position, dx, dy in positions:
    for strategy, scale in strategies:

        env = RewardV3Wrapper(
            SO101MuJoCoResidualEnv()
        )

        obs, _ = env.reset(seed=42)

        base = env.unwrapped
        m = base.model
        d = base.data

        jid = mujoco.mj_name2id(
            m,
            mujoco.mjtObj.mjOBJ_JOINT,
            "b386_object_freejoint",
        )

        assert jid >= 0

        adr = int(m.jnt_qposadr[jid])

        d.qpos[adr] += dx / 1000.0
        d.qpos[adr + 1] += dy / 1000.0

        mujoco.mj_forward(m, d)

        obs = base._get_obs()

        records = []

        for step in range(1400):

            if scale == 0:
                action = np.zeros(
                    6, dtype=np.float32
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

            pos, R = env.relative_pose()

            records.append({
                "step": step + 1,
                "relative_pos": pos.copy(),
                "dual": bool(info["dual_contact"]),
                "dz": float(info["object_dz_mm"]),
                "clearance": float(info["clearance_mm"]),
            })

            if terminated or truncated:
                break

        summary = {
            "position": position,
            "strategy": strategy,
            "old_pass": bool(
                info["episode_screen_pass"]
            ),
            "phases": {},
        }

        for phase, (start, end) in phases.items():

            part = [
                r for r in records
                if start <= r["step"] <= end
            ]

            if not part:
                continue

            reference = part[0]["relative_pos"]

            drift = [
                float(
                    np.linalg.norm(
                        r["relative_pos"] - reference
                    ) * 1000.0
                )
                for r in part
            ]

            dual_ratio = (
                sum(r["dual"] for r in part)
                / len(part)
            )

            summary["phases"][phase] = {
                "max_drift_mm": max(drift),
                "end_drift_mm": drift[-1],
                "dual_ratio": dual_ratio,
                "start_dz_mm": part[0]["dz"],
                "end_dz_mm": part[-1]["dz"],
            }

        results.append(summary)

        print()
        print(position, strategy,
              "OLD_PASS=", summary["old_pass"])

        for phase, data in summary["phases"].items():
            print(
                phase.upper(),
                "MAX_DRIFT_MM=",
                round(data["max_drift_mm"], 4),
                "END_DRIFT_MM=",
                round(data["end_drift_mm"], 4),
                "DUAL_RATIO=",
                round(data["dual_ratio"], 4),
                "DZ_START=",
                round(data["start_dz_mm"], 4),
                "DZ_END=",
                round(data["end_dz_mm"], 4),
            )

        env.close()

output = TRAIN / "B394_6_5_RESULTS.json"

output.write_text(
    json.dumps(
        {
            "stage": "B394.6.5",
            "results": results,
            "active_scale": 0.0,
            "hardware_connected": False,
            "torque_enable": False,
        },
        indent=2,
    )
)

print()
print("========== B394.6.5 SUMMARY ==========")
print("EVALUATIONS:", len(results))
print("RESULT_FILE:", output)
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("B394.6.5 COMPLETE")
