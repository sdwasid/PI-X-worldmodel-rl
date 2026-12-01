import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(
    0,
    str(Path(__file__).resolve().parent),
)

from so101_mujoco_env import SO101MuJoCoEnv

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs/b386_mujoco")

SCENE = ROOT / (
    "b386_9_84/scene_v15_shifted_wall/"
    "scene_b386_act70_visual_v15_shifted_wall.xml"
)

OUT = ROOT / "b386_9_97"
OUT.mkdir(parents=True, exist_ok=True)

env = SO101MuJoCoEnv(
    scene=SCENE,
    frame_skip=7,
    max_steps=30,
)

print("========== B386.9.97 ENV TEST ==========")

# 1. reset()返回有效观测。
obs1, info1 = env.reset()

assert obs1.shape == (8,)
assert np.isfinite(obs1).all()

print("RESET_OBSERVATION: PASS")

# 2. 重置必须可重复。
obs2, _ = env.reset()

assert np.allclose(obs1, obs2)

print("DETERMINISTIC_RESET: PASS")

# 3. 无效动作应拒绝。
for invalid in (
    np.zeros(6),
    np.ones(5) * 2,
    np.array([np.nan, 0, 0, 0, 0]),
    np.array([np.inf, 0, 0, 0, 0]),
):
    try:
        env.step(invalid)
    except ValueError:
        pass
    else:
        raise AssertionError(
            "INVALID_ACTION_ACCEPTED"
        )

print("INVALID_ACTION_REJECTION: PASS")

# 4. 执行30个纯仿真决策步。
trace = []

for i in range(30):
    action = np.zeros(5, dtype=float)

    obs, reward, terminated, truncated, info = (
        env.step(action)
    )

    assert obs.shape == (8,)
    assert np.isfinite(obs).all()
    assert np.isfinite(reward)

    assert terminated is False
    assert info["physical_success_verified"] is False

    trace.append({
        "step": i + 1,
        "reward": reward,
        "object_xyz": obs[-3:].tolist(),
        "dual_contact": info["dual_contact"],
        "collision_steps": info["collision_steps"],
        "reward_components": info[
            "reward_components"
        ],
    })

    if i < 29:
        assert truncated is False
    else:
        assert truncated is True

print("PHYSICS_STEP_EXECUTION: PASS")
print("OBSERVATION_FINITE: PASS")
print("REWARD_FINITE: PASS")
print("TIME_LIMIT_TRUNCATION: PASS")

# 5. 超过最大决策步，必须拒绝继续执行。
try:
    env.step(np.zeros(5))
except RuntimeError:
    pass
else:
    raise AssertionError(
        "EPISODE_LIMIT_NOT_ENFORCED"
    )

print("EPISODE_LIMIT_GUARD: PASS")

# 6. 再次reset()后可以重新运行。
reset_obs, _ = env.reset()

assert np.allclose(reset_obs, obs1)

print("RESET_AFTER_EPISODE: PASS")

report = {
    "stage": "B386.9.97",
    "scene": str(SCENE),
    "observation_shape": [8],
    "action_shape": [5],
    "frame_skip": 7,
    "tested_decision_steps": 30,
    "tests": {
        "reset_observation": True,
        "deterministic_reset": True,
        "invalid_action_rejection": True,
        "physics_step_execution": True,
        "finite_observation": True,
        "finite_reward": True,
        "time_limit_truncation": True,
        "episode_limit_guard": True,
        "reset_after_episode": True,
    },
    "trace": trace,
    "reward_training_ready": False,
    "final_act_residual_interface_ready": False,
    "physical_success_verified": False,
    "ppo_training": False,
    "real_robot_connection": False,
    "active_scale": 0.0,
}

path = OUT / "environment_smoke_report.json"

path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8",
)

print("\n========== FINAL VERDICT ==========")
print("MUJOCO_ENV_CREATED: YES")
print("RESET_INTERFACE: PASS")
print("STEP_INTERFACE: PASS")
print("COLLISION_OBSERVATION: ENABLED")
print("REWARD_INTEGRATION: ENABLED")
print("SUCCESS_DETECTOR: NOT_IMPLEMENTED")
print("ACT_RESIDUAL_ACTION_INTERFACE: NOT_IMPLEMENTED")
print("PPO_TRAINING_READY: NO")
print("PPO_TRAINING: NO")

print("\n========== SAFETY ==========")
print("ORIGINAL_XML_MODIFIED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")
print("REPORT:", path)
print("B386_9_97_COMPLETE")
