import os
import numpy as np

from gymnasium.utils.env_checker import check_env
from mujoco_residual_env import SO101MuJoCoResidualEnv

assert os.environ.get("ACTIVE_SCALE") == "0.0"

env = SO101MuJoCoResidualEnv()

print("=" * 70)
print("B394.2.3C GYMNASIUM ENVIRONMENT TEST")
print("=" * 70)

print("OBSERVATION_SPACE:", env.observation_space)
print("ACTION_SPACE:", env.action_space)

check_env(
    env,
    skip_render_check=True,
)

obs, info = env.reset(seed=42)

assert obs.shape == (18,)
assert np.isfinite(obs).all()

total_reward = 0.0
steps = 0

while True:
    action = np.zeros(
        6,
        dtype=np.float32,
    )

    obs, reward, terminated, truncated, info = (
        env.step(action)
    )

    assert obs.shape == (18,)
    assert np.isfinite(obs).all()
    assert np.isfinite(reward)

    total_reward += reward
    steps += 1

    if terminated or truncated:
        break

assert steps == 1400

print("STEPS:", steps)
print("OBSERVATION_SHAPE:", obs.shape)
print("TOTAL_REWARD:", round(total_reward, 6))
print(
    "FINAL_OBJECT_DZ_MM:",
    round(info["object_dz_mm"], 6)
)
print(
    "FINAL_CLEARANCE_MM:",
    round(info["clearance_mm"], 6)
)
print("FINAL_DUAL_CONTACT:", info["dual_contact"])
print("FINAL_TABLE_FREE:", info["table_free"])
print(
    "FINAL_UNEXPECTED_CONTACTS:",
    info["unexpected_contacts"]
)

print("\n========== SUMMARY ==========")
print("GYMNASIUM_INTERFACE_PASS: True")
print("ZERO_RESIDUAL_EPISODE_PASS: True")
print("PPO_TRAINING_STARTED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("B394.2.3C COMPLETE")

env.close()
