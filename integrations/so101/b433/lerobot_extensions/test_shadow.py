import numpy as np
from lerobot.rollout.shadow_residual import log_shadow_residual

obs = {
    "observation.state": np.zeros(6, dtype=np.float32)
}

act = {
    "shoulder_pan.pos": -19.9,
    "shoulder_lift.pos": -15.67,
    "elbow_flex.pos": -5.65,
    "wrist_flex.pos": 86.99,
    "wrist_roll.pos": 11.16,
    "gripper.pos": 43.39,
}

r = log_shadow_residual(obs, act)

print("shadow_residual =", r)
print("SHADOW TEST PASSED")
