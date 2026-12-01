from pathlib import Path
import torch
import numpy as np

from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors

ACT_PATH = (
    Path.home()
    / "Downloads/lerobot061-src/outputs/"
    / "act_so101_left_to_right_75_20k/checkpoints/"
    / "020000/pretrained_model"
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 60)
print("B407.43.3.5.17 OFFICIAL PROCESSOR TEST")
print("=" * 60)

assert ACT_PATH.exists()

# 1. Load frozen ACT
policy = ACTPolicy.from_pretrained(str(ACT_PATH))
policy.eval()
policy.to(device)

print("ACT LOAD: PASS")

# 2. Load official processors
preprocessor, postprocessor = make_pre_post_processors(
    policy_cfg=policy.config,
    pretrained_path=ACT_PATH,
)

print("PREPROCESSOR LOAD: PASS")
print("POSTPROCESSOR LOAD: PASS")

# 3. Construct synthetic observation
raw_obs = {
    "observation.state": torch.zeros(6, dtype=torch.float32),
    "observation.images.front": torch.zeros(
        3, 480, 640, dtype=torch.float32
    ),
    "observation.images.wrist": torch.zeros(
        3, 480, 640, dtype=torch.float32
    ),
}

# 4. Official preprocessing
with torch.inference_mode():
    obs = preprocessor(raw_obs)

print("\n========== PREPROCESSOR OUTPUT ==========")

for key, value in obs.items():
    if isinstance(value, torch.Tensor):
        print(
            key,
            "SHAPE:", tuple(value.shape),
            "DEVICE:", value.device,
            "FINITE:", bool(torch.isfinite(value).all()),
        )

assert obs["observation.state"].shape == (1, 6)
assert obs["observation.images.front"].shape == (1, 3, 480, 640)
assert obs["observation.images.wrist"].shape == (1, 3, 480, 640)

print("OBSERVATION PIPELINE: PASS")

# 5. ACT inference
with torch.inference_mode():
    normalized_action = policy.select_action(obs)

assert normalized_action.shape == (1, 6)
assert torch.isfinite(normalized_action).all()

print("\nNORMALIZED ACTION:", normalized_action)

# 6. Official action postprocessing
with torch.inference_mode():
    action = postprocessor(normalized_action)

if isinstance(action, dict):
    action = action["action"]

if isinstance(action, torch.Tensor):
    action = action.detach().cpu().numpy()

action = np.asarray(action).reshape(-1)

assert action.shape == (6,)
assert np.isfinite(action).all()

print("\nUNNORMALIZED ACTION:", action)

print("\n========== FINAL ==========")
print("ACT: PASS")
print("PREPROCESSOR: PASS")
print("POSTPROCESSOR: PASS")
print("ACTION SHAPE: PASS")
print("FINITE ACTION: PASS")
print("PHYSICS STEP: FALSE")
print("HARDWARE CONNECTED: FALSE")
print("ACTIVE_SCALE: 0.0")
print("STATUS: PASS")
