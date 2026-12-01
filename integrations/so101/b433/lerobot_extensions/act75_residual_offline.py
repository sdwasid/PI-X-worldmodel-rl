import numpy as np
import torch

from stable_baselines3 import PPO

from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies import get_policy_class, make_pre_post_processors
from lerobot.rollout.inference.sync import SyncInferenceEngine


MODEL_PATH = (
    "/home/pc-workzl/Downloads/lerobot061-src/"
    "outputs/baselines/act75_stable"
)

DATASET_ROOT = (
    "/home/pc-workzl/.cache/huggingface/lerobot/local/"
    "so101_pick_place_left_to_right_final75"
)

PPO_PATH = (
    "/home/pc-workzl/Downloads/lerobot061-src/"
    "outputs/residual_ppo_smoke"
)

TASK = "Move the tissue from the left container to the right container"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

RESIDUAL_SCALE = np.array(
    [0.5, 2.0, 1.0, 0.5, 0.3, 0.5],
    dtype=np.float32,
)

# final75 的 q01 / q99
ACTION_LOW = np.array(
    [-39.1767, -91.0228, -29.2647, 72.4392, 4.9571, 21.0822],
    dtype=np.float32,
)

ACTION_HIGH = np.array(
    [-3.9581, 34.2515, 40.5736, 98.3882, 16.8639, 54.8239],
    dtype=np.float32,
)


print("===== LOAD DATASET =====")

dataset = LeRobotDataset(
    repo_id="local/so101_pick_place_left_to_right_final75",
    root=DATASET_ROOT,
)

sample = dataset[0]

action_names = list(dataset.meta.features["action"]["names"])

print("episodes:", dataset.num_episodes)
print("action_names:", action_names)


print("\n===== LOAD ACT75 =====")

policy_cfg = PreTrainedConfig.from_pretrained(MODEL_PATH)

policy_cls = get_policy_class(policy_cfg.type)

policy = policy_cls.from_pretrained(
    MODEL_PATH,
    config=policy_cfg,
)

policy = policy.to(DEVICE)
policy.eval()

print("policy_type:", policy_cfg.type)
print("device:", DEVICE)


print("\n===== LOAD PROCESSORS =====")

preprocessor, postprocessor = make_pre_post_processors(
    policy_cfg=policy_cfg,
    pretrained_path=MODEL_PATH,
    pretrained_revision=getattr(
        policy_cfg,
        "pretrained_revision",
        None,
    ),
    dataset_stats=dataset.meta.stats,
    preprocessor_overrides={
        "device_processor": {
            "device": DEVICE,
        },
    },
)


print("\n===== BUILD REAL OBSERVATION =====")

obs_frame = {}

for key, value in sample.items():
    if not key.startswith("observation."):
        continue

    if torch.is_tensor(value):
        value = value.detach().cpu()

        # Dataset images are CHW tensors.
        # Real robot observations use HWC numpy arrays.
        if key.startswith("observation.images.") and value.ndim == 3:
            value = value.permute(1, 2, 0)

        value = value.numpy()

    obs_frame[key] = value

print("observation keys:", list(obs_frame.keys()))


print("\n===== REAL ACT75 INFERENCE =====")

engine = SyncInferenceEngine(
    policy=policy,
    preprocessor=preprocessor,
    postprocessor=postprocessor,
    dataset_features=dataset.meta.features,
    ordered_action_keys=action_names,
    task=TASK,
    device=DEVICE,
    robot_type="so101_follower",
)

if hasattr(policy, "reset"):
    policy.reset()

act_tensor = engine.get_action(obs_frame)

if act_tensor is None:
    raise RuntimeError("ACT75 returned no action")

act_action = act_tensor.detach().cpu().numpy().astype(np.float32)

print("ACT75 action:", act_action)
print("shape:", act_action.shape)


print("\n===== PPO RESIDUAL =====")

ppo = PPO.load(
    PPO_PATH,
    device="cpu",
)

state = sample["observation.state"]

if torch.is_tensor(state):
    state = state.detach().cpu().numpy()

state = np.asarray(state, dtype=np.float32)

# 这里只是给 smoke PPO 提供 [-1,1] 输入。
# 这个 PPO 目前还没有经过真机 reward 训练。
ppo_obs = np.clip(
    state / 100.0,
    -1.0,
    1.0,
).astype(np.float32)

ppo_action, _ = ppo.predict(
    ppo_obs,
    deterministic=True,
)

ppo_action = np.asarray(
    ppo_action,
    dtype=np.float32,
)

ppo_action = np.clip(
    ppo_action,
    -1.0,
    1.0,
)

residual = ppo_action * RESIDUAL_SCALE

print("PPO normalized action:", ppo_action)
print("PPO residual:", residual)


print("\n===== ACT75 + PPO =====")

merged_action = act_action + residual

safe_action = np.clip(
    merged_action,
    ACTION_LOW,
    ACTION_HIGH,
)

print("merged action:", merged_action)
print("safe final action:", safe_action)


print("\n===== SAFETY CHECK =====")

residual_ok = np.all(
    np.abs(residual)
    <= RESIDUAL_SCALE + 1e-6
)

bounds_ok = np.all(
    (safe_action >= ACTION_LOW)
    & (safe_action <= ACTION_HIGH)
)

print("residual_within_limits:", residual_ok)
print("final_action_within_bounds:", bounds_ok)

if not residual_ok:
    raise RuntimeError("Residual safety limit violated")

if not bounds_ok:
    raise RuntimeError("Final action bounds violated")

print("\nREAL ACT75 + PPO OFFLINE TEST PASSED")
print("NO ACTION WAS SENT TO THE ROBOT")
