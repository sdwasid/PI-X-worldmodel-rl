from pathlib import Path
import json
import cv2
import numpy as np
import torch

# ACT 注册
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy

from lerobot.configs import PreTrainedConfig
from lerobot.policies import get_policy_class, make_pre_post_processors
from lerobot.inference.sync import SyncInferenceEngine

print("========== B407.12.42.5.4 START ==========")

ROOT = Path("/home/pc-workzl/Projects/SO101-ACT-Residual-PPO")
POLICY_DIR = Path(
    "/home/pc-workzl/Downloads/lerobot061-src/outputs/baselines/act75_stable"
)

OUT = ROOT / "outputs/b407_mujoco/b407_12/b407_12_42"
OUT.mkdir(parents=True, exist_ok=True)

# EP37真实初始状态
STATE = np.array([
    -14.505494,
    -59.868134,
    32.395603,
    97.978020,
    16.351648,
    50.212994
], dtype=np.float32)

# 四张固定图像
IMAGES = {
    "real_front": ROOT / "outputs/b407_mujoco/b407_12/b407_12_41/B407_12_41_EP37_FRAME000_front.png",
    "real_wrist": ROOT / "outputs/b407_mujoco/b407_12/b407_12_41/B407_12_41_EP37_FRAME000_wrist.png",
    "sim_front": ROOT / "outputs/b407_mujoco/b407_12/b407_12_41/B407_12_41_4_SIM_front.png",
    "sim_wrist": ROOT / "outputs/b407_mujoco/b407_12/b407_12_41/B407_12_41_4_SIM_wrist.png",
}

def load_rgb(path):
    assert path.is_file(), f"IMAGE_MISSING: {path}"
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    assert image is not None, f"IMAGE_READ_FAILED: {path}"
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    assert image.shape == (480, 640, 3), image.shape
    return np.ascontiguousarray(image)

images = {k: load_rgb(v) for k, v in IMAGES.items()}

print("IMAGES: PASS")
for name, image in images.items():
    print(name, image.shape, image.dtype)

# ACT配置
policy_cfg = PreTrainedConfig.from_pretrained(POLICY_DIR)
policy_class = get_policy_class(policy_cfg.type)

assert policy_cfg.type == "act"
assert policy_class is ACTPolicy

device = "cuda" if torch.cuda.is_available() else "cpu"

policy = policy_class.from_pretrained(
    POLICY_DIR,
    config=policy_cfg,
)
policy.to(device)
policy.eval()

preprocessor, postprocessor = make_pre_post_processors(
    policy_cfg=policy_cfg,
    pretrained_path=POLICY_DIR,
    pretrained_revision=None,
    dataset_stats=None,
    preprocessor_overrides={
        "device_processor": {"device": device}
    },
)

print("ACT MODEL: PASS")
print("DEVICE:", device)

ACTION_KEYS = [
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
]

FEATURES = {
    "observation.state": {
        "dtype": "float32",
        "shape": (6,),
    },
    "observation.images.front": {
        "dtype": "video",
        "shape": (3, 480, 640),
    },
    "observation.images.wrist": {
        "dtype": "video",
        "shape": (3, 480, 640),
    },
    "action": {
        "dtype": "float32",
        "shape": (6,),
        "names": ACTION_KEYS,
    },
}

engine = SyncInferenceEngine(
    policy=policy,
    preprocessor=preprocessor,
    postprocessor=postprocessor,
    dataset_features=FEATURES,
    ordered_action_keys=ACTION_KEYS,
    task="pick tissue from left box to right box",
    device=device,
    robot_type="so100_follower",
)

print("INFERENCE ENGINE: PASS")

# 四组图像消融
TESTS = {
    "A_REAL_REAL": ("real_front", "real_wrist"),
    "B_SIM_FRONT_REAL_WRIST": ("sim_front", "real_wrist"),
    "C_REAL_FRONT_SIM_WRIST": ("real_front", "sim_wrist"),
    "D_SIM_SIM": ("sim_front", "sim_wrist"),
}

results = {}

for name, (front_key, wrist_key) in TESTS.items():

    engine.reset()

    observation = {
        "observation.state": STATE.copy(),
        "observation.images.front": images[front_key].copy(),
        "observation.images.wrist": images[wrist_key].copy(),
    }

    with torch.no_grad():
        action = engine.get_action(observation)

    assert action is not None

    action = action.detach().cpu().numpy().reshape(-1)

    assert action.shape == (6,)
    assert np.isfinite(action).all()

    results[name] = action.tolist()

    print(f"\n{name}")
    print("ACTION_DTYPE:", action.dtype)
    action_float32 = action.astype(np.float32)
    assert np.isfinite(action_float32).all()
    print("ACTION:", np.round(action_float32, 5))

# 差异分析
reference = np.asarray(results["A_REAL_REAL"])

print("\n===== ACTION COMPARISON =====")

comparison = {}

for name, values in results.items():
    action = np.asarray(values)
    delta = action - reference

    mae = float(np.mean(np.abs(delta)))
    maximum = float(np.max(np.abs(delta)))

    comparison[name] = {
        "delta": delta.tolist(),
        "mae": mae,
        "max": maximum,
    }

    print(name)
    print("DELTA:", np.round(delta, 5))
    print("MAE:", round(mae, 5))
    print("MAX:", round(maximum, 5))

report = {
    "stage": "B407.12.42.5.4",
    "episode": 37,
    "frame": 0,
    "state": STATE.tolist(),
    "device": device,
    "policy": str(POLICY_DIR),
    "tests": results,
    "comparison": comparison,
    "action_dim": 6,
    "active_scale": 0.0,
    "hardware_connected": False,
    "torque_enabled": False,
    "simulation_stepped": False,
    "action_executed": False,
    "status": "PASS",
}

report_path = OUT / "B407_12_42_5_4_REPORT.json"

report_path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8",
)

print("\nREPORT:", report_path)
print("ACT_AB_INFERENCE: PASS")
print("HARDWARE_CONNECTED: FALSE")
print("TORQUE_ENABLE: FALSE")
print("SIMULATION_STEPPED: FALSE")
print("ACTION_EXECUTED: FALSE")

print("\n========== B407.12.42.5.4 COMPLETE ==========")
