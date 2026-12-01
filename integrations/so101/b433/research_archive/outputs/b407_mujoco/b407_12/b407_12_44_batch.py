from pathlib import Path
import json
import csv
import time

import cv2
import numpy as np
import torch

from lerobot.configs import PreTrainedConfig
from lerobot.policies import get_policy_class, make_pre_post_processors
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.inference.sync import SyncInferenceEngine

print("\n========== B407.12.44 START ==========")

ROOT = Path.home() / "Projects/SO101-ACT-Residual-PPO"
LEROBOT = Path.home() / "Downloads/lerobot061-src"

OUT = ROOT / "outputs/b407_mujoco/b407_12/b407_12_44"
OUT.mkdir(parents=True, exist_ok=True)

POLICY_DIR = LEROBOT / "outputs/baselines/act75_stable"

REAL_DIR = ROOT / "outputs/b407_mujoco/b407_12/b407_12_41"

IMAGE_PATHS = {
    "front": REAL_DIR / "B407_12_41_EP37_FRAME000_front.png",
    "wrist": REAL_DIR / "B407_12_41_EP37_FRAME000_wrist.png",
}

STATE = np.array([
    -14.505494,
    -59.868134,
    32.395603,
    97.978020,
    16.351648,
    50.212994
], dtype=np.float32)

ACTION_KEYS = [
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
]

# 已知前五个关节的仿真限位
LOWER = np.array([-110, -100, -96.83, -99.03, -157.21])
UPPER = np.array([110, 100, 96.83, 99.03, 157.21])

def load_image(path):
    assert path.is_file(), f"MISSING: {path}"
    img = cv2.imread(str(path))
    assert img is not None
    assert img.shape == (480, 640, 3)
    return np.ascontiguousarray(
        cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    )

front = load_image(IMAGE_PATHS["front"])
wrist = load_image(IMAGE_PATHS["wrist"])

print("IMAGES: PASS")

# ------------------------------------------------
# 图像扰动
# ------------------------------------------------

def brightness(img, factor):
    return np.clip(
        img.astype(np.float32) * factor, 0, 255
    ).astype(np.uint8)

def contrast(img, factor):
    mean = img.astype(np.float32).mean(axis=(0, 1), keepdims=True)
    return np.clip(
        (img.astype(np.float32) - mean) * factor + mean,
        0, 255
    ).astype(np.uint8)

def saturation(img, factor):
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    hsv = hsv.astype(np.float32)
    hsv[:, :, 1] = np.clip(
        hsv[:, :, 1] * factor, 0, 255
    )
    return cv2.cvtColor(
        hsv.astype(np.uint8), cv2.COLOR_HSV2RGB
    )

def blur(img):
    return cv2.GaussianBlur(img, (5, 5), 1.2)

def shift(img, dx, dy):
    matrix = np.float32([
        [1, 0, dx],
        [0, 1, dy]
    ])
    return cv2.warpAffine(
        img, matrix, (640, 480),
        borderMode=cv2.BORDER_REFLECT
    )

# ------------------------------------------------
# 构造批量测试
# ------------------------------------------------

TESTS = {
    "A_BASELINE": (front, wrist),

    "F_BRIGHT_080": (brightness(front, 0.8), wrist),
    "F_BRIGHT_120": (brightness(front, 1.2), wrist),

    "F_CONTRAST_080": (contrast(front, 0.8), wrist),
    "F_CONTRAST_120": (contrast(front, 1.2), wrist),

    "F_SATURATION_070": (saturation(front, 0.7), wrist),
    "F_SATURATION_130": (saturation(front, 1.3), wrist),

    "F_BLUR": (blur(front), wrist),
    "F_SHIFT_X8": (shift(front, 8, 0), wrist),

    "W_BRIGHT_080": (front, brightness(wrist, 0.8)),
    "W_BRIGHT_120": (front, brightness(wrist, 1.2)),

    "W_CONTRAST_080": (front, contrast(wrist, 0.8)),
    "W_CONTRAST_120": (front, contrast(wrist, 1.2)),

    "W_SATURATION_070": (front, saturation(wrist, 0.7)),
    "W_SATURATION_130": (front, saturation(wrist, 1.3)),

    "W_BLUR": (front, blur(wrist)),
    "W_SHIFT_X8": (front, shift(wrist, 8, 0)),
}

# ------------------------------------------------
# ACT 初始化：仅加载一次
# ------------------------------------------------

assert POLICY_DIR.is_dir(), POLICY_DIR

cfg = PreTrainedConfig.from_pretrained(POLICY_DIR)
assert cfg.type == "act"

policy_class = get_policy_class(cfg.type)
assert policy_class is ACTPolicy

device = "cuda" if torch.cuda.is_available() else "cpu"

policy = policy_class.from_pretrained(
    POLICY_DIR,
    config=cfg
)
policy.to(device)
policy.eval()

preprocessor, postprocessor = make_pre_post_processors(
    policy_cfg=cfg,
    pretrained_path=POLICY_DIR,
    pretrained_revision=None,
    dataset_stats=None,
    preprocessor_overrides={
        "device_processor": {"device": device}
    }
)

FEATURES = {
    "observation.state": {
        "dtype": "float32",
        "shape": (6,)
    },
    "observation.images.front": {
        "dtype": "video",
        "shape": (3, 480, 640)
    },
    "observation.images.wrist": {
        "dtype": "video",
        "shape": (3, 480, 640)
    },
    "action": {
        "dtype": "float32",
        "shape": (6,),
        "names": ACTION_KEYS
    }
}

engine = SyncInferenceEngine(
    policy=policy,
    preprocessor=preprocessor,
    postprocessor=postprocessor,
    dataset_features=FEATURES,
    ordered_action_keys=ACTION_KEYS,
    task="pick tissue from left box to right box",
    device=device,
    robot_type="so100_follower"
)

print("ACT MODEL: PASS")
print("DEVICE:", device)
print("TEST COUNT:", len(TESTS))

# ------------------------------------------------
# 批量推理
# ------------------------------------------------

results = {}
baseline = None

for name, (f, w) in TESTS.items():

    engine.reset()

    observation = {
        "observation.state": STATE.copy(),
        "observation.images.front": f.copy(),
        "observation.images.wrist": w.copy()
    }

    start = time.perf_counter()

    with torch.no_grad():
        action = engine.get_action(observation)

    elapsed = (time.perf_counter() - start) * 1000

    assert action is not None

    action = action.detach().float().cpu().numpy().reshape(-1)

    assert action.shape == (6,)
    assert np.isfinite(action).all()

    if name == "A_BASELINE":
        baseline = action.copy()

    delta = action - baseline

    limit_valid = bool(
        np.all(action[:5] >= LOWER)
        and np.all(action[:5] <= UPPER)
    )

    results[name] = {
        "action": action.tolist(),
        "delta": delta.tolist(),
        "mae": float(np.mean(np.abs(delta))),
        "max_delta": float(np.max(np.abs(delta))),
        "inference_ms": elapsed,
        "finite": True,
        "joint_limits_valid": limit_valid
    }

    print(
        f"{name:20s} "
        f"MAE={results[name]['mae']:.5f} "
        f"MAX={results[name]['max_delta']:.5f} "
        f"TIME={elapsed:.2f}ms "
        f"LIMIT={limit_valid}"
    )

# ------------------------------------------------
# 结果排名
# ------------------------------------------------

ranking = sorted(
    [
        (name, value["mae"], value["max_delta"])
        for name, value in results.items()
    ],
    key=lambda x: x[1]
)

print("\n========== ACTION SENSITIVITY RANKING ==========")

for i, (name, mae, maximum) in enumerate(ranking, 1):
    print(
        f"{i:02d}. {name:20s} "
        f"MAE={mae:.5f} MAX={maximum:.5f}"
    )

# ------------------------------------------------
# 保存 CSV
# ------------------------------------------------

csv_path = OUT / "B407_12_44_RESULTS.csv"

with csv_path.open("w", newline="") as fp:
    writer = csv.writer(fp)

    writer.writerow([
        "test",
        "mae",
        "max_delta",
        "inference_ms",
        "joint_limits_valid",
        *ACTION_KEYS
    ])

    for name, value in results.items():
        writer.writerow([
            name,
            value["mae"],
            value["max_delta"],
            value["inference_ms"],
            value["joint_limits_valid"],
            *value["action"]
        ])

# ------------------------------------------------
# 保存 JSON
# ------------------------------------------------

report = {
    "stage": "B407.12.44",
    "episode": 37,
    "frame": 0,
    "device": device,
    "policy": str(POLICY_DIR),
    "state": STATE.tolist(),
    "test_count": len(TESTS),
    "baseline_action": baseline.tolist(),
    "results": results,
    "ranking": [
        {
            "name": x[0],
            "mae": x[1],
            "max_delta": x[2]
        }
        for x in ranking
    ],
    "safety": {
        "active_scale": 0.0,
        "simulation_stepped": False,
        "action_executed": False,
        "hardware_connected": False,
        "torque_enabled": False
    },
    "status": "PASS"
}

json_path = OUT / "B407_12_44_REPORT.json"

json_path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

# ------------------------------------------------
# 自动生成 Markdown
# ------------------------------------------------

md_path = OUT / "B407_12_44_SUMMARY.md"

lines = [
    "# B407.12.44 ACT视觉敏感性实验",
    "",
    f"- Episode：37",
    f"- Device：{device}",
    f"- 测试数量：{len(TESTS)}",
    "- ACTIVE_SCALE：0.0",
    "",
    "## 实验结果",
    "",
    "|排名|输入扰动|动作MAE|最大偏差|",
    "|---:|---|---:|---:|"
]

for i, (name, mae, maximum) in enumerate(ranking, 1):
    lines.append(
        f"|{i}|{name}|{mae:.5f}|{maximum:.5f}|"
    )

lines.extend([
    "",
    "## 安全状态",
    "",
    "- 硬件连接：FALSE",
    "- 扭矩使能：FALSE",
    "- 仿真物理步进：FALSE",
    "- 动作执行：FALSE",
    "",
    "## 输出文件",
    "",
    "- B407_12_44_REPORT.json",
    "- B407_12_44_RESULTS.csv"
])

md_path.write_text("\n".join(lines), encoding="utf-8")

print("\n========== FINAL ==========")
print("EXPERIMENTS:", len(results))
print("JSON:", json_path)
print("CSV:", csv_path)
print("MD:", md_path)
print("STATUS: PASS")
print("ACTIVE_SCALE: 0.0")
print("SIMULATION_STEPPED: FALSE")
print("HARDWARE_CONNECTED: FALSE")
print("TORQUE_ENABLE: FALSE")
print("ACTION_EXECUTED: FALSE")
print("========== B407.12.44 COMPLETE ==========")
