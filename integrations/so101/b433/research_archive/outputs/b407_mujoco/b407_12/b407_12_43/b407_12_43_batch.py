from pathlib import Path
import json
import csv
import time

import cv2
import numpy as np
import torch

from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.configs import PreTrainedConfig
from lerobot.policies import get_policy_class, make_pre_post_processors
from lerobot.inference.sync import SyncInferenceEngine

print("========== B407.12.43 START ==========")

ROOT = Path.home() / "Projects/SO101-ACT-Residual-PPO"
LEROBOT = Path.home() / "Downloads/lerobot061-src"

OUT = ROOT / "outputs/b407_mujoco/b407_12/b407_12_43"
OUT.mkdir(parents=True, exist_ok=True)

POLICY_DIR = LEROBOT / "outputs/baselines/act75_stable"

REAL_DIR = ROOT / "outputs/b407_mujoco/b407_12/b407_12_41"
SIM_DIR = REAL_DIR

PATHS = {
    "real_front": REAL_DIR / "B407_12_41_EP37_FRAME000_front.png",
    "real_wrist": REAL_DIR / "B407_12_41_EP37_FRAME000_wrist.png",
    "sim_front": REAL_DIR / "B407_12_41_4_SIM_front.png",
    "sim_wrist": REAL_DIR / "B407_12_41_4_SIM_wrist.png",
}

STATE = np.array([
    -14.505494,
    -59.868134,
    32.395603,
    97.978020,
    16.351648,
    50.212994,
], dtype=np.float32)

DEMO_ACTION = np.array([
    -16.4835167,
    -58.1978035,
    32.4395599,
    97.9780197,
    15.8241758,
    50.0704231,
], dtype=np.float32)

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

# 已知五个机械臂关节的仿真限位（度）
LOWER = np.array([
    -109.9999, -100.0001, -96.8299,
    -99.0330, -157.2109,
])
UPPER = np.array([
    109.9999, 100.0001, 96.8299,
    99.0330, 157.2109,
])

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def load_image(path):
    require(path.is_file(), f"IMAGE_MISSING: {path}")
    x = cv2.imread(str(path))
    require(x is not None, f"IMAGE_READ_FAILED: {path}")
    x = cv2.cvtColor(x, cv2.COLOR_BGR2RGB)
    require(x.shape == (480, 640, 3), f"BAD_SHAPE: {path}")
    return np.ascontiguousarray(x)

images = {k: load_image(v) for k, v in PATHS.items()}

print("IMAGES: PASS")

# --------------------------------------------------
# 图像适配方法
# --------------------------------------------------

def mean_std_match(sim, real):
    s = sim.astype(np.float32)
    r = real.astype(np.float32)

    sm = s.mean(axis=(0, 1), keepdims=True)
    rm = r.mean(axis=(0, 1), keepdims=True)

    ss = s.std(axis=(0, 1), keepdims=True)
    rs = r.std(axis=(0, 1), keepdims=True)

    out = (s - sm) * (rs / np.maximum(ss, 1e-6)) + rm
    return out

def quantile_match(sim, real):
    out = np.empty_like(sim, dtype=np.float32)
    q = np.linspace(0, 100, 256)

    for c in range(3):
        sq = np.percentile(sim[:, :, c], q)
        rq = np.percentile(real[:, :, c], q)

        values = np.interp(
            sim[:, :, c].ravel(),
            sq,
            rq,
        )

        out[:, :, c] = values.reshape(sim.shape[:2])

    return out

def lab_luminance_match(sim, real):
    s = cv2.cvtColor(sim, cv2.COLOR_RGB2LAB).astype(np.float32)
    r = cv2.cvtColor(real, cv2.COLOR_RGB2LAB).astype(np.float32)

    sm, ss = s[:, :, 0].mean(), s[:, :, 0].std()
    rm, rs = r[:, :, 0].mean(), r[:, :, 0].std()

    s[:, :, 0] = (s[:, :, 0] - sm) * (
        rs / max(ss, 1e-6)
    ) + rm

    s = np.clip(s, 0, 255).astype(np.uint8)

    return cv2.cvtColor(s, cv2.COLOR_LAB2RGB).astype(np.float32)

def clahe_match(sim, real):
    lab = cv2.cvtColor(sim, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8),
    )
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB).astype(np.float32)

METHODS = {
    "rgb_mean_std": mean_std_match,
    "rgb_quantile": quantile_match,
    "lab_luminance": lab_luminance_match,
    "clahe": clahe_match,
}

def gray(x):
    return cv2.cvtColor(
        np.clip(x, 0, 255).astype(np.uint8),
        cv2.COLOR_RGB2GRAY,
    )

def image_metrics(a, b):
    a = a.astype(np.float32)
    b = b.astype(np.float32)

    ga, gb = gray(a), gray(b)

    edge_a = cv2.Canny(ga, 100, 200).mean() / 255
    edge_b = cv2.Canny(gb, 100, 200).mean() / 255

    saturation = np.mean(
        np.any((b < 0) | (b > 255), axis=2)
    )

    mae = float(np.mean(np.abs(a - b)))
    rmse = float(np.sqrt(np.mean((a - b) ** 2)))

    gray_std_diff = float(
        abs(float(ga.std()) - float(gb.std()))
    )

    edge_diff = float(abs(edge_a - edge_b))

    # 固定定义的图像域综合评分，仅用于适配方案筛选
    score = (
        mae / 255
        + gray_std_diff / 255
        + edge_diff
        + saturation
    )

    return {
        "mae": mae,
        "rmse": rmse,
        "gray_mean": float(gb.mean()),
        "gray_std": float(gb.std()),
        "gray_std_diff": gray_std_diff,
        "edge_real": float(edge_a),
        "edge_adapted": float(edge_b),
        "edge_diff": edge_diff,
        "saturation": float(saturation),
        "score": float(score),
    }

# --------------------------------------------------
# 批量生成适配图像
# --------------------------------------------------

adapted = {}

for camera in ("front", "wrist"):
    real = images[f"real_{camera}"]
    sim = images[f"sim_{camera}"]

    adapted[(camera, "sim")] = sim.astype(np.float32)

    for method, function in METHODS.items():
        result = function(sim, real)
        adapted[(camera, method)] = result

print("IMAGE ADAPTATION: PASS")

# --------------------------------------------------
# 图像指标批量排名
# --------------------------------------------------

image_results = {}

for camera in ("front", "wrist"):
    real = images[f"real_{camera}"]

    for method in ("sim", *METHODS.keys()):
        key = f"{camera}_{method}"
        metric = image_metrics(
            real,
            adapted[(camera, method)],
        )
        image_results[key] = metric

        print(
            camera,
            method,
            "MAE=", round(metric["mae"], 3),
            "SCORE=", round(metric["score"], 5),
        )

# 根据相同的预先定义指标分别选择两个相机的最佳适配
best = {}

for camera in ("front", "wrist"):
    candidates = [
        (method, image_results[f"{camera}_{method}"]["score"])
        for method in ("sim", *METHODS.keys())
    ]

    best[camera] = min(candidates, key=lambda x: x[1])[0]

print("BEST FRONT:", best["front"])
print("BEST WRIST:", best["wrist"])

# --------------------------------------------------
# ACT 只加载一次
# --------------------------------------------------

require(POLICY_DIR.is_dir(), "ACT_CHECKPOINT_MISSING")

policy_cfg = PreTrainedConfig.from_pretrained(POLICY_DIR)
policy_class = get_policy_class(policy_cfg.type)

require(policy_cfg.type == "act", "NOT_ACT_POLICY")
require(policy_class is ACTPolicy, "ACT_CLASS_MISMATCH")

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

print("ACT MODEL: PASS")
print("DEVICE:", device)

# --------------------------------------------------
# 12组批量消融
# --------------------------------------------------

TESTS = {
    "A_REAL_REAL": ("real", "real"),
    "B_SIM_FRONT_REAL_WRIST": ("sim", "real"),
    "C_RGB_FRONT_REAL_WRIST": ("rgb_mean_std", "real"),
    "D_LAB_FRONT_REAL_WRIST": ("lab_luminance", "real"),
    "E_QUANTILE_FRONT_REAL_WRIST": ("rgb_quantile", "real"),

    "F_REAL_FRONT_SIM_WRIST": ("real", "sim"),
    "G_REAL_FRONT_RGB_WRIST": ("real", "rgb_mean_std"),
    "H_REAL_FRONT_LAB_WRIST": ("real", "lab_luminance"),
    "I_REAL_FRONT_QUANTILE_WRIST": ("real", "rgb_quantile"),

    "J_RGB_RGB": ("rgb_mean_std", "rgb_mean_std"),
    "K_LAB_LAB": ("lab_luminance", "lab_luminance"),

    "L_BEST_BEST": (best["front"], best["wrist"]),
}

def get_input(camera, method):
    if method == "real":
        return images[f"real_{camera}"].copy()

    return np.ascontiguousarray(
        np.clip(
            adapted[(camera, method)],
            0, 255
        ).astype(np.uint8)
    )

actions = {}
timings = {}

for name, (fm, wm) in TESTS.items():

    engine.reset()

    observation = {
        "observation.state": STATE.copy(),
        "observation.images.front": get_input("front", fm),
        "observation.images.wrist": get_input("wrist", wm),
    }

    start = time.perf_counter()

    with torch.no_grad():
        action = engine.get_action(observation)

    elapsed = (time.perf_counter() - start) * 1000

    require(action is not None, f"NO_ACTION: {name}")

    if isinstance(action, torch.Tensor):
        action = action.detach().cpu().numpy()

    action = np.asarray(action, dtype=np.float32).reshape(-1)

    require(action.shape == (6,), f"BAD_ACTION_SHAPE: {name}")
    require(np.isfinite(action).all(), f"NONFINITE_ACTION: {name}")

    actions[name] = action
    timings[name] = elapsed

    print(
        name,
        "ACTION=", np.round(action, 4),
        "TIME_MS=", round(elapsed, 2),
    )

# --------------------------------------------------
# 动作偏差和关节限位
# --------------------------------------------------

reference = actions["A_REAL_REAL"]

rows = []

for name, action in actions.items():

    delta = action - reference

    joint_valid = bool(
        np.all(action[:5] >= LOWER)
        and np.all(action[:5] <= UPPER)
    )

    rows.append({
        "name": name,
        "front_method": TESTS[name][0],
        "wrist_method": TESTS[name][1],
        "action_mae_vs_real": float(np.mean(np.abs(delta))),
        "action_max_error": float(np.max(np.abs(delta))),
        "action_mae_vs_demo": float(
            np.mean(np.abs(action - DEMO_ACTION))
        ),
        "max_joint_deviation": float(
            np.max(np.abs(delta[:5]))
        ),
        "joint_limits_pass": joint_valid,
        "inference_ms": timings[name],
        "action": action.tolist(),
    })

# 排名：动作相对真实图像基准的偏差
ranked = sorted(
    rows,
    key=lambda x: x["action_mae_vs_real"],
)

print("\n========== ACTION RANKING ==========")

for i, row in enumerate(ranked, 1):
    print(
        i,
        row["name"],
        "MAE=", round(row["action_mae_vs_real"], 5),
        "MAX=", round(row["action_max_error"], 5),
        "LIMIT=", row["joint_limits_pass"],
    )

# --------------------------------------------------
# CSV
# --------------------------------------------------

csv_path = OUT / "B407_12_43_RESULTS.csv"

with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "name",
            "front_method",
            "wrist_method",
            "action_mae_vs_real",
            "action_max_error",
            "action_mae_vs_demo",
            "max_joint_deviation",
            "joint_limits_pass",
            "inference_ms",
            "action",
        ],
    )
    writer.writeheader()

    for row in rows:
        writer.writerow(row)

# --------------------------------------------------

# 绘图依赖暂时不需要，保留结构化实验结果
print("PLOT_GENERATION: SKIPPED")
print("CSV_AND_JSON: ENABLED")

# JSON
# --------------------------------------------------

report = {
    "stage": "B407.12.43",
    "episode": 37,
    "frame": 0,
    "state": STATE.tolist(),
    "demo_action": DEMO_ACTION.tolist(),
    "device": device,
    "policy": str(POLICY_DIR),
    "image_metrics": image_results,
    "best_image_methods": best,
    "tests": rows,
    "ranking": [
        {
            "rank": i,
            "name": r["name"],
            "action_mae_vs_real": r["action_mae_vs_real"],
        }
        for i, r in enumerate(ranked, 1)
    ],
    "active_scale": 0.0,
    "hardware_connected": False,
    "torque_enabled": False,
    "simulation_stepped": False,
    "action_executed": False,
}

report["status"] = (
    "PASS"
    if len(rows) == 12
    and all(r["joint_limits_pass"] for r in rows)
    else "FAIL"
)

json_path = OUT / "B407_12_43_REPORT.json"

json_path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8",
)

# --------------------------------------------------
# Markdown总结
# --------------------------------------------------

summary = [
    "# B407.12.43 Final Summary",
    "",
    f"- Status: {report['status']}",
    f"- ACT device: {device}",
    "- ACT model loaded once",
    "- Experiments: 12",
    f"- Best image Front: {best['front']}",
    f"- Best image Wrist: {best['wrist']}",
    "",
    "## Action ranking",
    "",
    "| Rank | Experiment | Action MAE | Max error | Demo MAE |",
    "|---:|---|---:|---:|---:|",
]

for i, r in enumerate(ranked, 1):
    summary.append(
        f"| {i} | {r['name']} | "
        f"{r['action_mae_vs_real']:.5f} | "
        f"{r['action_max_error']:.5f} | "
        f"{r['action_mae_vs_demo']:.5f} |"
    )

summary.extend([
    "",
    "## Safety",
    "",
    "- ACTIVE_SCALE: 0.0",
    "- Hardware connected: FALSE",
    "- Torque enabled: FALSE",
    "- Simulation stepped: FALSE",
    "- Action executed: FALSE",
    "",
    "## Interpretation",
    "",
    "This is a fixed-frame offline inference ablation.",
    "Action similarity to the real-image baseline is not proof of task success.",
    "Demonstration error is reported separately.",
])

(OUT / "B407_12_43_FINAL_SUMMARY.md").write_text(
    "\n".join(summary),
    encoding="utf-8",
)

print("\n========== FINAL ==========")
print("EXPERIMENTS:", len(rows))
print("BEST FRONT:", best["front"])
print("BEST WRIST:", best["wrist"])
print("JSON:", json_path)
print("CSV:", csv_path)
print("STATUS:", report["status"])
print("HARDWARE_CONNECTED: FALSE")
print("TORQUE_ENABLE: FALSE")
print("SIMULATION_STEPPED: FALSE")
print("ACTION_EXECUTED: FALSE")
print("========== B407.12.43 COMPLETE ==========")
