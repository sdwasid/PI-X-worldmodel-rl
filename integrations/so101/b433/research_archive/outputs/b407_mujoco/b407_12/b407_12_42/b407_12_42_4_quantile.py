import json
import numpy as np
from PIL import Image
from pathlib import Path

BASE = Path("outputs/b407_mujoco/b407_12")
OUT = BASE / "b407_12_42"

PAIRS = {
    "front": (
        BASE / "b407_12_41/B407_12_41_EP37_FRAME000_front.png",
        BASE / "b407_12_41/B407_12_41_4_SIM_front.png",
    ),
    "wrist": (
        BASE / "b407_12_41/B407_12_41_EP37_FRAME000_wrist.png",
        BASE / "b407_12_41/B407_12_41_4_SIM_wrist.png",
    ),
}

Q = np.linspace(0.005, 0.995, 256)

def load(p):
    return np.asarray(
        Image.open(p).convert("RGB"),
        dtype=np.float32
    )

def gray(x):
    return (
        0.299*x[:,:,0]
        + 0.587*x[:,:,1]
        + 0.114*x[:,:,2]
    )

def metrics(x, real):
    g = gray(x)
    rg = gray(real)

    gx = np.diff(g, axis=1)
    gy = np.diff(g, axis=0)

    edge = (
        (np.abs(gx[:-1,:]) > 20)
        | (np.abs(gy[:,:-1]) > 20)
    )

    raw_mae = np.abs(x-real).mean()
    raw_rmse = np.sqrt(np.mean((x-real)**2))

    return {
        "mae": float(raw_mae),
        "rmse": float(raw_rmse),
        "gray_mean": float(g.mean()),
        "gray_std": float(g.std()),
        "edge_density": float(edge.mean()),
        "saturation": float(
            ((x <= 0) | (x >= 255)).mean()
        ),
        "gray_mae": float(np.abs(g-rg).mean()),
    }

def quantile_map(source, target):
    sq = np.quantile(source.reshape(-1), Q)
    tq = np.quantile(target.reshape(-1), Q)

    # 防止重复分位点引起插值异常
    sq_unique, idx = np.unique(sq, return_index=True)
    tq_unique = tq[idx]

    if len(sq_unique) < 2:
        return source.copy()

    return np.interp(
        source,
        sq_unique,
        tq_unique
    )

def rgb_mapping(sim, real):
    out = np.empty_like(sim)

    for c in range(3):
        out[:,:,c] = quantile_map(
            sim[:,:,c],
            real[:,:,c]
        )

    return out

def luminance_mapping(sim, real):
    sg = gray(sim)
    rg = gray(real)

    mapped = quantile_map(sg, rg)
    delta = mapped - sg

    # 所有 RGB 通道添加相同亮度偏移
    out = sim + delta[:,:,None]

    return out

report = {
    "stage": "B407.12.42.4",
    "quantiles": Q.tolist(),
    "results": {},
    "safety": {
        "original_images_modified": False,
        "simulation_stepped": False,
        "action_executed": False,
        "hardware_connected": False,
        "torque_enabled": False,
        "active_scale": 0.0
    }
}

print("========== B407.12.42.4 START ==========")

for name, (real_path, sim_path) in PAIRS.items():

    real = load(real_path)
    sim = load(sim_path)

    candidates = {
        "rgb_quantile": rgb_mapping(sim, real),
        "gray_quantile": luminance_mapping(sim, real),
    }

    report["results"][name] = {}

    print(f"\n===== {name.upper()} =====")

    for method, raw in candidates.items():

        saturation_before_clip = float(
            ((raw < 0) | (raw > 255)).mean()
        )

        calibrated = np.clip(raw, 0, 255)

        result = metrics(calibrated, real)
        result["saturation_before_clip"] = saturation_before_clip

        filename = f"B407_12_42_4_{name}_{method}.png"
        path = OUT / filename

        Image.fromarray(
            np.rint(calibrated).astype(np.uint8)
        ).save(path)

        comparison = np.concatenate(
            [
                real.astype(np.uint8),
                sim.astype(np.uint8),
                calibrated.astype(np.uint8)
            ],
            axis=1
        )

        comparison_path = OUT / (
            f"B407_12_42_4_{name}_{method}_comparison.png"
        )

        Image.fromarray(comparison).save(comparison_path)

        report["results"][name][method] = result
        report["results"][name][method]["output"] = str(path)
        report["results"][name][method]["comparison"] = str(
            comparison_path
        )

        print("\nMETHOD:", method)
        print(json.dumps(result, indent=2))
        print("OUTPUT:", path)

report_path = OUT / "B407_12_42_4_REPORT.json"

report_path.write_text(
    json.dumps(report, indent=2, ensure_ascii=False)
)

print("\nREPORT:", report_path)
print("SIMULATION_STEPPED: FALSE")
print("ACTION_EXECUTED: FALSE")
print("HARDWARE_CONNECTED: FALSE")
print("TORQUE_ENABLE: FALSE")
print("ACTIVE_SCALE: 0.0")
print("========== B407.12.42.4 COMPLETE ==========")
