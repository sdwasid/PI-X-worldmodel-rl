import json
import numpy as np
from PIL import Image
from pathlib import Path

BASE = Path("outputs/b407_mujoco/b407_12")

OUT = BASE / "b407_12_42"
OUT.mkdir(parents=True, exist_ok=True)

PAIRS = {
    "front": {
        "real": BASE / "b407_12_41/B407_12_41_EP37_FRAME000_front.png",
        "sim": BASE / "b407_12_41/B407_12_41_4_SIM_front.png",
    },
    "wrist": {
        "real": BASE / "b407_12_41/B407_12_41_EP37_FRAME000_wrist.png",
        "sim": BASE / "b407_12_41/B407_12_41_4_SIM_wrist.png",
    },
}

def load(path):
    assert path.is_file(), f"FILE_MISSING: {path}"
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)

def metrics(img):
    gray = (
        0.299 * img[:,:,0]
        + 0.587 * img[:,:,1]
        + 0.114 * img[:,:,2]
    )

    gx = np.diff(gray, axis=1)
    gy = np.diff(gray, axis=0)

    edge = (
        np.abs(gx[:-1, :]) > 20
    ) | (
        np.abs(gy[:, :-1]) > 20
    )

    return {
        "rgb_mean": img.mean((0,1)).tolist(),
        "rgb_std": img.std((0,1)).tolist(),
        "gray_mean": float(gray.mean()),
        "gray_std": float(gray.std()),
        "edge_density": float(edge.mean()),
    }

report = {
    "stage": "B407.12.42.2",
    "method": "per_channel_mean_std_matching",
    "pairs": {},
    "safety": {
        "original_images_modified": False,
        "simulation_stepped": False,
        "action_executed": False,
        "hardware_connected": False,
        "torque_enabled": False,
        "active_scale": 0.0,
    }
}

print("========== B407.12.42.2 START ==========")

for name, paths in PAIRS.items():

    real = load(paths["real"])
    sim = load(paths["sim"])

    assert real.shape == sim.shape, "IMAGE_SHAPE_MISMATCH"

    rm = metrics(real)
    sm = metrics(sim)

    real_mean = real.mean((0,1))
    real_std = real.std((0,1))
    sim_mean = sim.mean((0,1))
    sim_std = sim.std((0,1))

    # 防止零方差导致数值异常
    gain = real_std / np.maximum(sim_std, 1e-6)
    bias = real_mean - gain * sim_mean

    calibrated = np.clip(
        sim * gain + bias,
        0, 255
    )

    before_mae = float(np.abs(sim-real).mean())
    after_mae = float(np.abs(calibrated-real).mean())

    calibrated_u8 = np.round(calibrated).astype(np.uint8)

    output = OUT / f"B407_12_42_2_{name}_calibrated.png"
    Image.fromarray(calibrated_u8).save(output)

    comparison = np.concatenate(
        [
            real.astype(np.uint8),
            sim.astype(np.uint8),
            calibrated_u8,
        ],
        axis=1
    )

    comparison_path = OUT / f"B407_12_42_2_{name}_comparison.png"
    Image.fromarray(comparison).save(comparison_path)

    after_metrics = metrics(calibrated)

    result = {
        "real": rm,
        "sim_before": sm,
        "calibrated": after_metrics,
        "gain": gain.tolist(),
        "bias": bias.tolist(),
        "pixel_mae_before": before_mae,
        "pixel_mae_after": after_mae,
        "pixel_rmse_before": float(np.sqrt(np.mean((sim-real)**2))),
        "pixel_rmse_after": float(np.sqrt(np.mean((calibrated-real)**2))),
        "output": str(output),
        "comparison": str(comparison_path),
    }

    report["pairs"][name] = result

    print(f"\n===== {name.upper()} =====")
    print("GAIN:", np.round(gain, 4))
    print("BIAS:", np.round(bias, 4))
    print("MAE BEFORE:", round(before_mae, 4))
    print("MAE AFTER:", round(after_mae, 4))
    print("GRAY STD REAL:", round(rm["gray_std"], 4))
    print("GRAY STD SIM:", round(sm["gray_std"], 4))
    print("GRAY STD CAL:", round(after_metrics["gray_std"], 4))
    print("EDGE REAL:", round(rm["edge_density"], 6))
    print("EDGE CAL:", round(after_metrics["edge_density"], 6))
    print("OUTPUT:", output)
    print("COMPARISON:", comparison_path)

report_path = OUT / "B407_12_42_2_REPORT.json"
report_path.write_text(
    json.dumps(report, indent=2, ensure_ascii=False)
)

print("\n========== FINAL ==========")
print("REPORT:", report_path)
print("ORIGINAL_IMAGES_MODIFIED: FALSE")
print("SIMULATION_STEPPED: FALSE")
print("ACTION_EXECUTED: FALSE")
print("HARDWARE_CONNECTED: FALSE")
print("TORQUE_ENABLE: FALSE")
print("ACTIVE_SCALE: 0.0")
print("B407.12.42.2: COMPLETE")
