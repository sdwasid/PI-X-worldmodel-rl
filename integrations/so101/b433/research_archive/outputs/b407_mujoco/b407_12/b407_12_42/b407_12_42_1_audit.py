import json
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path.cwd()

BASE = ROOT / "outputs/b407_mujoco/b407_12/b407_12_41"
OUT = ROOT / "outputs/b407_mujoco/b407_12/b407_12_42"

PAIRS = {
    "front": (
        BASE / "B407_12_41_EP37_FRAME000_front.png",
        BASE / "B407_12_41_4_SIM_front.png",
    ),
    "wrist": (
        BASE / "B407_12_41_EP37_FRAME000_wrist.png",
        BASE / "B407_12_41_4_SIM_wrist.png",
    ),
}

def metrics(image):
    x = np.asarray(image.convert("RGB"), dtype=np.float32)
    gray = x.mean(axis=2)

    gx = np.diff(gray, axis=1)
    gy = np.diff(gray, axis=0)

    # Align horizontal and vertical gradients to identical dimensions.
    edge_strength = (
        np.abs(gx[:-1, :]) +
        np.abs(gy[:, :-1])
    )

    return {
        "shape": list(x.shape),
        "rgb_mean": x.mean(axis=(0, 1)).tolist(),
        "rgb_std": x.std(axis=(0, 1)).tolist(),
        "gray_mean": float(gray.mean()),
        "gray_std": float(gray.std()),
        "edge_density": float(
            (edge_strength > 40).mean()
        ),
    }

print("========== B407.12.42.1 START ==========")

report = {
    "stage": "B407.12.42.1",
    "pairs": {},
    "simulation_stepped": False,
    "hardware_connected": False,
    "torque_enabled": False,
    "active_scale": 0.0,
}

canvas = Image.new("RGB", (1280, 1040), "white")
draw = ImageDraw.Draw(canvas)

for i, (name, paths) in enumerate(PAIRS.items()):
    real_path, sim_path = paths

    assert real_path.is_file(), f"REAL_MISSING:{real_path}"
    assert sim_path.is_file(), f"SIM_MISSING:{sim_path}"

    real = Image.open(real_path).convert("RGB")
    sim = Image.open(sim_path).convert("RGB")

    assert real.size == (640, 480)
    assert sim.size == (640, 480)

    rm = metrics(real)
    sm = metrics(sim)

    a = np.asarray(real, dtype=np.float32)
    b = np.asarray(sim, dtype=np.float32)

    result = {
        "real": rm,
        "sim": sm,
        "pixel_mae": float(np.abs(a-b).mean()),
        "pixel_rmse": float(np.sqrt(np.mean((a-b)**2))),
        "mean_difference": (
            np.asarray(rm["rgb_mean"])
            - np.asarray(sm["rgb_mean"])
        ).tolist(),
    }

    report["pairs"][name] = result

    print(f"\n===== {name.upper()} =====")
    print("REAL:", rm)
    print("SIM:", sm)
    print("PIXEL_MAE:", result["pixel_mae"])
    print("PIXEL_RMSE:", result["pixel_rmse"])

    y = i * 520

    canvas.paste(real, (0, y + 30))
    canvas.paste(sim, (640, y + 30))

    draw.text((10, y + 5), f"{name.upper()} REAL", fill="black")
    draw.text((650, y + 5), f"{name.upper()} SIM", fill="black")

comparison = OUT / "B407_12_42_1_COMPARISON.png"
canvas.save(comparison)

report_path = OUT / "B407_12_42_1_REPORT.json"
report_path.write_text(
    json.dumps(report, indent=2, ensure_ascii=False)
)

print("\nCOMPARISON:", comparison)
print("REPORT:", report_path)
print("IMAGE_AUDIT: PASS")
print("SIMULATION_STEPPED: FALSE")
print("ACTION_EXECUTED: FALSE")
print("HARDWARE_CONNECTED: FALSE")
print("TORQUE_ENABLE: FALSE")
print("ACTIVE_SCALE: 0.0")
print("========== B407.12.42.1 COMPLETE ==========")
