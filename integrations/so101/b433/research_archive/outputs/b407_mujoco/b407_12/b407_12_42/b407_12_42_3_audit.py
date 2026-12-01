import json
import numpy as np
from PIL import Image
from pathlib import Path

BASE = Path("outputs/b407_mujoco/b407_12")
OUT = BASE / "b407_12_42"

pairs = {
    "front": {
        "real": BASE / "b407_12_41/B407_12_41_EP37_FRAME000_front.png",
        "sim": BASE / "b407_12_41/B407_12_41_4_SIM_front.png",
    },
    "wrist": {
        "real": BASE / "b407_12_41/B407_12_41_EP37_FRAME000_wrist.png",
        "sim": BASE / "b407_12_41/B407_12_41_4_SIM_wrist.png",
    }
}

def load(p):
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float32)

def metrics(x):
    gray = (
        0.299*x[:,:,0]
        + 0.587*x[:,:,1]
        + 0.114*x[:,:,2]
    )

    gx = np.diff(gray, axis=1)
    gy = np.diff(gray, axis=0)

    edge = (
        (np.abs(gx[:-1,:]) > 20)
        | (np.abs(gy[:,:-1]) > 20)
    )

    return {
        "mean": x.mean((0,1)).tolist(),
        "std": x.std((0,1)).tolist(),
        "gray_mean": float(gray.mean()),
        "gray_std": float(gray.std()),
        "edge_density": float(edge.mean()),
    }

report = {"stage": "B407.12.42.3", "results": {}}

print("========== B407.12.42.3 START ==========")

for name, p in pairs.items():
    real = load(p["real"])
    sim = load(p["sim"])

    rm = real.mean((0,1))
    rs = real.std((0,1))
    sm = sim.mean((0,1))
    ss = sim.std((0,1))

    gain = rs / np.maximum(ss, 1e-6)
    bias = rm - gain*sm

    raw = sim*gain+bias
    calibrated = np.clip(raw, 0, 255)

    saturation = {
        "below_zero": float((raw < 0).mean()),
        "above_255": float((raw > 255).mean()),
        "total": float(((raw < 0)|(raw > 255)).mean()),
        "per_channel": [
            float(((raw[:,:,i] < 0)|(raw[:,:,i] > 255)).mean())
            for i in range(3)
        ]
    }

    result = {
        "real": metrics(real),
        "sim": metrics(sim),
        "calibrated": metrics(calibrated),
        "saturation": saturation,
        "mae_before": float(np.abs(real-sim).mean()),
        "mae_after": float(np.abs(real-calibrated).mean()),
        "rmse_before": float(np.sqrt(np.mean((real-sim)**2))),
        "rmse_after": float(np.sqrt(np.mean((real-calibrated)**2))),
    }

    report["results"][name] = result

    print(f"\n===== {name.upper()} =====")
    print("SATURATION:", json.dumps(saturation, indent=2))
    print("MAE:", result["mae_before"], "->", result["mae_after"])
    print("RMSE:", result["rmse_before"], "->", result["rmse_after"])
    print("GRAY STD:",
          result["real"]["gray_std"],
          result["sim"]["gray_std"],
          result["calibrated"]["gray_std"])
    print("EDGE:",
          result["real"]["edge_density"],
          result["sim"]["edge_density"],
          result["calibrated"]["edge_density"])

report["simulation_stepped"] = False
report["hardware_connected"] = False
report["torque_enabled"] = False
report["active_scale"] = 0.0

path = OUT / "B407_12_42_3_REPORT.json"
path.write_text(json.dumps(report, indent=2))

print("\nREPORT:", path)
print("SIMULATION_STEPPED: FALSE")
print("ACTION_EXECUTED: FALSE")
print("HARDWARE_CONNECTED: FALSE")
print("TORQUE_ENABLE: FALSE")
print("ACTIVE_SCALE: 0.0")
print("========== B407.12.42.3 COMPLETE ==========")
