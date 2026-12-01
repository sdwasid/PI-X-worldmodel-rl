import json
import os
from pathlib import Path

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path.cwd()

OUT = ROOT / "outputs/b396_mujoco/b396_5_dataset"
OUT.mkdir(parents=True, exist_ok=True)

config = {
    "experiment": "B396.5",

    "training_distribution": {
        "original": {
            "x_range_mm": [-5.0, 5.0],
            "y_range_mm": [-5.0, 5.0],
        },

        "hard": {
            "x_range_mm": [10.0, 15.0],
            "y_range_mm": [0.0, 0.0],
        },

        "proposed_sampling_ratio": {
            "original": 0.5,
            "hard": 0.5,
        },
    },

    "development_positions_mm": [
        [10.0, 0.0],
        [11.0, 0.0],
        [12.0, 0.0],
        [13.0, 0.0],
        [14.0, 0.0],
        [15.0, 0.0],
    ],

    "heldout_positions_mm": [
        [10.25, 0.0],
        [11.25, 0.0],
        [12.25, 0.0],
        [13.25, 0.0],
        [14.25, 0.0],
    ],

    "train_seeds": [10000, 10999],
    "development_seed": 30000,
    "heldout_seed": 40000,

    "reward": "RewardV3",

    "baseline": "B394_PPO",

    "training_started": False,
    "hardware_connected": False,
    "torque_enable": False,
    "active_scale": 0.0,
}

path = OUT / "B396_5_CONFIG.json"

if path.exists():
    existing = json.loads(
        path.read_text(encoding="utf-8")
    )
    assert existing == config, "EXISTING_CONFIG_DIFFERS"
else:
    path.write_text(
        json.dumps(
            config,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

assert sum(
    config["training_distribution"]
    ["proposed_sampling_ratio"].values()
) == 1.0

assert set(
    map(tuple, config["development_positions_mm"])
).isdisjoint(
    set(map(tuple, config["heldout_positions_mm"]))
)

print("========== B396.5 SUMMARY ==========")

print("TRAIN_ORIGINAL: 50%")
print("TRAIN_HARD: 50%")

print(
    "DEVELOPMENT_POSITIONS:",
    len(config["development_positions_mm"])
)

print(
    "HELDOUT_POSITIONS:",
    len(config["heldout_positions_mm"])
)

print("CONFIG:", path)
print("CONFIG_VALIDATION: PASS")
print("TRAINING_STARTED: False")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("ACTIVE_SCALE:", os.environ["ACTIVE_SCALE"])

print("B396.5 COMPLETE")
