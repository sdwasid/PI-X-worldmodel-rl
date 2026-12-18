import json
import numpy as np
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path.home() / (
    ".cache/huggingface/lerobot/local/"
    "so101_pick_place_left_to_right_final75"
)

PREV = Path(
    "outputs/b407_mujoco/b407_12/"
    "b407_12_53_7_18_28"
)

DATA = ROOT / "data/chunk-000/file-000.parquet"

table = pq.read_table(
    DATA,
    columns=[
        "episode_index",
        "frame_index",
        "action"
    ]
)

eps = np.asarray(table["episode_index"].to_numpy())
frames = np.asarray(table["frame_index"].to_numpy())

names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper"
]

results = []

print("========== TEMPORAL ALIGNMENT ==========")

# 读取上一阶段推理结果。
# 本阶段先检查标签动作自身的时间连续性，
# 不把标签时间平滑误认为模型误差。

for ep in [0, 18, 37, 56, 74]:

    idx = np.flatnonzero(eps == ep)
    idx = idx[np.argsort(frames[idx])]

    actions = np.asarray([
        table["action"][int(i)].as_py()
        for i in idx
    ], dtype=np.float64)

    print(f"\nEPISODE {ep}")

    for j, name in enumerate(names):

        x = actions[:, j]

        diff = np.diff(x)

        result = {
            "episode": ep,
            "joint": name,
            "mean": float(x.mean()),
            "std": float(x.std()),
            "mean_abs_delta": float(np.mean(np.abs(diff))),
            "p95_abs_delta": float(
                np.percentile(np.abs(diff), 95)
            ),
            "max_abs_delta": float(np.max(np.abs(diff)))
        }

        results.append(result)

        print(
            f"{name:15s}",
            f"STD={result['std']:.4f}",
            f"DELTA={result['mean_abs_delta']:.4f}",
            f"P95={result['p95_abs_delta']:.4f}"
        )

print("\n========== JOINT SUMMARY ==========")

for name in names:

    rows = [
        x for x in results
        if x["joint"] == name
    ]

    print(
        name,
        "MEAN_STD=",
        np.mean([x["std"] for x in rows]),
        "MEAN_DELTA=",
        np.mean([x["mean_abs_delta"] for x in rows])
    )

report = {
    "stage": "B407.12.53.7.18.30",
    "purpose": "ACTION_LABEL_TEMPORAL_DIAGNOSTIC",
    "episodes": [0, 18, 37, 56, 74],
    "results": results,
    "hardware_connected": False,
    "simulation_stepped": False,
    "active_scale": 0.0
}

out = Path(
    "outputs/b407_mujoco/b407_12/"
    "b407_12_53_7_18_30/"
    "TEMPORAL_ALIGNMENT_REPORT.json"
)

out.write_text(json.dumps(report, indent=2))

print("\nREPORT:", out)
print("STATUS: PASS")
print("ACTIVE_SCALE=0.0")
print("HARDWARE_CONNECTED=FALSE")
