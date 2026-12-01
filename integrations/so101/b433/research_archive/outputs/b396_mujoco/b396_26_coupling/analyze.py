import json
import os
from pathlib import Path

import numpy as np

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path.cwd()

SOURCE = ROOT / (
    "outputs/b396_mujoco/b396_25_dim1_failure/"
    "B396_25_RESULTS.json"
)

OUT = ROOT / (
    "outputs/b396_mujoco/b396_26_coupling/"
    "B396_26_RESULTS.json"
)

data = json.loads(SOURCE.read_text(encoding="utf-8"))

results = []

print("========== B396.26 COUPLING ANALYSIS ==========")

for item in data["results"]:

    rows = item["records"]

    assert len(rows) == 200

    steps = np.asarray(
        [r["step"] for r in rows],
        dtype=np.int64,
    )

    height = np.asarray(
        [r["object_dz_mm"] for r in rows],
        dtype=np.float64,
    )

    clearance = np.asarray(
        [r["clearance_mm"] for r in rows],
        dtype=np.float64,
    )

    slip = np.asarray(
        [r["slip_mm"] for r in rows],
        dtype=np.float64,
    )

    rotation = np.asarray(
        [r["rotation_deg"] for r in rows],
        dtype=np.float64,
    )

    assert np.isfinite(height).all()
    assert np.isfinite(clearance).all()
    assert np.isfinite(slip).all()
    assert np.isfinite(rotation).all()

    def safe_corr(a, b):
        if (
            np.std(a) < 1e-12
            or np.std(b) < 1e-12
        ):
            return None

        return float(
            np.corrcoef(a, b)[0, 1]
        )

    # 相关性仅描述同步变化，不代表因果。
    corr_height_slip = safe_corr(height, slip)

    # 使用一阶差分减少共同时间趋势影响。
    corr_delta = safe_corr(
        np.diff(height),
        np.diff(slip),
    )

    record = {
        "mode": item["mode"],
        "x_mm": item["x_mm"],
        "hold_start_step": int(steps[0]),
        "hold_end_step": int(steps[-1]),
        "height_start_mm": float(height[0]),
        "height_end_mm": float(height[-1]),
        "height_delta_mm": float(
            height[-1] - height[0]
        ),
        "height_range_mm": float(
            np.ptp(height)
        ),
        "clearance_start_mm": float(
            clearance[0]
        ),
        "clearance_end_mm": float(
            clearance[-1]
        ),
        "slip_start_mm": float(slip[0]),
        "slip_end_mm": float(slip[-1]),
        "slip_delta_mm": float(
            slip[-1] - slip[0]
        ),
        "rotation_start_deg": float(
            rotation[0]
        ),
        "rotation_end_deg": float(
            rotation[-1]
        ),
        "height_slip_corr": corr_height_slip,
        "delta_height_delta_slip_corr": corr_delta,
        "last50_height_delta_mm": float(
            height[-1] - height[-50]
        ),
        "last50_slip_delta_mm": float(
            slip[-1] - slip[-50]
        ),
    }

    results.append(record)

    print()
    print(
        f"MODE={item['mode']} "
        f"X={item['x_mm']:+.2f}mm"
    )

    print(
        "HEIGHT_START_END_MM:",
        round(record["height_start_mm"], 6),
        round(record["height_end_mm"], 6),
    )

    print(
        "HEIGHT_DELTA_MM:",
        round(record["height_delta_mm"], 6),
    )

    print(
        "HEIGHT_RANGE_MM:",
        round(record["height_range_mm"], 6),
    )

    print(
        "SLIP_START_END_MM:",
        round(record["slip_start_mm"], 6),
        round(record["slip_end_mm"], 6),
    )

    print(
        "SLIP_DELTA_MM:",
        round(record["slip_delta_mm"], 6),
    )

    print(
        "HEIGHT_SLIP_CORR:",
        (
            round(corr_height_slip, 6)
            if corr_height_slip is not None
            else None
        ),
    )

    print(
        "DELTA_HEIGHT_DELTA_SLIP_CORR:",
        (
            round(corr_delta, 6)
            if corr_delta is not None
            else None
        ),
    )

    print(
        "LAST50_HEIGHT_DELTA_MM:",
        round(
            record["last50_height_delta_mm"],
            6,
        ),
    )

    print(
        "LAST50_SLIP_DELTA_MM:",
        round(
            record["last50_slip_delta_mm"],
            6,
        ),
    )

OUT.parent.mkdir(parents=True, exist_ok=True)

OUT.write_text(
    json.dumps(
        {
            "experiment": "B396.26",
            "results": results,
            "active_scale": 0.0,
            "training_started": False,
        },
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)

print()
print("========== B396.26 SUMMARY ==========")
print("TRAJECTORIES:", len(results))
print("HOLD_FRAMES_ANALYZED:", len(results) * 200)
print("SIMULATION_STARTED: False")
print("TRAINING_STARTED: False")
print("ACTIVE_SCALE: 0.0")
print("RESULT_FILE:", OUT)
print("B396.26 COUPLING ANALYSIS COMPLETE")
