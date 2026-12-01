from pathlib import Path
import csv
import json

ROOT = Path.home() / "Projects/SO101-ACT-Residual-PPO"

SRC = ROOT / (
    "outputs/b407_mujoco/b407_12/"
    "b407_12_53_7_9/B407_12_53_7_9_RESULTS.csv"
)

OUT = ROOT / (
    "outputs/b407_mujoco/b407_12/"
    "b407_12_53_7_10"
)

OUT.mkdir(parents=True, exist_ok=True)

assert SRC.is_file(), "SOURCE_CSV_MISSING"

with SRC.open(encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

def number(r, key):
    return float(r[key])

def ranking(r):
    return (
        number(r, "visible_count"),
        number(r, "min_iou"),
        number(r, "mean_iou"),
        -number(r, "mean_center_error")
    )

groups = {}

for r in rows:
    key = (r["camera"], r["seed_names"])
    groups.setdefault(key, []).append(r)

report = {
    "stage": "B407.12.53.7.10",
    "source": str(SRC),
    "results": {}
}

print("========== B407.12.53.7.10 START ==========")

for (camera, seed), candidates in groups.items():

    baseline = next(
        (
            r for r in candidates
            if all(
                abs(number(r, k)) < 1e-8
                for k in ["dx_mm", "dy_mm", "dz_mm"]
            )
        ),
        None
    )

    best = max(candidates, key=ranking)

    print("\n========================================")
    print("CAMERA:", camera)
    print("SEED:", seed)

    print(
        "ROTATION:",
        best["pitch"],
        best["yaw"],
        best["roll"],
        "FOVY:", best["fovy"]
    )

    if baseline is None:
        print("ZERO_OFFSET_BASELINE: MISSING")
        continue

    result = {
        "baseline": {},
        "best": {},
        "delta": {}
    }

    for key in [
        "min_iou",
        "mean_iou",
        "mean_center_error",
        "visible_count"
    ]:

        b = number(baseline, key)
        n = number(best, key)

        result["baseline"][key] = b
        result["best"][key] = n
        result["delta"][key] = n-b

    result["baseline"]["offset_mm"] = [0, 0, 0]

    result["best"]["offset_mm"] = [
        number(best, "dx_mm"),
        number(best, "dy_mm"),
        number(best, "dz_mm")
    ]

    print("\nZERO OFFSET:")
    print(
        "MIN_IOU:", round(result["baseline"]["min_iou"], 5),
        "MEAN_IOU:", round(result["baseline"]["mean_iou"], 5),
        "ERROR:", round(result["baseline"]["mean_center_error"], 2)
    )

    print("\nBEST OFFSET:")
    print(
        "OFFSET_MM:", result["best"]["offset_mm"],
        "MIN_IOU:", round(result["best"]["min_iou"], 5),
        "MEAN_IOU:", round(result["best"]["mean_iou"], 5),
        "ERROR:", round(result["best"]["mean_center_error"], 2)
    )

    print("\nDELTA:")
    print(
        "MIN_IOU:", round(result["delta"]["min_iou"], 5),
        "MEAN_IOU:", round(result["delta"]["mean_iou"], 5),
        "ERROR:", round(result["delta"]["mean_center_error"], 2)
    )

    boundary = any(
        abs(abs(x)-40) < 1e-6
        for x in result["best"]["offset_mm"]
    )

    result["best"]["boundary_hit"] = boundary

    print("BOUNDARY_HIT:", boundary)

    report["results"].setdefault(camera, {})[seed] = result

# --------------------------------------------------
# Per-object best
# --------------------------------------------------

print("\n========== BEST PER OBJECT ==========")

for camera in ["front", "wrist"]:

    camera_rows = [r for r in rows if r["camera"] == camera]

    for obj in ["tissue", "bin1", "bin2", "gripper"]:

        best = max(
            camera_rows,
            key=lambda r: (
                number(r, obj+"_iou"),
                -number(r, obj+"_error")
            )
        )

        print(
            camera,
            obj,
            "IOU:", round(number(best, obj+"_iou"), 5),
            "ERROR:", round(number(best, obj+"_error"), 2),
            "OFFSET_MM:",
            [
                number(best, "dx_mm"),
                number(best, "dy_mm"),
                number(best, "dz_mm")
            ],
            "SEED:", best["seed_names"]
        )

print("\n========== FINAL ==========")

for camera, seeds in report["results"].items():

    improved = sum(
        x["delta"]["mean_iou"] > 0
        and x["delta"]["mean_center_error"] < 0
        for x in seeds.values()
    )

    print(
        camera,
        "SEEDS:", len(seeds),
        "JOINT_IMPROVEMENTS:", improved
    )

path = OUT / "B407_12_53_7_10_REPORT.json"

path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("REPORT:", path)
print("SOURCE_CSV_UNCHANGED: TRUE")
print("XML_MODIFIED: FALSE")
print("SIMULATION_STEPPED: FALSE")
print("HARDWARE_CONNECTED: FALSE")
print("TORQUE_ENABLE: FALSE")
print("ACTIVE_SCALE: 0.0")
print("========== COMPLETE ==========")
