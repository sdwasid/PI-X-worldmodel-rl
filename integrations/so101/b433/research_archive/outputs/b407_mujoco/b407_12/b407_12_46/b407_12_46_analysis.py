import json
import csv
import numpy as np
from pathlib import Path

ROOT = Path.home() / "Projects/SO101-ACT-Residual-PPO"

SRC = ROOT / "outputs/b407_mujoco/b407_12/b407_12_45/B407_12_45_REPORT.json"
OUT = ROOT / "outputs/b407_mujoco/b407_12/b407_12_46"

OUT.mkdir(parents=True, exist_ok=True)

KEYS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper"
]

NAMES = [
    "A_REAL_REAL",
    "B_SIM_FRONT",
    "C_SIM_WRIST",
    "D_SIM_SIM"
]

print("========== B407.12.46 START ==========")

assert SRC.is_file(), "SOURCE_REPORT_MISSING"

report = json.loads(SRC.read_text())

records = report["records"]

assert len(records) == 120, len(records)

data = {}

for name in NAMES:
    subset = sorted(
        [x for x in records if x["input"] == name],
        key=lambda x: x["frame"]
    )

    assert len(subset) == 30

    data[name] = np.asarray(
        [x["action"] for x in subset],
        dtype=np.float64
    )

baseline = data["A_REAL_REAL"]

# 每组相对于真实双相机的动作差异
delta = {
    name: data[name] - baseline
    for name in NAMES
}

print("\n===== 1. PER-JOINT ERROR =====")

joint_results = {}

for name in NAMES[1:]:

    values = np.abs(delta[name])

    joint_results[name] = {}

    print("\n", name)

    for j, key in enumerate(KEYS):

        mean_error = float(values[:, j].mean())
        max_error = float(values[:, j].max())

        joint_results[name][key] = {
            "mean_abs_error": mean_error,
            "max_abs_error": max_error
        }

        print(
            f"{key:16s} "
            f"MEAN={mean_error:.5f} "
            f"MAX={max_error:.5f}"
        )

# Front、Wrist、双相机误差交互
print("\n===== 2. CAMERA INTERACTION =====")

interaction = delta["D_SIM_SIM"] - (
    delta["B_SIM_FRONT"] + delta["C_SIM_WRIST"]
)

interaction_result = {}

for j, key in enumerate(KEYS):

    mean_value = float(
        np.mean(np.abs(interaction[:, j]))
    )

    interaction_result[key] = mean_value

    print(
        f"{key:16s} "
        f"INTERACTION_MAE={mean_value:.5f}"
    )

# 每帧偏差变化
print("\n===== 3. TEMPORAL ERROR =====")

temporal = {}

for name in NAMES[1:]:

    values = np.mean(
        np.abs(delta[name]),
        axis=1
    )

    temporal[name] = {
        "first_10_mean": float(values[:10].mean()),
        "middle_10_mean": float(values[10:20].mean()),
        "last_10_mean": float(values[20:].mean()),
        "overall_mean": float(values.mean()),
        "maximum": float(values.max()),
        "worst_frame": int(np.argmax(values))
    }

    print(name, temporal[name])

# 找出偏差最大的帧
print("\n===== 4. WORST FRAMES =====")

worst = []

for name in NAMES[1:]:

    values = np.mean(
        np.abs(delta[name]),
        axis=1
    )

    for frame in np.argsort(values)[-5:][::-1]:

        worst.append({
            "input": name,
            "frame": int(frame),
            "mae": float(values[frame]),
            "joint_errors": np.abs(
                delta[name][frame]
            ).tolist()
        })

        print(
            name,
            "FRAME=", int(frame),
            "MAE=", round(float(values[frame]), 5),
            "JOINT=", np.round(
                np.abs(delta[name][frame]), 4
            ).tolist()
        )

# 导出 CSV
csv_path = OUT / "B407_12_46_JOINT_RESULTS.csv"

with csv_path.open("w", newline="") as f:

    writer = csv.writer(f)

    writer.writerow([
        "input",
        "frame",
        *[x + "_delta" for x in KEYS],
        "action_mae"
    ])

    for name in NAMES[1:]:

        for frame in range(30):

            values = delta[name][frame]

            writer.writerow([
                name,
                frame,
                *values.tolist(),
                float(np.mean(np.abs(values)))
            ])

result = {
    "stage": "B407.12.46",
    "source": str(SRC),
    "frames": 30,
    "joint_names": KEYS,
    "per_joint": joint_results,
    "camera_interaction": interaction_result,
    "temporal": temporal,
    "worst_frames": worst,
    "safety": report["safety"],
    "status": "PASS"
}

json_path = OUT / "B407_12_46_REPORT.json"

json_path.write_text(
    json.dumps(result, indent=2),
    encoding="utf-8"
)

md = [
    "# B407.12.46 ACT 视觉迁移误差分解",
    "",
    "## 1. 各关节误差",
    "",
    "|输入|关节|平均绝对偏差|最大绝对偏差|",
    "|---|---|---:|---:|"
]

for name, joints in joint_results.items():
    for key, value in joints.items():
        md.append(
            f"|{name}|{key}|"
            f"{value['mean_abs_error']:.5f}|"
            f"{value['max_abs_error']:.5f}|"
        )

md.extend([
    "",
    "## 2. 相机交互误差",
    "",
    "|关节|交互 MAE|",
    "|---|---:|"
])

for key, value in interaction_result.items():
    md.append(f"|{key}|{value:.5f}|")

md.extend([
    "",
    "## 3. 时间变化",
    "",
    "|输入|前10帧|中10帧|后10帧|整体|",
    "|---|---:|---:|---:|---:|"
])

for name, value in temporal.items():
    md.append(
        f"|{name}|{value['first_10_mean']:.5f}|"
        f"{value['middle_10_mean']:.5f}|"
        f"{value['last_10_mean']:.5f}|"
        f"{value['overall_mean']:.5f}|"
    )

md_path = OUT / "B407_12_46_SUMMARY.md"

md_path.write_text("\n".join(md), encoding="utf-8")

print("\n========== FINAL ==========")
print("CSV:", csv_path)
print("JSON:", json_path)
print("MD:", md_path)
print("STATUS: PASS")
print("NEW_INFERENCE: FALSE")
print("HARDWARE_CONNECTED: FALSE")
print("ACTION_EXECUTED: FALSE")
print("========== B407.12.46 COMPLETE ==========")
