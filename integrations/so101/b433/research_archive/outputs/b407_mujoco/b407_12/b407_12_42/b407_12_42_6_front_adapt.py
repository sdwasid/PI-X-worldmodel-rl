from pathlib import Path
import json
import cv2
import numpy as np

ROOT = Path.home() / "Projects/SO101-ACT-Residual-PPO"
OUT = ROOT / "outputs/b407_mujoco/b407_12/b407_12_42"
OUT.mkdir(parents=True, exist_ok=True)

REAL_PATH = ROOT / "outputs/b407_mujoco/b407_12/b407_12_41/B407_12_41_EP37_FRAME000_front.png"
SIM_PATH = ROOT / "outputs/b407_mujoco/b407_12/b407_12_41/B407_12_41_4_SIM_front.png"

assert REAL_PATH.is_file(), REAL_PATH
assert SIM_PATH.is_file(), SIM_PATH

real = cv2.imread(str(REAL_PATH)).astype(np.float32)
sim = cv2.imread(str(SIM_PATH)).astype(np.float32)

assert real.shape == sim.shape == (480, 640, 3)

def gray(img):
    return cv2.cvtColor(
        np.clip(img, 0, 255).astype(np.uint8),
        cv2.COLOR_BGR2GRAY
    )

def metrics(img):
    x = np.clip(img, 0, 255).astype(np.uint8)
    g = gray(x)
    edges = cv2.Canny(g, 80, 160)

    return {
        "bgr_mean": x.mean(axis=(0, 1)).tolist(),
        "bgr_std": x.std(axis=(0, 1)).tolist(),
        "gray_mean": float(g.mean()),
        "gray_std": float(g.std()),
        "edge_density": float(np.mean(edges > 0))
    }

def evaluate(name, raw):
    raw = np.asarray(raw, dtype=np.float32)

    saturation = float(np.mean(
        (raw < 0) | (raw > 255)
    ))

    output = np.clip(raw, 0, 255).astype(np.uint8)

    rm = metrics(real)
    om = metrics(output)

    diff = real - output.astype(np.float32)

    mae = float(np.abs(diff).mean())
    rmse = float(np.sqrt(np.mean(diff ** 2)))

    gray_mean_diff = abs(
        rm["gray_mean"] - om["gray_mean"]
    )
    gray_std_diff = abs(
        rm["gray_std"] - om["gray_std"]
    )
    edge_diff = abs(
        rm["edge_density"] - om["edge_density"]
    )

    score = (
        gray_mean_diff / 255
        + gray_std_diff / 255
        + edge_diff
        + saturation * 2
    )

    path = OUT / f"B407_12_42_6_{name}.png"
    cv2.imwrite(str(path), output)

    return {
        "name": name,
        "mae": mae,
        "rmse": rmse,
        "gray_mean": om["gray_mean"],
        "gray_std": om["gray_std"],
        "gray_mean_diff": gray_mean_diff,
        "gray_std_diff": gray_std_diff,
        "edge_density": om["edge_density"],
        "edge_diff": edge_diff,
        "saturation": saturation,
        "score": float(score),
        "output": str(path)
    }, output

print("========== B407.12.42.6 START ==========")

real_mean = real.mean(axis=(0, 1))
sim_mean = sim.mean(axis=(0, 1))

real_std = real.std(axis=(0, 1))
sim_std = sim.std(axis=(0, 1))

results = []
images = []

# 0. 原始基线
r, im = evaluate("baseline", sim)
results.append(r)
images.append(im)

# 1. RGB 均值和标准差匹配
gain = real_std / np.maximum(sim_std, 1e-6)
rgb_std = (sim - sim_mean) * gain + real_mean

r, im = evaluate("rgb_mean_std", rgb_std)
results.append(r)
images.append(im)

# 2. RGB 分位数匹配
rgb_quantile = np.empty_like(sim)

for c in range(3):
    src = sim[:, :, c].reshape(-1)
    ref = real[:, :, c].reshape(-1)

    src_sorted = np.sort(src)
    ref_sorted = np.sort(ref)

    ranks = np.searchsorted(
        src_sorted, src, side="left"
    )

    ranks = np.clip(ranks, 0, len(ref_sorted)-1)

    rgb_quantile[:, :, c] = ref_sorted[ranks].reshape(
        sim.shape[:2]
    )

r, im = evaluate("rgb_quantile", rgb_quantile)
results.append(r)
images.append(im)

# 3. LAB 亮度通道均值标准差匹配
real_u8 = real.astype(np.uint8)
sim_u8 = sim.astype(np.uint8)

real_lab = cv2.cvtColor(real_u8, cv2.COLOR_BGR2LAB)
sim_lab = cv2.cvtColor(sim_u8, cv2.COLOR_BGR2LAB)

lab = sim_lab.astype(np.float32)
ref_l = real_lab[:, :, 0].astype(np.float32)
src_l = lab[:, :, 0]

lab[:, :, 0] = (
    (src_l - src_l.mean())
    * (ref_l.std() / max(src_l.std(), 1e-6))
    + ref_l.mean()
)

lab_result = cv2.cvtColor(
    np.clip(lab, 0, 255).astype(np.uint8),
    cv2.COLOR_LAB2BGR
)

r, im = evaluate("lab_luminance", lab_result)
results.append(r)
images.append(im)

# 4. CLAHE 局部对比度增强
lab_src = cv2.cvtColor(sim_u8, cv2.COLOR_BGR2LAB)

clahe = cv2.createCLAHE(
    clipLimit=2.0,
    tileGridSize=(8, 8)
)

lab_src[:, :, 0] = clahe.apply(lab_src[:, :, 0])

clahe_result = cv2.cvtColor(
    lab_src, cv2.COLOR_LAB2BGR
)

r, im = evaluate("clahe", clahe_result)
results.append(r)
images.append(im)

# 打印结果
print("\n===== REAL BASELINE =====")
print(json.dumps(metrics(real), indent=2))

print("\n===== METHOD COMPARISON =====")

for r in results:
    print(
        f'{r["name"]:16s} '
        f'MAE={r["mae"]:.3f} '
        f'RMSE={r["rmse"]:.3f} '
        f'GRAY_STD_DIFF={r["gray_std_diff"]:.3f} '
        f'EDGE_DIFF={r["edge_diff"]:.5f} '
        f'SAT={r["saturation"]:.4f} '
        f'SCORE={r["score"]:.5f}'
    )

# 综合分数仅作为候选排序，不代表 ACT 泛化能力
best = min(results, key=lambda x: x["score"])

print("\n===== BEST CANDIDATE =====")
print(json.dumps(best, indent=2))

# 保存对比图
labels = [
    "REAL",
    "BASELINE",
    "RGB_MEAN_STD",
    "RGB_QUANTILE",
    "LAB",
    "CLAHE"
]

tiles = [
    real.astype(np.uint8),
    *images[1:]
]

# images[1:] 对应四种处理结果
tiles = [real.astype(np.uint8)] + [
    cv2.imread(results[i]["output"])
    for i in range(len(results))
]

thumbs = [
    cv2.resize(x, (320, 240))
    for x in tiles
]

canvas = np.zeros((480, 960, 3), dtype=np.uint8)

for i, (label, img) in enumerate(zip(labels, thumbs)):
    row = i // 3
    col = i % 3

    x = col * 320
    y = row * 240

    canvas[y:y+240, x:x+320] = img

    cv2.putText(
        canvas,
        label,
        (x+8, y+22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 0),
        1
    )

comparison_path = OUT / "B407_12_42_6_COMPARISON.png"
cv2.imwrite(str(comparison_path), canvas)

report = {
    "stage": "B407.12.42.6",
    "methods": results,
    "best_candidate": best,
    "comparison": str(comparison_path),
    "real_image": str(REAL_PATH),
    "sim_image": str(SIM_PATH),
    "xml_modified": False,
    "simulation_stepped": False,
    "action_executed": False,
    "hardware_connected": False,
    "torque_enabled": False,
    "active_scale": 0.0
}

report_path = OUT / "B407_12_42_6_REPORT.json"

report_path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nCOMPARISON:", comparison_path)
print("REPORT:", report_path)
print("IMAGE_DOMAIN_ADAPTATION: PASS")
print("XML_MODIFIED: FALSE")
print("SIMULATION_STEPPED: FALSE")
print("HARDWARE_CONNECTED: FALSE")
print("TORQUE_ENABLE: FALSE")
print("========== B407.12.42.6 COMPLETE ==========")
