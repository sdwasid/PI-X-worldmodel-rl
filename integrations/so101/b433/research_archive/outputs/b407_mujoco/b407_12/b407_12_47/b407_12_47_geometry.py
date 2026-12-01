import cv2
import json
import numpy as np
from pathlib import Path

ROOT = Path.home() / "Projects/SO101-ACT-Residual-PPO"

REAL = ROOT / "outputs/b407_mujoco/b407_12/b407_12_41/B407_12_41_EP37_FRAME000_front.png"
SIM = ROOT / "outputs/b407_mujoco/b407_12/b407_12_41/B407_12_41_4_SIM_front.png"

OUT = ROOT / "outputs/b407_mujoco/b407_12/b407_12_47"
OUT.mkdir(parents=True, exist_ok=True)

print("========== B407.12.47 START ==========")

def load(path):
    assert path.is_file(), f"MISSING:{path}"
    img = cv2.imread(str(path))
    assert img is not None
    assert img.shape == (480, 640, 3)
    return img

real = load(REAL)
sim = load(SIM)

gray_real = cv2.cvtColor(real, cv2.COLOR_BGR2GRAY)
gray_sim = cv2.cvtColor(sim, cv2.COLOR_BGR2GRAY)

orb = cv2.ORB_create(
    nfeatures=5000,
    scaleFactor=1.2,
    nlevels=8,
    edgeThreshold=15,
    fastThreshold=8
)

kp_real, des_real = orb.detectAndCompute(gray_real, None)
kp_sim, des_sim = orb.detectAndCompute(gray_sim, None)

print("REAL KEYPOINTS:", len(kp_real))
print("SIM KEYPOINTS:", len(kp_sim))

assert des_real is not None and des_sim is not None

matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

pairs = matcher.knnMatch(des_sim, des_real, k=2)

good = [
    m for m, n in pairs
    if m.distance < 0.75 * n.distance
]

print("GOOD MATCHES:", len(good))

assert len(good) >= 8, "INSUFFICIENT_FEATURE_MATCHES"

src = np.float32([
    kp_sim[m.queryIdx].pt for m in good
]).reshape(-1, 1, 2)

dst = np.float32([
    kp_real[m.trainIdx].pt for m in good
]).reshape(-1, 1, 2)

# 1. Partial affine transformation
A, mask_a = cv2.estimateAffinePartial2D(
    src, dst,
    method=cv2.RANSAC,
    ransacReprojThreshold=4.0,
    maxIters=10000,
    confidence=0.995
)

# 2. Full affine transformation
F, mask_f = cv2.estimateAffine2D(
    src, dst,
    method=cv2.RANSAC,
    ransacReprojThreshold=4.0,
    maxIters=10000,
    confidence=0.995
)

# 3. Projective homography
H, mask_h = cv2.findHomography(
    src, dst,
    cv2.RANSAC,
    4.0,
    maxIters=10000,
    confidence=0.995
)

def evaluate(name, matrix, mode, inliers):

    if matrix is None:
        print(name, "FAILED")
        return None

    if mode == "affine":
        warped = cv2.warpAffine(
            sim, matrix, (640, 480),
            flags=cv2.INTER_LINEAR
        )
        valid = cv2.warpAffine(
            np.ones((480, 640), dtype=np.uint8),
            matrix, (640, 480),
            flags=cv2.INTER_NEAREST
        )
    else:
        warped = cv2.warpPerspective(
            sim, matrix, (640, 480),
            flags=cv2.INTER_LINEAR
        )
        valid = cv2.warpPerspective(
            np.ones((480, 640), dtype=np.uint8),
            matrix, (640, 480),
            flags=cv2.INTER_NEAREST
        )

    valid_mask = valid > 0

    if valid_mask.sum() < 640 * 480 * 0.5:
        return None

    diff = np.abs(
        real.astype(np.float32) -
        warped.astype(np.float32)
    )

    mae = float(diff[valid_mask].mean())

    overlay = cv2.addWeighted(real, 0.5, warped, 0.5, 0)

    cv2.imwrite(str(OUT / f"{name}_warped.png"), warped)
    cv2.imwrite(str(OUT / f"{name}_overlay.png"), overlay)
    cv2.imwrite(str(OUT / f"{name}_valid.png"), valid * 255)

    return {
        "name": name,
        "matrix": matrix.tolist(),
        "inliers": int(inliers.sum()),
        "inlier_ratio": float(inliers.mean()),
        "valid_coverage": float(valid_mask.mean()),
        "mae_valid_region": mae,
        "warped": f"{name}_warped.png",
        "overlay": f"{name}_overlay.png"
    }

results = []

for name, matrix, mode, mask in [
    ("PARTIAL_AFFINE", A, "affine", mask_a),
    ("FULL_AFFINE", F, "affine", mask_f),
    ("HOMOGRAPHY", H, "projective", mask_h)
]:

    result = evaluate(
        name, matrix, mode, mask
    )

    if result:
        results.append(result)
        print(
            name,
            "INLIERS=", result["inliers"],
            "COVERAGE=", round(result["valid_coverage"], 4),
            "MAE=", round(result["mae_valid_region"], 3)
        )

# Feature correspondence image
match_image = cv2.drawMatches(
    sim, kp_sim,
    real, kp_real,
    good[:150], None,
    flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
)

cv2.imwrite(
    str(OUT / "B407_12_47_FEATURE_MATCHES.png"),
    match_image
)

report = {
    "stage": "B407.12.47",
    "real_image": str(REAL),
    "sim_image": str(SIM),
    "real_keypoints": len(kp_real),
    "sim_keypoints": len(kp_sim),
    "good_matches": len(good),
    "candidates": results,
    "simulation_stepped": False,
    "hardware_connected": False,
    "torque_enabled": False,
    "action_executed": False
}

(OUT / "B407_12_47_REPORT.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n========== FINAL ==========")
print("CANDIDATES:", len(results))
print("REPORT:", OUT / "B407_12_47_REPORT.json")
print("FEATURE MATCHES:", OUT / "B407_12_47_FEATURE_MATCHES.png")
print("SIMULATION_STEPPED: FALSE")
print("HARDWARE_CONNECTED: FALSE")
print("TORQUE_ENABLE: FALSE")
print("ACTION_EXECUTED: FALSE")
print("========== B407.12.47 COMPLETE ==========")
