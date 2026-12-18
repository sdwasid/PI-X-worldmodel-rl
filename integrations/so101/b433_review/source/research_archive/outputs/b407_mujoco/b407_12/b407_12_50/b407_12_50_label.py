import cv2
import json
from pathlib import Path

ROOT = Path.home() / "Projects/SO101-ACT-Residual-PPO"

SRC = ROOT / "outputs/b407_mujoco/b407_12/b407_12_41"
OUT = ROOT / "outputs/b407_mujoco/b407_12/b407_12_50"
OUT.mkdir(parents=True, exist_ok=True)

IMAGES = {
    "front": SRC / "B407_12_41_EP37_FRAME000_front.png",
    "wrist": SRC / "B407_12_41_EP37_FRAME000_wrist.png",
}

result = {
    "stage": "B407.12.50.1",
    "episode": 37,
    "frame": 0,
    "coordinate_system": "pixel_xy_top_left",
    "annotations": {},
}

for camera, path in IMAGES.items():
    assert path.is_file(), f"IMAGE_MISSING: {path}"

    img = cv2.imread(str(path))
    assert img is not None

    h, w = img.shape[:2]

    print(f"\n===== LABEL {camera.upper()} =====")
    print("请框选目标物体，按 Enter 确认。")
    print("按 C 可取消当前选择并重新框选。")

    window = f"B407.12.50 - {camera}"

    x, y, bw, bh = cv2.selectROI(
        window,
        img,
        showCrosshair=True,
        fromCenter=False,
    )

    cv2.destroyWindow(window)

    if bw <= 0 or bh <= 0:
        raise RuntimeError(
            f"INVALID_OR_CANCELLED_BBOX: {camera}"
        )

    bbox = [
        int(x),
        int(y),
        int(x + bw - 1),
        int(y + bh - 1),
    ]

    center = [
        float(x + (bw - 1) / 2),
        float(y + (bh - 1) / 2),
    ]

    result["annotations"][camera] = {
        "image": str(path),
        "image_size": [w, h],
        "bbox_xyxy": bbox,
        "bbox_center": center,
        "annotation_type": "manual_visible_object_bbox",
    }

    preview = img.copy()

    cv2.rectangle(
        preview,
        (bbox[0], bbox[1]),
        (bbox[2], bbox[3]),
        (0, 255, 0),
        2,
    )

    cv2.circle(
        preview,
        (round(center[0]), round(center[1])),
        4,
        (0, 0, 255),
        -1,
    )

    cv2.imwrite(
        str(OUT / f"B407_12_50_{camera}_LABELED.png"),
        preview,
    )

    print("BBOX:", bbox)
    print("CENTER:", center)

output = OUT / "B407_12_50_REAL_LABELS.json"

output.write_text(
    json.dumps(result, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

print("\n========== FINAL ==========")
print("FRONT_LABEL: PASS")
print("WRIST_LABEL: PASS")
print("LABEL_COUNT:", len(result["annotations"]))
print("JSON:", output)
print("XML_MODIFIED: FALSE")
print("HARDWARE_CONNECTED: FALSE")
print("SIMULATION_STEPPED: FALSE")
print("========== B407.12.50.1 COMPLETE ==========")
