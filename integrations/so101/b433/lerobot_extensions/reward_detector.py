import time
from pathlib import Path

import cv2
import numpy as np


BASE = Path(
    "/home/pc-workzl/Downloads/lerobot061-src/outputs/reward_refs"
)

EMPTY_REF = BASE / "empty_reference_fixed_20261006.jpg"

# 右侧目标盒区域
X1, Y1, X2, Y2 = 365, 251, 593, 438

# 向内缩，避开透明盒边缘
MARGIN = 25

# 实测：
# 空盒 changed_fraction = 0.0000, largest_area = 0
# 有纸巾 changed_fraction = 0.1588, largest_area = 3872
CHANGED_FRACTION_THRESHOLD = 0.04
LARGEST_AREA_THRESHOLD = 1000

PIXEL_THRESHOLD = 18


empty = cv2.imread(str(EMPTY_REF))

if empty is None:
    raise RuntimeError(
        f"Cannot read empty-box reference: {EMPTY_REF}"
    )

empty = cv2.resize(empty, (640, 480))

ix1 = X1 + MARGIN
iy1 = Y1 + MARGIN
ix2 = X2 - MARGIN
iy2 = Y2 - MARGIN

# 读取当前 front 摄像头
cap = cv2.VideoCapture(2)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

time.sleep(1)

# 丢弃启动帧
for _ in range(10):
    cap.read()

frames = []

for _ in range(30):
    ok, frame = cap.read()

    if ok:
        frame = cv2.resize(frame, (640, 480))
        frames.append(frame)

cap.release()

if len(frames) < 20:
    raise RuntimeError(
        f"Not enough camera frames: {len(frames)}"
    )

# 30帧中位数，降低曝光抖动
current = np.median(
    np.stack(frames, axis=0),
    axis=0,
).astype(np.uint8)

empty_roi = empty[iy1:iy2, ix1:ix2]
cur_roi = current[iy1:iy2, ix1:ix2]

empty_g = cv2.cvtColor(
    empty_roi,
    cv2.COLOR_BGR2GRAY,
).astype(np.float32)

cur_g = cv2.cvtColor(
    cur_roi,
    cv2.COLOR_BGR2GRAY,
).astype(np.float32)

# 补偿全局亮度变化
brightness_shift = float(
    np.median(cur_g - empty_g)
)

cur_g = cur_g - brightness_shift

empty_g = np.clip(
    empty_g, 0, 255
).astype(np.uint8)

cur_g = np.clip(
    cur_g, 0, 255
).astype(np.uint8)

empty_g = cv2.GaussianBlur(
    empty_g,
    (7, 7),
    0,
)

cur_g = cv2.GaussianBlur(
    cur_g,
    (7, 7),
    0,
)

diff = cv2.absdiff(
    cur_g,
    empty_g,
)

mask = (
    diff >= PIXEL_THRESHOLD
).astype(np.uint8) * 255

kernel = np.ones(
    (5, 5),
    np.uint8,
)

mask = cv2.morphologyEx(
    mask,
    cv2.MORPH_OPEN,
    kernel,
)

mask = cv2.morphologyEx(
    mask,
    cv2.MORPH_CLOSE,
    kernel,
)

# 只检测目标盒 ROI 上部核心区域。
# 底部透明盒沿容易因反光/曝光产生假阳性。
CORE_TOP_RATIO = 0.55
core_h = int(mask.shape[0] * CORE_TOP_RATIO)
mask = mask[:core_h, :]

changed_fraction = float(
    np.mean(mask > 0)
)

num_labels, labels, stats, centroids = (
    cv2.connectedComponentsWithStats(mask)
)

largest_area = 0

for i in range(1, num_labels):
    largest_area = max(
        largest_area,
        int(stats[i, cv2.CC_STAT_AREA]),
    )


# DEBUG_SAVE_CURRENT_REWARD
# 每次 reward 检测都保存本轮真实调试图
debug_dir = BASE
debug_dir.mkdir(parents=True, exist_ok=True)

cv2.imwrite(
    str(debug_dir / "reward_current_frame_latest.jpg"),
    current,
)

cv2.imwrite(
    str(debug_dir / "reward_reference_roi_latest.jpg"),
    empty_roi,
)

cv2.imwrite(
    str(debug_dir / "reward_current_roi_latest.jpg"),
    cur_roi,
)

cv2.imwrite(
    str(debug_dir / "reward_diff_mask_latest.jpg"),
    mask,
)

result_debug = cur_roi.copy()

if num_labels > 1:
    largest_idx = 1 + int(
        np.argmax(stats[1:, cv2.CC_STAT_AREA])
    )

    x = int(stats[largest_idx, cv2.CC_STAT_LEFT])
    y = int(stats[largest_idx, cv2.CC_STAT_TOP])
    w = int(stats[largest_idx, cv2.CC_STAT_WIDTH])
    h = int(stats[largest_idx, cv2.CC_STAT_HEIGHT])

    cv2.rectangle(
        result_debug,
        (x, y),
        (x + w, y + h),
        (0, 255, 0),
        2,
    )

    cv2.putText(
        result_debug,
        f"largest_area={largest_area}",
        (5, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 0),
        1,
        cv2.LINE_AA,
    )

cv2.imwrite(
    str(debug_dir / "reward_result_debug_latest.jpg"),
    result_debug,
)

print(
    "debug_images_saved:",
    debug_dir / "reward_current_frame_latest.jpg",
)

# 两个条件同时满足才认为右盒被纸巾占用
# 场景异常保护：
# 正常纸巾进入目标盒会产生中等面积变化；
# 如果变化面积过大，通常说明盒子/摄像头/场景发生了移动。

# ============================================================
# Scene Guard
#
# Task Reward:
#   target ROI 内的 changed_fraction / largest_area
#
# Scene Validity:
#   目标盒固定外沿的 Canny edge alignment
#
# 不再使用 target ROI 的变化量上限判断 INVALID_SCENE，
# 否则真实成功时纸巾造成的大变化也会被误判。
# ============================================================

SCENE_EDGE_SCORE_THRESHOLD = 0.40


def _scene_anchor_edges(image):
    outer = image[
        Y1:Y2,
        X1:X2
    ]

    gray = cv2.cvtColor(
        outer,
        cv2.COLOR_BGR2GRAY,
    )

    gray = cv2.GaussianBlur(
        gray,
        (7, 7),
        0,
    )

    edges = cv2.Canny(
        gray,
        40,
        100,
    )

    h, w = edges.shape

    if h <= 2 * MARGIN or w <= 2 * MARGIN:
        raise RuntimeError(
            "Scene guard ROI too small"
        )

    # 只保留目标盒外围固定结构。
    # 中央区域可能包含纸巾，因此完全排除。
    anchor = np.ones(
        (h, w),
        dtype=np.uint8,
    )

    anchor[
        MARGIN:h-MARGIN,
        MARGIN:w-MARGIN
    ] = 0

    return (
        edges * anchor
    ).astype(np.uint8)


scene_ref_edges = _scene_anchor_edges(
    empty
)

scene_cur_edges = _scene_anchor_edges(
    current
)

scene_kernel = np.ones(
    (5, 5),
    np.uint8,
)

scene_ref_dilated = cv2.dilate(
    scene_ref_edges,
    scene_kernel,
)

scene_cur_dilated = cv2.dilate(
    scene_cur_edges,
    scene_kernel,
)

scene_ref_bool = (
    scene_ref_edges > 0
)

scene_cur_bool = (
    scene_cur_edges > 0
)

scene_ref_count = int(
    np.count_nonzero(
        scene_ref_bool
    )
)

scene_cur_count = int(
    np.count_nonzero(
        scene_cur_bool
    )
)

if (
    scene_ref_count == 0
    or scene_cur_count == 0
):
    scene_reference_match = 0.0
    scene_current_match = 0.0
    scene_edge_score = 0.0

else:
    scene_reference_match = float(
        np.count_nonzero(
            scene_ref_bool
            & (scene_cur_dilated > 0)
        )
        / scene_ref_count
    )

    scene_current_match = float(
        np.count_nonzero(
            scene_cur_bool
            & (scene_ref_dilated > 0)
        )
        / scene_cur_count
    )

    scene_edge_score = float(
        2.0
        * scene_reference_match
        * scene_current_match
        /
        (
            scene_reference_match
            + scene_current_match
            + 1e-12
        )
    )


scene_valid = (
    scene_edge_score
    >= SCENE_EDGE_SCORE_THRESHOLD
)

print(
    f"scene_reference_edge_match: "
    f"{scene_reference_match:.4f}"
)

print(
    f"scene_current_edge_match: "
    f"{scene_current_match:.4f}"
)

print(
    f"scene_edge_score: "
    f"{scene_edge_score:.4f}"
)

print(
    f"scene_edge_threshold: "
    f"{SCENE_EDGE_SCORE_THRESHOLD:.4f}"
)

cv2.imwrite(
    str(
        debug_dir
        / "reward_scene_reference_edges_latest.jpg"
    ),
    scene_ref_edges,
)

cv2.imwrite(
    str(
        debug_dir
        / "reward_scene_current_edges_latest.jpg"
    ),
    scene_cur_edges,
)


occupied = (
    scene_valid
    and changed_fraction >= CHANGED_FRACTION_THRESHOLD
    and largest_area >= LARGEST_AREA_THRESHOLD
)

reward = int(occupied)

if not scene_valid:
    result = "INVALID_SCENE"
else:
    result = "SUCCESS" if reward == 1 else "FAILURE"

print(f"brightness_shift: {brightness_shift:.4f}")
print(f"changed_fraction: {changed_fraction:.4f}")
print(f"largest_component_area: {largest_area}")
print(
    f"changed_fraction_threshold: "
    f"{CHANGED_FRACTION_THRESHOLD:.4f}"
)
print(
    f"largest_area_threshold: "
    f"{LARGEST_AREA_THRESHOLD}"
)
print(f"reward: {reward}")
print(f"RESULT: {result}")
