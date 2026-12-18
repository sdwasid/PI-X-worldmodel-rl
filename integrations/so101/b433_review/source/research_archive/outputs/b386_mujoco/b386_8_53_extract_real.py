import os
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = (
    Path.home()
    / ".cache/huggingface/lerobot/local"
    / "so101_pick_place_left_to_right_final75"
)

OUT = Path("outputs/b386_mujoco/b386_8_53")
OUT.mkdir(parents=True, exist_ok=True)

DATA_FILE = ROOT / "data/chunk-000/file-000.parquet"

assert DATA_FILE.is_file(), "PARQUET_NOT_FOUND"

print("========== B386.8.53.2 REAL VIDEO EXTRACTION ==========")

# 读取每帧所属 Episode。
table = pq.read_table(
    DATA_FILE,
    columns=["episode_index"],
)

episode_indices = np.asarray(
    table["episode_index"].to_numpy()
)

total_frames = len(episode_indices)

print("TOTAL_DATA_FRAMES:", total_frames)

# 两路摄像头的视频分段。
video_map = {}

for camera in ["front", "wrist"]:

    folder = (
        ROOT
        / "videos"
        / f"observation.images.{camera}"
    )

    files = sorted(folder.rglob("*.mp4"))

    assert files, f"NO_{camera.upper()}_VIDEOS"

    segments = []
    offset = 0

    for path in files:
        cap = cv2.VideoCapture(str(path))

        assert cap.isOpened(), f"OPEN_FAILED: {path}"

        count = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        cap.release()

        assert count > 0

        segments.append({
            "path": path,
            "start": offset,
            "end": offset + count,
        })

        offset += count

    assert offset == total_frames, (
        f"{camera}: VIDEO_FRAME_MISMATCH "
        f"{offset} != {total_frames}"
    )

    video_map[camera] = segments

    print(
        f"{camera.upper()}_VIDEO_FRAMES:",
        offset,
    )

def extract(camera, global_index):

    for segment in video_map[camera]:

        if (
            segment["start"]
            <= global_index
            < segment["end"]
        ):
            local_index = (
                global_index - segment["start"]
            )

            cap = cv2.VideoCapture(
                str(segment["path"])
            )

            assert cap.isOpened()

            cap.set(
                cv2.CAP_PROP_POS_FRAMES,
                int(local_index),
            )

            ok, frame = cap.read()
            cap.release()

            assert ok, (
                f"FRAME_READ_FAILED: "
                f"{camera} {global_index}"
            )

            print(
                "CAMERA:", camera,
                "GLOBAL_FRAME:", global_index,
                "VIDEO:", segment["path"].name,
                "LOCAL_FRAME:", local_index,
            )

            return Image.fromarray(
                cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB,
                )
            )

    raise RuntimeError(
        f"FRAME_NOT_FOUND: {camera} {global_index}"
    )

for episode in [0, 32]:

    indices = np.flatnonzero(
        episode_indices == episode
    )

    assert len(indices) > 0, (
        f"EPISODE_{episode}_NOT_FOUND"
    )

    assert np.all(np.diff(indices) == 1), (
        f"EPISODE_{episode}_NOT_CONTIGUOUS"
    )

    print(
        "\nEPISODE:", episode,
        "START_GLOBAL_FRAME:", int(indices[0]),
        "END_GLOBAL_FRAME:", int(indices[-1]),
        "FRAMES:", len(indices),
    )

    # 每条示教取 2、6、9 秒附近的同步画面。
    samples = [
        (2, 60),
        (6, 180),
        (9, 270),
    ]

    panels = []

    for seconds, local_index in samples:

        local_index = min(
            local_index,
            len(indices) - 1,
        )

        global_index = int(
            indices[local_index]
        )

        for camera in ["front", "wrist"]:

            img = extract(
                camera,
                global_index,
            )

            # 同一 Episode、同一时间点，
            # Front 与 Wrist 使用相同全局帧索引。
            img = img.resize((640, 480))

            filename = (
                f"real_ep{episode:02d}_"
                f"{camera}_{seconds}s.png"
            )

            path = OUT / filename
            img.save(path)

            print("SAVED:", path)

            panels.append((
                f"Episode {episode} / "
                f"{camera} / {seconds}s",
                img,
            ))

    # 汇总图：左 Front，右 Wrist。
    sheet = Image.new(
        "RGB",
        (1280, 1530),
        "white",
    )

    draw = ImageDraw.Draw(sheet)

    for i, (title, img) in enumerate(panels):

        x = (i % 2) * 640
        y = (i // 2) * 510

        draw.text(
            (x + 10, y + 8),
            title,
            fill="black",
        )

        sheet.paste(
            img,
            (x, y + 30),
        )

    comparison = (
        OUT
        / f"real_episode_{episode:02d}_comparison.png"
    )

    sheet.save(comparison)

    print("COMPARISON_IMAGE:", comparison)

print("\n===== FINAL REPORT =====")

print("DATASET_VERSION: LEROBOT_V3")
print("EPISODES_EXTRACTED: 0, 32")
print("FRONT_WRIST_GLOBAL_FRAME_SYNC: YES")
print("REAL_ROBOT_CONNECTION: NO")
print("DATASET_MODIFIED: NO")
print("ACTIVE_SCALE: 0.0")

print("\nB386_8_53_2_COMPLETE")
