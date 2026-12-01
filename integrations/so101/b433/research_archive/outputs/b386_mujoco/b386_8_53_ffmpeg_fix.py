import os
import json
import shutil
import subprocess
from pathlib import Path
from collections import defaultdict

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = (
    Path.home()
    / ".cache/huggingface/lerobot/local"
    / "so101_pick_place_left_to_right_final75"
)

OUT = Path(
    "outputs/b386_mujoco/b386_8_53"
)

OUT.mkdir(parents=True, exist_ok=True)

assert shutil.which("ffmpeg"), "FFMPEG_NOT_INSTALLED"
assert shutil.which("ffprobe"), "FFPROBE_NOT_INSTALLED"

data_file = ROOT / "data/chunk-000/file-000.parquet"
assert data_file.is_file()

episode_ids = np.asarray(
    pq.read_table(
        data_file,
        columns=["episode_index"]
    )["episode_index"].to_numpy()
)

print("========== B386.8.53.3 FFMPEG AV1 FIX ==========")
print("TOTAL_DATA_FRAMES:", len(episode_ids))

# 优先使用 libdav1d 软件解码器。
decoders = subprocess.run(
    ["ffmpeg", "-hide_banner", "-decoders"],
    capture_output=True,
    text=True,
    check=True,
).stdout

decoder = (
    "libdav1d"
    if "libdav1d" in decoders
    else "av1"
)

print("SOFTWARE_DECODER:", decoder)

# 用 ffprobe 获取视频实际帧数，避免触发 OpenCV 解码。
def video_frames(path):
    cmd = [
        "ffprobe",
        "-v", "error",
        "-select_streams", "v:0",
        "-count_frames",
        "-show_entries",
        "stream=nb_read_frames",
        "-of", "json",
        str(path),
    ]

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=True,
    )

    streams = json.loads(result.stdout)["streams"]
    assert streams, path

    return int(streams[0]["nb_read_frames"])

segments = {}

for camera in ("front", "wrist"):
    files = sorted(
        (
            ROOT / "videos"
            / f"observation.images.{camera}"
        ).rglob("*.mp4")
    )

    assert files, camera

    offset = 0
    segments[camera] = []

    for file in files:
        count = video_frames(file)

        segments[camera].append(
            (offset, offset + count, file)
        )

        offset += count

    assert offset == len(episode_ids), (
        camera, offset, len(episode_ids)
    )

    print(
        "CAMERA:", camera,
        "TOTAL_FRAMES:", offset,
        "FILES:", len(files)
    )

# 按文件分组，一次解码提取同一视频中的多个目标帧。
jobs = defaultdict(list)

for ep in (0, 32):
    indices = np.flatnonzero(episode_ids == ep)

    assert len(indices) == 359, (
        ep, len(indices)
    )

    for sec, frame_offset in (
        (2, 60),
        (6, 180),
        (9, 270),
    ):
        global_frame = int(indices[frame_offset])

        for camera in ("front", "wrist"):
            match = [
                (start, end, path)
                for start, end, path
                in segments[camera]
                if start <= global_frame < end
            ]

            assert len(match) == 1

            start, end, path = match[0]
            local_frame = global_frame - start

            jobs[str(path)].append((
                local_frame, ep, camera, sec
            ))

saved = {}

for video, entries in jobs.items():
    entries.sort(key=lambda x: x[0])

    frame_numbers = [x[0] for x in entries]
    assert len(frame_numbers) == len(set(frame_numbers))

    # select 过滤器按解码帧编号精确选择。
    expression = "+".join(
        f"eq(n\\,{n})"
        for n in frame_numbers
    )

    temp = OUT / "_ffmpeg_extract_%03d.png"

    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel", "error",
        "-nostdin",
        "-y",
        "-hwaccel", "none",
        "-c:v", decoder,
        "-i", video,
        "-vf", f"select={expression}",
        "-vsync", "0",
        "-frames:v", str(len(entries)),
        str(temp),
    ]

    print(
        "\nDECODING:",
        Path(video).name,
        "FRAMES:", frame_numbers,
        flush=True
    )

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        raise RuntimeError(
            "FFMPEG_DECODE_FAILED:\n"
            + result.stderr[-3000:]
        )

    for idx, (local, ep, camera, sec) in enumerate(
        entries, start=1
    ):
        src = OUT / f"_ffmpeg_extract_{idx:03d}.png"

        assert src.is_file(), (
            "EXTRACTED_FRAME_NOT_FOUND", src
        )

        dst = OUT / (
            f"real_ep{ep:02d}_{camera}_{sec}s.png"
        )

        src.replace(dst)

        saved[(ep, camera, sec)] = dst

        print("SAVED:", dst)

# 生成两张六宫格对比图。
for ep in (0, 32):
    sheet = Image.new(
        "RGB", (1280, 1530), "white"
    )

    draw = ImageDraw.Draw(sheet)

    for row, sec in enumerate((2, 6, 9)):
        for col, camera in enumerate(
            ("front", "wrist")
        ):
            path = saved[(ep, camera, sec)]

            with Image.open(path) as im:
                frame = im.convert("RGB").resize(
                    (640, 480)
                )

            x = col * 640
            y = row * 510

            draw.text(
                (x + 10, y + 8),
                f"Episode {ep} / {camera} / {sec}s",
                fill="black",
            )

            sheet.paste(frame, (x, y + 30))

    output = OUT / (
        f"real_episode_{ep:02d}_comparison.png"
    )

    sheet.save(output)

    print("COMPARISON_IMAGE:", output)

print("\n===== FINAL REPORT =====")
print("SOFTWARE_DECODER:", decoder)
print("REAL_IMAGES_SAVED:", len(saved))
print("EXPECTED_IMAGES:", 12)
print("OUTPUT_DIR:", OUT.resolve())
print("DATASET_MODIFIED: NO")
print("ACTIVE_SCALE: 0.0")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")

assert len(saved) == 12

print("\nB386_8_53_3_COMPLETE")
