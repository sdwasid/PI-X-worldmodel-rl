import os
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

assert os.environ.get("ACTIVE_SCALE") == "0.0"
assert os.environ.get("MUJOCO_GL") == "egl"

for key in (
    "SO101_HARDWARE_CONNECT_APPROVED",
    "SO101_HARDWARE_SETUP_APPROVED",
    "SO101_HARDWARE_TORQUE_APPROVED",
    "SO101_HARDWARE_APPROVED",
):
    assert not os.environ.get(key), key

ROOT = Path("outputs/b386_mujoco").resolve()
OUT = ROOT / "b386_9_109"

report_path = OUT / "camera_audit.json"

report = json.loads(report_path.read_text())

assert report["dual_camera_mapping_ready"]

model = mujoco.MjModel.from_xml_path(
    report["scene"]
)

data = mujoco.MjData(model)
mujoco.mj_forward(model, data)

# 640x480真实仿真渲染，非占位图。
model.vis.global_.offwidth = max(
    model.vis.global_.offwidth,
    640,
)

model.vis.global_.offheight = max(
    model.vis.global_.offheight,
    480,
)

print("========== B386.9.109 OFFSCREEN RENDER ==========", flush=True)

results = {}

with mujoco.Renderer(
    model,
    height=480,
    width=640,
) as renderer:

    for label, key in (
        ("front", "front_candidates"),
        ("wrist", "wrist_candidates"),
    ):
        camera_name = report[key][0]

        renderer.update_scene(
            data,
            camera=camera_name,
        )

        image = renderer.render().copy()

        assert image.shape == (480, 640, 3)
        assert np.isfinite(image).all()

        output = OUT / f"{label}_mujoco.png"

        Image.fromarray(image).save(output)

        results[label] = {
            "camera": camera_name,
            "shape": list(image.shape),
            "path": str(output),
            "pixel_std": float(image.std()),
        }

        print(
            label.upper(),
            "CAMERA:",
            camera_name,
            "IMAGE_SHAPE:",
            list(image.shape),
            "PIXEL_STD:",
            round(float(image.std()), 5),
            flush=True,
        )

report["render_executed"] = True
report["render_results"] = results

report_path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8",
)

print("\n========== FINAL VERDICT ==========", flush=True)
print("MUJOCO_FRONT_RENDER: PASS", flush=True)
print("MUJOCO_WRIST_RENDER: PASS", flush=True)
print("DUAL_CAMERA_RESOLUTION: 640x480", flush=True)
print("ACT_VISUAL_CLOSED_LOOP: NO", flush=True)
print("REAL_ROBOT_CONNECTION: NO", flush=True)
print("TORQUE_ENABLE: NO", flush=True)
print("PPO_TRAINING: NO", flush=True)
print("ACTIVE_SCALE: 0.0", flush=True)
print("B386_9_109_RENDER_COMPLETE", flush=True)
