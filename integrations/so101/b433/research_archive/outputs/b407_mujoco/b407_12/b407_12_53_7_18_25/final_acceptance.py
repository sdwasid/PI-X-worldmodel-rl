import json
import shutil
from pathlib import Path

ROOT = Path.cwd()
SRC = ROOT / "outputs/b407_mujoco/b407_12/b407_12_53_7_18_24"
OUT = ROOT / "outputs/b407_mujoco/b407_12/b407_12_53_7_18_25"

report = json.loads(
    (SRC / "JOINT_VALIDATION_REPORT.json").read_text()
)

assert report["camera_count"] == 2
assert report["rgb_images"] == 10

rows = []

for ep in report["episodes"]:
    ep_id = ep["episode"]

    for camera in ["front_cam", "wrist_cam"]:
        objects = ep["cameras"][camera]

        for obj in ["tissue", "gripper"]:
            item = objects[obj]

            valid = (
                item["pixels"] > 0
                and not item["clipped"]
            )

            rows.append({
                "episode": ep_id,
                "camera": camera,
                "object": obj,
                "pixels": item["pixels"],
                "margin": item["margin"],
                "valid": valid
            })

failed = [r for r in rows if not r["valid"]]

assert len(rows) == 20
assert len(failed) == 0, failed

final = {
    "stage": "B407.12.53.7.18.25",
    "source_stage": "B407.12.53.7.18.24",
    "camera_config": report["camera_config"],
    "critical_visual_checks": 20,
    "passed": 20,
    "failed": 0,
    "episodes": [0, 18, 37, 56, 74],
    "cameras": ["front_cam", "wrist_cam"],
    "tissue_and_gripper_unclipped": True,
    "bin_clipping_review_required": True,
    "simulation_stepped": False,
    "hardware_connected": False,
    "torque_enable": False,
    "active_scale": 0.0,
    "status": "PASS"
}

(OUT / "FINAL_ACCEPTANCE_REPORT.json").write_text(
    json.dumps(final, indent=2)
)

shutil.copy2(
    SRC / "FIVE_EPISODE_CONTACT_SHEET.png",
    OUT / "FIVE_EPISODE_CONTACT_SHEET.png"
)

shutil.copy2(
    SRC / "CAMERA_CONFIG.json",
    OUT / "CAMERA_CONFIG.json"
)

print(json.dumps(final, indent=2))
print("\nB407.12.53.7.18.25: PASS")
