import os
import json
import re
from pathlib import Path

assert os.environ.get("ACTIVE_SCALE") == "0.0"
assert os.environ.get("SO101_HARDWARE_APPROVED") == "0"

ROOT = Path.cwd()
LEROBOT = Path.home() / "Downloads/lerobot061-src"
OUT = ROOT / "outputs/b400_mujoco/b400_4"

FILES = [
    ROOT / "outputs/b386_mujoco/b386_9_99/act_mujoco_mapping_audit.json",
    ROOT / "outputs/b396_mujoco/b396_62_actuator_mapping/audit.py",
    ROOT / "outputs/b396_mujoco/b396_62_contact_force/run.py",
    LEROBOT / "src/lerobot/robots/so_follower/config_so_follower.py",
    LEROBOT / "src/lerobot/robots/so_follower/so_follower.py",
]

PATTERN = re.compile(
    r"use_degrees|MotorNormMode|RANGE_0_100|"
    r"send_action|Goal_Position|gripper|"
    r"from_xml_path|deg2rad|rad2deg|"
    r"normalization_mapping|MEAN_STD|"
    r"unnormaliz|delta_joint|"
    r"action.*unit|unit.*action",
    re.IGNORECASE,
)

print("========== B400.4.2 SOURCE EVIDENCE ==========")

evidence = []

for path in FILES:
    print()
    print("FILE:", path)
    print("EXISTS:", path.is_file())

    if not path.is_file():
        continue

    lines = path.read_text(
        encoding="utf-8",
        errors="replace",
    ).splitlines()

    matches = [
        (i + 1, line.strip())
        for i, line in enumerate(lines)
        if PATTERN.search(line)
    ]

    for lineno, line in matches[:55]:
        print(f"{lineno}: {line[:180]}")

    evidence.append({
        "file": str(path),
        "matches": [
            {"line": n, "text": t}
            for n, t in matches
        ],
    })

print()
print("========== B400.4.2 MODEL CONFIG ==========")

MODEL = ROOT / (
    "outputs/b398_vla/b398_3_finetune/"
    "B398_3_6_SMOLVLA_1000/"
    "checkpoints/001000/pretrained_model"
)

for name in [
    "config.json",
    "preprocessor_config.json",
    "postprocessor_config.json",
]:

    path = MODEL / name

    print("FILE:", path)
    print("EXISTS:", path.is_file())

    if not path.is_file():
        continue

    try:
        obj = json.loads(path.read_text())
    except Exception as e:
        print("READ_ERROR:", repr(e))
        continue

    for key, value in obj.items():
        if any(
            x in key.lower()
            for x in [
                "action",
                "normalization",
                "delta",
                "feature",
                "input",
                "output",
            ]
        ):
            print(
                key,
                json.dumps(
                    value,
                    ensure_ascii=False,
                    default=str,
                )[:1200],
            )

print()
print("========== B400.4.2 DATASET CONFIG CANDIDATES ==========")

DATASET = Path.home() / (
    ".cache/huggingface/lerobot/local/"
    "so101_pick_place_left_to_right_final75"
)

for path in [
    DATASET / "meta/info.json",
    DATASET / "meta/stats.json",
    DATASET / "meta/tasks.jsonl",
]:

    print("FILE:", path)
    print("EXISTS:", path.is_file())

    if path.is_file() and path.name == "info.json":
        obj = json.loads(path.read_text())

        print("ROBOT_TYPE:", obj.get("robot_type"))
        print("FPS:", obj.get("fps"))

        features = obj.get("features", {})

        for key in [
            "action",
            "observation.state",
        ]:
            print(
                key,
                json.dumps(
                    features.get(key),
                    ensure_ascii=False,
                ),
            )

report = {
    "stage": "B400.4.2",
    "evidence": evidence,
    "action_units_verified": False,
    "gripper_mapping_verified": False,
    "simulation_stepped": False,
    "hardware_deployment_allowed": False,
    "active_scale": 0.0,
}

path = OUT / "B400_4_2_EVIDENCE.json"

path.write_text(
    json.dumps(
        report,
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)

print()
print("========== B400.4.2 FINAL ==========")
print("SOURCE_FILES_FOUND:", len(evidence))
print("ACTION_UNITS_VERIFIED: False")
print("GRIPPER_MAPPING_VERIFIED: False")
print("SIMULATION_STEPPED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_DEPLOYMENT_ALLOWED: False")
print("REPORT:", path)
