import os
import json
import ast
import re
from pathlib import Path

assert os.environ.get("ACTIVE_SCALE") == "0.0"
assert os.environ.get("SO101_HARDWARE_APPROVED") == "0"

ROOT = Path.cwd()
B396 = ROOT / "outputs/b396_mujoco"
OUT = ROOT / "outputs/b400_mujoco/b400_1"

print("========== B400.1 B396 BASELINE ==========")

report_path = (
    B396
    / "B396_FINAL/B396_FINAL_REPORT.json"
)

print("REPORT_EXISTS:", report_path.is_file())

if report_path.is_file():

    report = json.loads(
        report_path.read_text(encoding="utf-8")
    )

    print(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        )[:10000]
    )

print()
print("========== B400.1 MUJOCO MODEL FILES ==========")

models = []

for base in [
    ROOT / "assets",
    ROOT / "configs",
    ROOT / "src",
    ROOT / "scripts",
    B396,
]:

    if not base.exists():
        continue

    for suffix in ["*.xml", "*.mjb"]:

        for path in base.rglob(suffix):

            models.append(path)

for path in models[:60]:
    print("MODEL:", path)

print("MODEL_COUNT:", len(models))

print()
print("========== B400.1 SIMULATION ENTRYPOINTS ==========")

patterns = [
    "mujoco.MjModel",
    "mujoco.MjData",
    "mujoco.mj_step",
    "data.ctrl",
    "mj_name2id",
    "qpos",
]

candidates = []

for base in [
    ROOT / "scripts",
    ROOT / "src",
    B396,
]:

    if not base.exists():
        continue

    for path in base.rglob("*.py"):

        if path.stat().st_size > 500000:
            continue

        try:
            source = path.read_text(
                encoding="utf-8",
                errors="replace",
            )
        except Exception:
            continue

        matches = [
            p for p in patterns
            if p in source
        ]

        if len(matches) >= 3:

            candidates.append(
                (path, matches)
            )

for path, matches in candidates[:40]:

    print()
    print("SCRIPT:", path)
    print("MATCHES:", ",".join(matches))

print("ENTRYPOINT_COUNT:", len(candidates))

print()
print("========== B400.1 ACTION / STATE MAPPING ==========")

keywords = re.compile(
    r"actuator|joint|qpos|qvel|data\.ctrl|"
    r"mj_step|control|action|degrees|radians",
    re.IGNORECASE,
)

for path, matches in candidates[:8]:

    print()
    print("FILE:", path)

    lines = path.read_text(
        encoding="utf-8",
        errors="replace",
    ).splitlines()

    count = 0

    for i, line in enumerate(lines, 1):

        if keywords.search(line):

            print(
                f"{i}: {line[:180]}"
            )

            count += 1

        if count >= 35:
            break

print()
print("========== B400.1 FINAL ==========")

print("B396_REPORT_FOUND:", report_path.is_file())
print("MUJOCO_MODEL_COUNT:", len(models))
print("SIMULATION_ENTRYPOINT_COUNT:", len(candidates))
print("HARDWARE_CONNECTION_ATTEMPTED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_DEPLOYMENT_ALLOWED: False")

result = {
    "stage": "B400.1",
    "b396_report_found": report_path.is_file(),
    "mujoco_models": [
        str(x) for x in models
    ],
    "simulation_entrypoints": [
        {
            "path": str(path),
            "matches": matches,
        }
        for path, matches in candidates
    ],
    "action_mapping_verified": False,
    "hardware_deployment_allowed": False,
    "active_scale": 0.0,
}

report_out = (
    OUT / "B400_1_AUDIT_REPORT.json"
)

report_out.write_text(
    json.dumps(
        result,
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)

print("REPORT:", report_out)
