import json
import os
import sys
import inspect
from pathlib import Path

import numpy as np

ROOT = Path.cwd()
OUT = ROOT / "outputs/b396_mujoco/b396_29_contact_audit"

assert os.environ.get("ACTIVE_SCALE") == "0.0"

sys.path.insert(
    0,
    str(ROOT / "outputs/b395_mujoco/b395_2_random_reset")
)

from randomized_env import RandomizedSO101Env

result = {
    "experiment": "B396.29",
    "active_scale": 0.0,
    "simulation_started": False,
    "training_started": False,
}

print("========== B396.29 CONTACT AUDIT ==========")

print()
print("===== ENVIRONMENT SOURCE =====")

source_file = inspect.getfile(RandomizedSO101Env)
print("SOURCE_FILE:", source_file)

source = inspect.getsource(RandomizedSO101Env)

keywords = [
    "friction",
    "solref",
    "solimp",
    "contact",
    "geom",
    "mj_contactForce",
    "condim",
    "margin",
    "gap",
]

for keyword in keywords:
    matches = [
        (i, line.strip())
        for i, line in enumerate(source.splitlines(), 1)
        if keyword.lower() in line.lower()
    ]

    print()
    print("KEYWORD:", keyword)
    print("MATCH_COUNT:", len(matches))

    for line_no, line in matches[:20]:
        print(f"  {line_no}: {line[:180]}")

    result[f"source_{keyword}_matches"] = [
        {"line": n, "text": line}
        for n, line in matches
    ]

print()
print("===== MUJOCO XML / ASSET FILES =====")

files = []

for folder in [
    ROOT / "outputs/b394_mujoco",
    ROOT / "outputs/b395_mujoco",
    ROOT / "outputs/b396_mujoco",
]:
    if folder.exists():
        for path in folder.rglob("*"):
            if path.suffix.lower() in [".xml", ".mjcf"]:
                files.append(path)

for path in sorted(set(files)):
    print("XML:", path)
    result.setdefault("xml_files", []).append(str(path))

print()
print("===== STATIC XML CONTACT PARAMETERS =====")

xml_records = []

for path in sorted(set(files)):

    try:
        text = path.read_text(encoding="utf-8")
    except Exception:
        continue

    lines = text.splitlines()

    matches = []

    for i, line in enumerate(lines, 1):
        if any(
            key in line.lower()
            for key in [
                "friction=",
                "solref=",
                "solimp=",
                "condim=",
                "<contact",
                "<pair",
            ]
        ):
            matches.append({
                "line": i,
                "text": line.strip()[:250],
            })

    if matches:
        print()
        print("FILE:", path)

        for item in matches[:30]:
            print(
                f"  {item['line']}: {item['text']}"
            )

        xml_records.append({
            "file": str(path),
            "matches": matches,
        })

result["xml_contact_parameters"] = xml_records

print()
print("===== CONTACT API AVAILABILITY =====")

try:
    import mujoco

    result["mujoco_version"] = getattr(
        mujoco, "__version__", "UNKNOWN"
    )

    for name in [
        "mj_contactForce",
        "mj_jac",
        "mj_jacGeom",
    ]:
        available = hasattr(mujoco, name)
        print(name, available)
        result[f"api_{name}"] = available

except Exception as exc:
    print("MUJOCO_IMPORT_ERROR:", repr(exc))
    result["mujoco_import_error"] = repr(exc)

OUT.mkdir(parents=True, exist_ok=True)

path = OUT / "B396_29_RESULTS.json"

path.write_text(
    json.dumps(
        result,
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)

print()
print("========== B396.29 SUMMARY ==========")
print("SOURCE_AUDITED: True")
print("XML_FILES_FOUND:", len(files))
print("SIMULATION_STARTED: False")
print("TRAINING_STARTED: False")
print("ACTIVE_SCALE: 0.0")
print("RESULT_FILE:", path)
print("B396.29 CONTACT AUDIT COMPLETE")
