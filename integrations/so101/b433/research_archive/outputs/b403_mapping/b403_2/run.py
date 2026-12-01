import os
import ast
import json
from pathlib import Path

assert os.environ.get("ACTIVE_SCALE") == "0.0"
assert os.environ.get("SO101_HARDWARE_APPROVED") == "0"

ROOT = Path.cwd()

SOURCE = ROOT / (
    "outputs/b398_vla/b398_4_evaluation/"
    "b398_3_14_compare.py"
)

DATA_ROOT = (
    Path.home()
    / ".cache/huggingface/lerobot/local"
)

OUT = ROOT / "outputs/b403_mapping/b403_2"

tree = ast.parse(
    SOURCE.read_text(encoding="utf-8")
)

names = None

for node in tree.body:
    if isinstance(node, ast.Assign):
        for target in node.targets:
            if (
                isinstance(target, ast.Name)
                and target.id == "DATASETS"
            ):
                names = ast.literal_eval(node.value)

assert names is not None
assert len(names) == 10

keywords = (
    "use_degrees",
    "norm_mode",
    "motor_norm",
    "robot_type",
    "robot_config",
    "calibration",
    "degrees",
    "radians",
    "units",
)

records = []

print("========== B403.2 HISTORICAL DATASET AUDIT ==========")

for name in names:

    root = DATA_ROOT / name

    assert root.is_dir(), f"MISSING_DATASET: {root}"

    record = {
        "dataset": name,
        "metadata_files": [],
        "unit_evidence": [],
    }

    print()
    print("DATASET:", name)

    # 只检查元数据及配置，不扫描视频或Parquet。
    candidates = []

    for folder in [
        root / "meta",
        root / "config",
        root / "configs",
    ]:
        if folder.is_dir():
            candidates.extend(
                p
                for p in folder.rglob("*")
                if p.is_file()
                and p.suffix.lower() in {
                    ".json",
                    ".yaml",
                    ".yml",
                    ".toml",
                }
            )

    for path in sorted(set(candidates)):

        # 避免读取过大的统计文件。
        if path.stat().st_size > 2_000_000:
            continue

        relative = str(path.relative_to(root))

        record["metadata_files"].append(relative)

        text = path.read_text(
            encoding="utf-8",
            errors="replace",
        )

        if path.name == "info.json":
            try:
                info = json.loads(text)

                print(
                    "INFO_FEATURES:",
                    json.dumps(
                        {
                            k: info.get("features", {}).get(k)
                            for k in [
                                "observation.state",
                                "action",
                            ]
                        },
                        ensure_ascii=False,
                    ),
                )

                print(
                    "ROBOT_TYPE:",
                    info.get("robot_type"),
                )

            except (ValueError, TypeError):
                print("INFO_PARSE_FAILED:", relative)

        for line_number, line in enumerate(
            text.splitlines(),
            start=1,
        ):
            if any(
                keyword in line.lower()
                for keyword in keywords
            ):
                evidence = {
                    "file": relative,
                    "line": line_number,
                    "text": line[:300],
                }

                record["unit_evidence"].append(evidence)

                if len(record["unit_evidence"]) <= 15:
                    print(
                        f"EVIDENCE {relative}:{line_number}:",
                        line[:200],
                    )

    print(
        "METADATA_FILES:",
        len(record["metadata_files"]),
    )

    print(
        "UNIT_EVIDENCE_LINES:",
        len(record["unit_evidence"]),
    )

    records.append(record)

# 不把字段名或源码默认值误判为历史配置证据。
report = {
    "stage": "B403.2",
    "datasets_checked": len(records),
    "records": records,
    "historical_use_degrees_verified": False,
    "coordinate_alignment_verified": False,
    "gripper_mapping_verified": False,
    "simulation_stepped": False,
    "hardware_deployment_allowed": False,
    "active_scale": 0.0,
}

path = OUT / "B403_2_REPORT.json"

path.write_text(
    json.dumps(
        report,
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)

print()
print("========== B403.2 FINAL ==========")

print("DATASETS_CHECKED:", len(records))

print(
    "DATASETS_WITH_UNIT_EVIDENCE:",
    sum(
        bool(r["unit_evidence"])
        for r in records
    ),
)

print("HISTORICAL_USE_DEGREES_VERIFIED: False")
print("COORDINATE_ALIGNMENT_VERIFIED: False")
print("GRIPPER_MAPPING_VERIFIED: False")
print("SIMULATION_STEPPED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_DEPLOYMENT_ALLOWED: False")
print("REPORT:", path)
