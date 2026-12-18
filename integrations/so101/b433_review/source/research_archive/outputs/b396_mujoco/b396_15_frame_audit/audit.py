import json
import os
from pathlib import Path

ROOT = Path.cwd()

assert os.environ.get("ACTIVE_SCALE") == "0.0"

source = (
    ROOT /
    "outputs/b396_mujoco/b396_14_trajectory/"
    "B396_14_TRAJECTORIES.json"
)

out = (
    ROOT /
    "outputs/b396_mujoco/b396_15_frame_audit/"
    "B396_15_RESULTS.json"
)

data = json.loads(
    source.read_text(encoding="utf-8")
)

results = data["results"]

assert len(results) == 4

print("========== B396.15 FRAME AUDIT ==========")

audit_results = []

for trajectory in results:

    name = trajectory["model"]
    x = trajectory["x_mm"]
    rows = trajectory["rows"]

    assert len(rows) == 1400

    all_keys = sorted({
        key
        for row in rows
        for key in row.get("info", {})
    })

    first_info = rows[0].get("info", {})
    middle_info = rows[700].get("info", {})
    last_info = rows[-1].get("info", {})

    print()
    print(f"MODEL={name} X={x:+.2f}mm")
    print("FRAMES:", len(rows))
    print("AVAILABLE_INFO_KEYS:", all_keys)

    print("FIRST_INFO:", first_info)
    print("MIDDLE_INFO:", middle_info)
    print("LAST_INFO:", last_info)

    # 判断是否存在明确的瞬时观测字段。
    instantaneous_candidates = [
        "slip_mm",
        "rotation_deg",
        "hold_stable",
        "hold_success",
        "relative_position_mm",
    ]

    available_instantaneous = [
        key for key in instantaneous_candidates
        if any(
            key in row.get("info", {})
            for row in rows
        )
    ]

    # 累计最大值不能直接作为瞬时滑移。
    cumulative_fields = [
        key for key in [
            "max_slip_mm",
            "max_rotation_deg",
            "hold_success_ratio",
        ]
        if key in all_keys
    ]

    audit = {
        "model": name,
        "x_mm": x,
        "frames": len(rows),
        "available_info_keys": all_keys,
        "instantaneous_candidates": available_instantaneous,
        "cumulative_fields": cumulative_fields,
        "instantaneous_diagnostics_available": bool(
            available_instantaneous
        ),
    }

    audit_results.append(audit)

    print(
        "INSTANTANEOUS_FIELDS:",
        available_instantaneous
    )

    print(
        "CUMULATIVE_FIELDS:",
        cumulative_fields
    )

    print(
        "INSTANTANEOUS_DIAGNOSTICS:",
        "AVAILABLE"
        if available_instantaneous
        else "MISSING"
    )

summary = {
    "experiment": "B396.15",
    "trajectories": len(audit_results),
    "total_frames": sum(
        item["frames"]
        for item in audit_results
    ),
    "audit": audit_results,
    "active_scale": 0.0,
    "training_started": False,
}

out.write_text(
    json.dumps(
        summary,
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)

print()
print("========== B396.15 SUMMARY ==========")

print("TRAJECTORIES:", len(audit_results))
print("TOTAL_FRAMES:", summary["total_frames"])

print(
    "ALL_HAVE_INSTANTANEOUS_FIELDS:",
    all(
        item["instantaneous_diagnostics_available"]
        for item in audit_results
    )
)

print("RESULT_FILE:", out)
print("ACTIVE_SCALE:", os.environ["ACTIVE_SCALE"])
print("TRAINING_STARTED: False")
print("B396.15 AUDIT COMPLETE")
