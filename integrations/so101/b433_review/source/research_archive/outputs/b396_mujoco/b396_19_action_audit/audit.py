import json
import os
from pathlib import Path

assert os.environ.get("ACTIVE_SCALE") == "0.0"

root = Path.cwd()

evaluation = root / (
    "outputs/b396_mujoco/b396_10_evaluation/"
    "B396_10_RESULTS.json"
)

trajectory = root / (
    "outputs/b396_mujoco/b396_17_hold_diagnosis/"
    "B396_17_RESULTS.json"
)

out = root / (
    "outputs/b396_mujoco/b396_19_action_audit/"
    "B396_19_RESULTS.json"
)

eval_data = json.loads(
    evaluation.read_text(encoding="utf-8")
)

traj_data = json.loads(
    trajectory.read_text(encoding="utf-8")
)

print("========== B396.19 ZERO BASELINE AUDIT ==========")

print("EVALUATION_TOP_LEVEL_KEYS:", list(eval_data))

# 兼容不同的评测结果容器名称。
if isinstance(eval_data, list):
    eval_records = eval_data
else:
    eval_records = next(
        (
            eval_data[key]
            for key in ["results", "records", "episodes"]
            if isinstance(eval_data.get(key), list)
        ),
        None,
    )

assert eval_records is not None, (
    "EVALUATION_RECORDS_NOT_FOUND"
)

zero_results = []

for x in [13.25, 14.25]:

    matches = [
        r for r in eval_records
        if (
            r.get("policy") == "ZERO"
            and abs(float(r.get("x_mm", -999)) - x) < 1e-6
        )
    ]

    print()
    print("POSITION_X_MM:", x)

    for r in matches:
        info = r.get("final_info", {})

        result = {
            "x_mm": x,
            "policy": "ZERO",
            "success": r.get("success"),
            "total_reward": r.get("total_reward"),
            "hold_success_ratio": info.get(
                "hold_success_ratio"
            ),
            "max_slip_mm": info.get(
                "max_slip_mm"
            ),
            "max_rotation_deg": info.get(
                "max_rotation_deg"
            ),
            "collision_frames": info.get(
                "collision_frames"
            ),
        }

        zero_results.append(result)

        print(
            json.dumps(
                result,
                ensure_ascii=False,
                indent=2,
            )
        )

print()
print("========== B396.19 ACTION DATA AUDIT ==========")

action_audit = []

for item in traj_data["results"]:

    rows = item["records"]

    action_fields = sorted({
        key
        for row in rows
        for key in row
        if (
            "action" in key.lower()
            or "residual" in key.lower()
        )
    })

    record = {
        "model": item["model"],
        "x_mm": item["x_mm"],
        "action_fields": action_fields,
        "action_data_available": bool(
            action_fields
        ),
    }

    action_audit.append(record)

    print(
        f"MODEL={item['model']} "
        f"X={item['x_mm']:+.2f} "
        f"ACTION_FIELDS={action_fields}"
    )

result = {
    "experiment": "B396.19",
    "zero_results": zero_results,
    "action_audit": action_audit,
    "active_scale": 0.0,
    "training_started": False,
}

out.write_text(
    json.dumps(
        result,
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)

print()
print("========== B396.19 SUMMARY ==========")

print("ZERO_RECORDS:", len(zero_results))

print(
    "ACTION_DATA_AVAILABLE:",
    all(
        r["action_data_available"]
        for r in action_audit
    )
)

print("RESULT_FILE:", out)
print("ACTIVE_SCALE: 0.0")
print("TRAINING_STARTED: False")
print("B396.19 AUDIT COMPLETE")
