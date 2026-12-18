import json
import os
from pathlib import Path

ROOT = Path.cwd()

assert os.environ.get("ACTIVE_SCALE") == "0.0"

source = (
    ROOT /
    "outputs/b396_mujoco/b396_11_diagnosis/"
    "B396_11_RESULTS.json"
)

out = (
    ROOT /
    "outputs/b396_mujoco/b396_12_failure_analysis/"
    "B396_12_RESULTS.json"
)

data = json.loads(source.read_text(encoding="utf-8"))

comparisons = data["comparisons"]

failures = [
    r for r in comparisons
    if r["status"] == "BOTH_FAIL"
]

assert len(failures) == 2

print("========== B396.12 FAILURE ANALYSIS ==========")

for index, item in enumerate(failures, 1):

    print()
    print(f"FAILURE_{index}")
    print("X_MM:", item["x_mm"])
    print("STATUS:", item["status"])
    print("REWARD_DELTA:", item["reward_delta"])

    print()
    print("B394_FINAL_INFO:")
    print(json.dumps(
        item.get("baseline_final_info", {}),
        indent=2,
        ensure_ascii=False,
    ))

    print()
    print("B396_FINAL_INFO:")
    print(json.dumps(
        item.get("candidate_final_info", {}),
        indent=2,
        ensure_ascii=False,
    ))

print()
print("========== REWARD V3 SOURCE ==========")

reward_source = (
    ROOT /
    "outputs/b394_mujoco/b394_4_ppo_training/"
    "reward_v3_wrapper.py"
)

assert reward_source.exists()

lines = reward_source.read_text(
    encoding="utf-8"
).splitlines()

keywords = [
    "slip_mm",
    "rotation_deg",
    "episode_screen_pass",
    "hold_ratio",
    "collision",
    "reward -=",
]

for number, line in enumerate(lines, 1):

    if any(key in line for key in keywords):
        print(f"{number}: {line.strip()}")

summary = {
    "experiment": "B396.12",
    "failure_count": len(failures),
    "failures": failures,
    "reward_source": str(reward_source),
    "training_started": False,
    "active_scale": 0.0,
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
print("========== B396.12 SUMMARY ==========")
print("COMMON_FAILURES:", len(failures))
print("FAILURE_POSITIONS:", [
    r["x_mm"] for r in failures
])
print("RESULT_FILE:", out)
print("ACTIVE_SCALE:", os.environ["ACTIVE_SCALE"])
print("TRAINING_STARTED: False")
print("B396.12 ANALYSIS COMPLETE")
