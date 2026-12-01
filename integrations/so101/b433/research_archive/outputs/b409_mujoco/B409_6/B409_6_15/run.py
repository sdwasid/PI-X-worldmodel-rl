import os
import re
import sys
import json
import hashlib
import subprocess
from pathlib import Path

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path.cwd()
BASE = ROOT / "outputs/b409_mujoco/B409_6"
SRC = BASE / "B409_6_14"
OUT = BASE / "B409_6_15"

SCENE = ROOT / (
    "outputs/b409_mujoco/B409_4/"
    "scene_b409_bin1_physical.xml"
)

EXPECTED = (
    "36f7921358a162ed09f8e2ba03e8d175"
    "822224fa14993398ce3a0deaf92644aa"
)

assert hashlib.sha256(SCENE.read_bytes()).hexdigest() == EXPECTED

CASES = [
    ("YM4", -4),
    ("YM2", -2),
]

def replace_once(s, old, new, label):
    n = s.count(old)
    assert n == 1, f"{label}: EXPECTED_1_FOUND_{n}"
    return s.replace(old, new, 1)

env = os.environ.copy()
env["ACTIVE_SCALE"] = "0.0"
env.pop("HARDWARE_APPROVED", None)
env["B386_EXPECTED_HASH"] = EXPECTED

results = []

print("========== B409.6.15 GENERATE ==========", flush=True)
print("SCENE_HASH: PASS", flush=True)

for label, offset in CASES:

    ep = 56
    name = "EP56"

    source = SRC / f"B409_6_14_{name}_{label}.py"

    assert source.is_file(), f"MISSING: {source}"

    source_hash_before = hashlib.sha256(
        source.read_bytes()
    ).hexdigest()

    s = source.read_text()

    # 1. HOLD 必须连续10帧真实双指接触。
    old = """        if b611_phase == "HOLD":
            b611_hold_frames += 1

            if b611_hold_frames >= B611_HOLD_FRAMES:"""

    new = """        if b611_phase == "HOLD":
            if both_now:
                b611_hold_frames += 1
            else:
                b611_hold_frames = 0

            if b611_hold_frames >= B611_HOLD_FRAMES:"""

    s = replace_once(s, old, new, "CONSECUTIVE_HOLD")

    # 2. 分别设置 HOLD 和 LIFT 的接触丢失保护。
    old = """        if b611_loss_streak >= 2:
            b611_phase = "ABORT"
            if b611_abort_reason is None:
                b611_abort_reason = "BOTH_CONTACT_LOST_2_FRAMES" """

    # 不依赖结尾空白形式。
    match = re.search(
        r'        if b611_loss_streak >= 2:\n'
        r'            b611_phase = "ABORT"\n'
        r'            if b611_abort_reason is None:\n'
        r'                b611_abort_reason = '
        r'"BOTH_CONTACT_LOST_2_FRAMES"',
        s,
    )

    assert match is not None, "LOSS_GATE_ANCHOR_MISSING"

    replacement = '''        if (
            (b611_phase == "LIFT" and b611_loss_streak >= 2)
            or
            (b611_phase == "HOLD" and b611_loss_streak >= 12)
        ):
            previous_phase = b611_phase
            b611_phase = "ABORT"
            if b611_abort_reason is None:
                b611_abort_reason = (
                    "LIFT_CONTACT_LOST_2_FRAMES"
                    if previous_phase == "LIFT"
                    else "HOLD_CONTACT_LOST_12_FRAMES"
                )'''

    s = s[:match.start()] + replacement + s[match.end():]

    # 3. 抬升速度降低到0.5mm/帧。
    s = replace_once(
        s,
        "B611_LIFT_SPEED_M_PER_FRAME = 0.001",
        "B611_LIFT_SPEED_M_PER_FRAME = 0.0005",
        "LIFT_SPEED",
    )

    # 4. 保持原滑移阈值，不放宽安全限制。
    assert "B611_MAX_SLIP_MM = 5.0" in s

    # 5. 独立结果目录。
    target_dir = OUT / label / name

    s, n = re.subn(
        r'^OUT = Path\("[^"]+"\)$',
        f'OUT = Path("{target_dir}")',
        s,
        count=1,
        flags=re.M,
    )

    assert n == 1, "OUT_PATCH_FAILED"

    s = replace_once(
        s,
        f'report_path = OUT / "B409_6_14_{name}.json"',
        f'report_path = OUT / "B409_6_15_{name}.json"',
        "REPORT_PATH",
    )

    script = OUT / f"B409_6_15_{name}_{label}.py"

    compile(s, str(script), "exec")
    script.write_text(s)

    print(
        f"\n========== RUN EP56 Y={offset}mm ==========",
        flush=True,
    )

    log = OUT / f"EP56_{label}.log"

    with log.open("w") as f:
        proc = subprocess.run(
            [sys.executable, "-u", str(script)],
            cwd=ROOT,
            env=env,
            stdout=f,
            stderr=subprocess.STDOUT,
        )

    assert hashlib.sha256(
        source.read_bytes()
    ).hexdigest() == source_hash_before, (
        "ORIGINAL_SOURCE_CHANGED"
    )

    report_path = (
        target_dir / "B409_6_15_EP56.json"
    )

    if proc.returncode != 0 or not report_path.is_file():

        print("EXECUTION: FAIL", flush=True)

        print(
            "\n".join(
                log.read_text(
                    errors="replace"
                ).splitlines()[-20:]
            ),
            flush=True,
        )

        results.append({
            "episode": 56,
            "offset_y_mm": offset,
            "execution": "FAIL",
        })

        continue

    report = json.loads(report_path.read_text())
    records = report.get("records", [])

    phase_counts = {}

    for r in records:
        phase = r.get("b611_phase", "UNKNOWN")
        phase_counts[phase] = phase_counts.get(phase, 0) + 1

    def both(r):
        return bool(
            r.get("fixed_pad_contact")
            and r.get("moving_pad_contact")
        )

    # 必须分开统计 ABORT 前后的接触。
    both_by_phase = {}

    for r in records:
        phase = r.get("b611_phase", "UNKNOWN")

        if both(r):
            both_by_phase[phase] = (
                both_by_phase.get(phase, 0) + 1
            )

    def max_streak(rows):
        longest = 0
        current = 0

        for r in rows:
            if both(r):
                current += 1
                longest = max(longest, current)
            else:
                current = 0

        return longest

    lift_rows = [
        r for r in records
        if r.get("b611_phase") == "LIFT"
    ]

    hold_rows = [
        r for r in records
        if r.get("b611_phase") == "HOLD"
    ]

    abort_rows = [
        r for r in records
        if r.get("b611_phase") == "ABORT"
    ]

    entered_lift = len(lift_rows) > 0

    # 记录首次失去双指接触的位置。
    first_lift_loss = next(
        (
            r["step"]
            for r in lift_rows
            if not both(r)
        ),
        None,
    )

    row = {
        "episode": 56,
        "offset_y_mm": offset,
        "execution": (
            "PASS"
            if report.get("finite") is True
            and len(records) == 359
            else "FAIL"
        ),
        "latch_step": report.get("gripper_latch_step"),
        "entered_lift": entered_lift,
        "phase_counts": phase_counts,
        "both_contact_by_phase": both_by_phase,
        "hold_max_continuous_both": max_streak(hold_rows),
        "lift_max_continuous_both": max_streak(lift_rows),
        "first_lift_contact_loss_step": first_lift_loss,
        "abort_frames": len(abort_rows),
        "final_phase": report.get("b611_phase"),
        "abort_reason": report.get("b611_abort_reason"),
        "object_rise_mm": report.get(
            "b611_max_object_rise_mm"
        ),
        "lift_progress_mm": report.get(
            "b611_lift_progress_mm"
        ),
        "max_slip_mm": report.get(
            "max_relative_slip_mm"
        ),
        "grasp_lift_verified": bool(
            report.get("b611_guarded_lift_verified")
        ),
        "report": str(report_path),
    }

    results.append(row)

    print(
        json.dumps(row, indent=2, ensure_ascii=False),
        flush=True,
    )

summary = {
    "stage": "B409.6.15",
    "cases": results,
    "scene_sha256": EXPECTED,
    "execution_pass": sum(
        x.get("execution") == "PASS"
        for x in results
    ),
    "entered_lift": sum(
        x.get("entered_lift") is True
        for x in results
    ),
    "grasp_lift_pass": sum(
        x.get("grasp_lift_verified") is True
        for x in results
    ),
    "original_source_modified": False,
    "xml_modified": False,
    "active_scale": 0.0,
    "real_robot_connection": False,
    "torque_enable": False,
}

output = OUT / "B409_6_15_FINAL.json"

output.write_text(
    json.dumps(
        summary,
        indent=2,
        ensure_ascii=False,
    )
)

print("\n========== B409.6.15 FINAL ==========")

for row in results:
    print(
        "Y_MM:", row["offset_y_mm"],
        "EXEC:", row.get("execution"),
        "LIFT:", row.get("entered_lift"),
        "HOLD_STREAK:", row.get(
            "hold_max_continuous_both"
        ),
        "LIFT_STREAK:", row.get(
            "lift_max_continuous_both"
        ),
        "RISE_MM:", row.get("object_rise_mm"),
        "SLIP_MM:", row.get("max_slip_mm"),
        "PHASE:", row.get("final_phase"),
        "ABORT:", row.get("abort_reason"),
        flush=True,
    )

print("TOTAL:", len(results))
print("EXECUTION_PASS:", summary["execution_pass"])
print("ENTERED_LIFT:", summary["entered_lift"])
print("GRASP_LIFT_PASS:", summary["grasp_lift_pass"])
print("SOURCE_MODIFIED: NO")
print("XML_MODIFIED: NO")
print("ACTIVE_SCALE: 0.0")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("RESULT_JSON:", output)
print("B409.6.15 COMPLETE")
