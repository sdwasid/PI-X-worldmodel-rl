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
SRC = BASE / "B409_6_11"
OUT = BASE / "B409_6_12"

OUT.mkdir(parents=True, exist_ok=True)

SCENE = (
    ROOT / "outputs/b409_mujoco/B409_4/"
    "scene_b409_bin1_physical.xml"
)

EXPECTED = (
    "36f7921358a162ed09f8e2ba03e8d175"
    "822224fa14993398ce3a0deaf92644aa"
)

assert hashlib.sha256(
    SCENE.read_bytes()
).hexdigest() == EXPECTED

EPISODES = [37, 56]

MODES = {
    "HOLD_FIXED": 0.0,
    "HOLD_FIXED_BIAS005": 0.005,
}

def replace_once(text, old, new, label):
    n = text.count(old)
    assert n == 1, f"{label}: ANCHOR_COUNT={n}"
    return text.replace(old, new, 1)

generated = []

print("========== B409.6.12 GENERATE ==========", flush=True)
print("SCENE_HASH: PASS", flush=True)

for ep in EPISODES:

    for mode, bias in MODES.items():

        name = f"EP{ep:02d}"

        src = SRC / f"B409_6_11_{name}.py"
        assert src.is_file(), f"MISSING: {src}"

        s = src.read_text()

        # 保存锁定时的五关节位置。
        s = replace_once(
            s,
            "b611_lift_start_object_z = None",
            """b611_lift_start_object_z = None
b612_hold_q = None""",
            "INIT",
        )

        # 在锁定瞬间捕获关节姿态。
        s = replace_once(
            s,
            "b611_lift_start_object_z = float(object_xyz[2])",
            """b611_lift_start_object_z = float(object_xyz[2])
            b612_hold_q = d.qpos[qids[:5]].copy()""",
            "LATCH",
        )

        # HOLD 阶段保持锁定姿态。
        # ABORT 阶段仍保持当前实际姿态。
        s = replace_once(
            s,
            '''if b611_phase in ("HOLD", "ABORT", "COMPLETE"):
            ctrl[:5] = d.qpos[qids[:5]].copy()''',
            '''if b611_phase == "HOLD":
            assert b612_hold_q is not None
            ctrl[:5] = b612_hold_q.copy()

        elif b611_phase in ("ABORT", "COMPLETE"):
            ctrl[:5] = d.qpos[qids[:5]].copy()''',
            "HOLD",
        )

        # 只在 HOLD/LIFT 阶段尝试微小闭合偏置。
        # ABORT 后恢复原始锁定目标。
        s = replace_once(
            s,
            "ctrl[5] = gripper_latch_target",
            f'''ctrl[5] = gripper_latch_target - (
            {bias} if b611_phase in ("HOLD", "LIFT") else 0.0
        )''',
            "GRIPPER",
        )

        # 结果独立保存。
        target_dir = OUT / mode / name

        s, n = re.subn(
            r'^OUT = Path\("[^"]+"\)$',
            f'OUT = Path("{target_dir}")',
            s,
            count=1,
            flags=re.M,
        )
        assert n == 1, "OUTPUT_PATH_PATCH_FAILED"

        old_report = (
            f'report_path = OUT / "B409_6_11_{name}.json"'
        )

        new_report = (
            f'report_path = OUT / "B409_6_12_{name}.json"'
        )

        s = replace_once(
            s, old_report, new_report, "REPORT_PATH"
        )

        dst_dir = OUT / "generated"
        dst_dir.mkdir(parents=True, exist_ok=True)

        dst = dst_dir / f"{mode}_{name}.py"

        compile(s, str(dst), "exec")
        dst.write_text(s)

        generated.append((ep, mode, dst))

        print(
            name, mode, "PATCH: PASS",
            flush=True,
        )

print("GENERATED:", len(generated), flush=True)

env = os.environ.copy()
env["ACTIVE_SCALE"] = "0.0"
env.pop("HARDWARE_APPROVED", None)
env["B386_EXPECTED_HASH"] = EXPECTED

results = []

for ep, mode, script in generated:

    name = f"EP{ep:02d}"

    print(
        f"\n========== RUN {name} {mode} ==========",
        flush=True,
    )

    log = OUT / f"{mode}_{name}.log"

    with log.open("w") as f:
        proc = subprocess.run(
            [sys.executable, "-u", str(script)],
            cwd=ROOT,
            env=env,
            stdout=f,
            stderr=subprocess.STDOUT,
        )

    report_file = (
        OUT / mode / name /
        f"B409_6_12_{name}.json"
    )

    if proc.returncode != 0 or not report_file.is_file():

        tail = log.read_text(
            errors="replace"
        ).splitlines()[-15:]

        print("\n".join(tail), flush=True)

        results.append({
            "episode": ep,
            "mode": mode,
            "execution": "FAIL",
            "reason": "SCRIPT_ERROR",
        })
        continue

    report = json.loads(report_file.read_text())
    records = report["records"]

    latch = report.get("gripper_latch_step")

    after = [
        r for r in records
        if latch is not None
        and latch <= r["step"] <= latch + 30
    ]

    both30 = sum(
        bool(
            r.get("fixed_pad_contact")
            and r.get("moving_pad_contact")
        )
        for r in after
    )

    row = {
        "episode": ep,
        "mode": mode,
        "execution": (
            "PASS" if (
                report.get("finite") is True
                and len(records) == 359
            ) else "FAIL"
        ),
        "latch_step": latch,
        "phase": report.get("b611_phase"),
        "abort": report.get("b611_abort_reason"),
        "both_pad_total": report.get(
            "pad_contact_frames", {}
        ).get("both", 0),
        "both_pad_first30": both30,
        "max_slip_mm": report.get(
            "max_relative_slip_mm"
        ),
        "lift_progress_mm": report.get(
            "b611_lift_progress_mm"
        ),
        "object_rise_mm": report.get(
            "b611_max_object_rise_mm"
        ),
        "grasp_lift_verified": report.get(
            "b611_guarded_lift_verified"
        ),
        "report": str(report_file),
    }

    results.append(row)

    print(
        json.dumps(row, ensure_ascii=False),
        flush=True,
    )

# 加入已经运行完成的 B409.6.11 作为对照。
baseline_path = SRC / "B409_6_11_FINAL.json"

assert baseline_path.is_file()

baseline = json.loads(baseline_path.read_text())

baseline_rows = [
    {
        "episode": r["episode"],
        "mode": "B409_6_11_BASELINE",
        "execution": r.get("execution"),
        "phase": r.get("phase"),
        "abort": r.get("abort_reason"),
        "both_pad_total": r.get("both_pad_frames"),
        "max_slip_mm": r.get("max_slip_mm"),
        "lift_progress_mm": r.get("lift_progress_mm"),
    }
    for r in baseline["results"]
    if r["episode"] in EPISODES
]

summary = {
    "stage": "B409.6.12",
    "baseline": baseline_rows,
    "experiments": results,
    "scene_sha256": EXPECTED,
    "original_source_modified": False,
    "xml_modified": False,
    "active_scale": 0.0,
    "real_robot_connection": False,
    "torque_enable": False,
}

output = OUT / "B409_6_12_FINAL.json"

output.write_text(
    json.dumps(
        summary,
        indent=2,
        ensure_ascii=False,
    )
)

print("\n========== B409.6.12 FINAL ==========")

for row in baseline_rows + results:

    print(
        f"EP{row['episode']:02d}",
        row["mode"],
        "PHASE:", row.get("phase"),
        "BOTH:", row.get("both_pad_total"),
        "SLIP:", row.get("max_slip_mm"),
        "LIFT:", row.get("lift_progress_mm"),
        "ABORT:", row.get("abort"),
        flush=True,
    )

print("NEW_RUNS:", len(results))
print("SOURCE_MODIFIED: NO")
print("XML_MODIFIED: NO")
print("ACTIVE_SCALE: 0.0")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("RESULT_JSON:", output)
print("B409.6.12 COMPLETE")
