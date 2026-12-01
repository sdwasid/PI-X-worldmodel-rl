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
SRC = BASE / "B409_6_13"
OUT = BASE / "B409_6_14"

SCENE = ROOT / (
    "outputs/b409_mujoco/B409_4/"
    "scene_b409_bin1_physical.xml"
)

EXPECTED = (
    "36f7921358a162ed09f8e2ba03e8d175"
    "822224fa14993398ce3a0deaf92644aa"
)

assert SCENE.is_file()
assert hashlib.sha256(SCENE.read_bytes()).hexdigest() == EXPECTED

EPISODES = [37, 56]
OFFSETS = [-4, -2, 0, 2, 4]

OUT.mkdir(parents=True, exist_ok=True)

env = os.environ.copy()
env["ACTIVE_SCALE"] = "0.0"
env.pop("HARDWARE_APPROVED", None)
env["B386_EXPECTED_HASH"] = EXPECTED

results = []

print("========== B409.6.14 INITIAL POSE SWEEP ==========", flush=True)
print("SCENE_HASH: PASS", flush=True)
print("EPISODES:", EPISODES, flush=True)
print("Y_OFFSETS_MM:", OFFSETS, flush=True)

for ep in EPISODES:

    name = f"EP{ep:02d}"
    source = SRC / f"B409_6_13_{name}.py"

    assert source.is_file(), f"MISSING_SOURCE: {source}"

    original_code = source.read_text()

    for y_mm in OFFSETS:

        label = f"Y{y_mm:+d}".replace("+", "P").replace("-", "M")

        # +2mm is the already executed B409.6.13 baseline.
        if y_mm == 2:
            report_file = (
                SRC / name / f"B409_6_13_{name}.json"
            )
        else:
            report_file = (
                OUT / label / name /
                f"B409_6_14_{name}.json"
            )

            code = original_code

            # Change only the object-local initial Y offset.
            pattern = (
                r"(OBJECT_OFFSET_LOCAL_MM\s*=\s*"
                r"np\.array\(\s*\[)"
                r"\s*0\.0\s*,\s*2\.0\s*,\s*0\.0\s*"
                r"(\])"
            )

            code, count = re.subn(
                pattern,
                lambda m: (
                    m.group(1)
                    + f"0.0, {float(y_mm):.1f}, 0.0"
                    + m.group(2)
                ),
                code,
                count=1,
            )

            assert count == 1, (
                f"OFFSET_PATCH_FAILED: {name} {label}"
            )

            # Independent output directory.
            target_dir = OUT / label / name

            code, count = re.subn(
                r'^OUT\s*=\s*Path\("[^"]+"\)$',
                f'OUT = Path("{target_dir}")',
                code,
                count=1,
                flags=re.M,
            )

            assert count == 1, (
                f"OUTPUT_PATCH_FAILED: {name} {label}"
            )

            old_report = (
                f'report_path = OUT / '
                f'"B409_6_13_{name}.json"'
            )
            new_report = (
                f'report_path = OUT / '
                f'"B409_6_14_{name}.json"'
            )

            assert code.count(old_report) == 1
            code = code.replace(old_report, new_report, 1)

            script = OUT / f"B409_6_14_{name}_{label}.py"

            compile(code, str(script), "exec")
            script.write_text(code)

            log = OUT / f"{name}_{label}.log"

            print(
                f"RUN {name} OFFSET={y_mm:+d}mm",
                flush=True,
            )

            with log.open("w") as f:
                proc = subprocess.run(
                    [sys.executable, "-u", str(script)],
                    cwd=ROOT,
                    env=env,
                    stdout=f,
                    stderr=subprocess.STDOUT,
                )

            if proc.returncode != 0:
                print(
                    f"ERROR {name} {label}",
                    flush=True,
                )
                print(
                    "\n".join(
                        log.read_text(
                            errors="replace"
                        ).splitlines()[-12:]
                    ),
                    flush=True,
                )

        if not report_file.is_file():
            results.append({
                "episode": ep,
                "offset_y_mm": y_mm,
                "execution": "FAIL",
            })
            continue

        data = json.loads(report_file.read_text())
        records = data.get("records", [])

        latch = data.get("gripper_latch_step")

        post = [
            r for r in records
            if latch is not None
            and r["step"] >= latch
        ]

        both_after = sum(
            bool(
                r.get("fixed_pad_contact")
                and r.get("moving_pad_contact")
            )
            for r in post
        )

        lift_entered = any(
            r.get("b611_phase") == "LIFT"
            for r in records
        )

        row = {
            "episode": ep,
            "offset_y_mm": y_mm,
            "execution": (
                "PASS"
                if data.get("finite") is True
                and len(records) == 359
                else "FAIL"
            ),
            "latch_step": latch,
            "both_total": data.get(
                "pad_contact_frames", {}
            ).get("both", 0),
            "both_after_latch": both_after,
            "entered_lift": lift_entered,
            "final_phase": data.get("b611_phase"),
            "abort_reason": data.get(
                "b611_abort_reason"
            ),
            "max_slip_mm": data.get(
                "max_relative_slip_mm"
            ),
            "object_rise_mm": data.get(
                "b611_max_object_rise_mm"
            ),
            "lift_progress_mm": data.get(
                "b611_lift_progress_mm"
            ),
            "grasp_lift_verified": bool(
                data.get("b611_guarded_lift_verified")
            ),
            "report": str(report_file),
        }

        results.append(row)

        print(
            json.dumps(row, ensure_ascii=False),
            flush=True,
        )

summary = {
    "stage": "B409.6.14",
    "scene_sha256": EXPECTED,
    "total_cases": len(results),
    "execution_pass": sum(
        r.get("execution") == "PASS"
        for r in results
    ),
    "latch_cases": sum(
        r.get("latch_step") is not None
        for r in results
    ),
    "entered_lift_cases": sum(
        r.get("entered_lift") is True
        for r in results
    ),
    "grasp_lift_pass": sum(
        r.get("grasp_lift_verified") is True
        for r in results
    ),
    "results": results,
    "original_scene_modified": False,
    "source_modified": False,
    "real_robot_connection": False,
    "torque_enable": False,
    "active_scale": 0.0,
}

path = OUT / "B409_6_14_FINAL.json"

path.write_text(
    json.dumps(summary, indent=2, ensure_ascii=False)
)

print("\n========== B409.6.14 FINAL ==========")

for ep in EPISODES:

    print(f"\nEP{ep:02d}:")

    rows = [
        r for r in results
        if r["episode"] == ep
    ]

    for r in rows:
        print(
            "Y_MM:", r["offset_y_mm"],
            "EXEC:", r.get("execution"),
            "BOTH:", r.get("both_total"),
            "LATCH:", r.get("latch_step"),
            "LIFT:", r.get("entered_lift"),
            "RISE:", r.get("object_rise_mm"),
            "SLIP:", r.get("max_slip_mm"),
            "ABORT:", r.get("abort_reason"),
        )

print("\nTOTAL_CASES:", summary["total_cases"])
print("EXECUTION_PASS:", summary["execution_pass"])
print("LATCH_CASES:", summary["latch_cases"])
print("ENTERED_LIFT_CASES:", summary["entered_lift_cases"])
print("GRASP_LIFT_PASS:", summary["grasp_lift_pass"])
print("SCENE_HASH: PASS")
print("SOURCE_MODIFIED: NO")
print("XML_MODIFIED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")
print("RESULT_JSON:", path)
print("B409.6.14 COMPLETE")
