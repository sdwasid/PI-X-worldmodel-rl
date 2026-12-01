import os
import sys
import json
import hashlib
import subprocess
import re
from pathlib import Path

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path.cwd()
BASE = ROOT / "outputs/b409_mujoco/B409_6"
SRC = BASE / "B409_6_15"
OUT = BASE / "B409_6_17"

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

CASES = [
    ("YM4", -4),
    ("YM2", -2),
]

env = os.environ.copy()
env["ACTIVE_SCALE"] = "0.0"
env.pop("HARDWARE_APPROVED", None)
env["B386_EXPECTED_HASH"] = EXPECTED

results = []

print("========== B409.6.17 TABLE CONTACT ABLATION ==========", flush=True)
print("SCENE_HASH: PASS", flush=True)

for label, offset in CASES:

    source = SRC / f"B409_6_15_EP56_{label}.py"
    assert source.is_file(), f"MISSING_SOURCE: {source}"

    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    s = source.read_text()

    # 在首次进入 LIFT 时关闭 far-table 碰撞。
    # 保持 XML 文件不变；仅修改当前 MuJoCo 模型内存。
    anchor = '                b611_phase = "LIFT"'

    replacement = '''                b611_phase = "LIFT"

                # B409.6.17 diagnostic ablation ONLY.
                # Disables all collisions involving table_far.
                b617_far_gid = mujoco.mj_name2id(
                    m,
                    mujoco.mjtObj.mjOBJ_GEOM,
                    "b409_table_far",
                )
                assert b617_far_gid >= 0, "TABLE_FAR_MISSING"

                m.geom_contype[b617_far_gid] = 0
                m.geom_conaffinity[b617_far_gid] = 0

                print(
                    "B617_TABLE_FAR_COLLISION_DISABLED_AT:",
                    step + 1,
                )
'''

    assert s.count(anchor) == 1, "LIFT_ANCHOR_MISMATCH"
    s = s.replace(anchor, replacement, 1)

    target = OUT / label / "EP56"

    s, n = re.subn(
        r'^OUT = Path\("[^"]+"\)$',
        f'OUT = Path("{target}")',
        s,
        count=1,
        flags=re.M,
    )
    assert n == 1, "OUTPUT_PATCH_FAILED"

    old = 'report_path = OUT / "B409_6_15_EP56.json"'
    new = '''report["b617_mode"] = "TABLE_FAR_COLLISION_ABLATION"
report["b617_physical_success_claim"] = False
report["b617_xml_modified"] = False

report_path = OUT / "B409_6_17_EP56.json"'''

    assert s.count(old) == 1, "REPORT_ANCHOR_MISMATCH"
    s = s.replace(old, new, 1)

    script = OUT / f"B409_6_17_EP56_{label}.py"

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

    assert hashlib.sha256(source.read_bytes()).hexdigest() == source_hash

    report_path = target / "B409_6_17_EP56.json"

    if proc.returncode != 0 or not report_path.is_file():
        print("EXECUTION: FAIL")
        print("\n".join(
            log.read_text(errors="replace").splitlines()[-20:]
        ))
        results.append({
            "offset_y_mm": offset,
            "execution": "FAIL",
        })
        continue

    data = json.loads(report_path.read_text())
    records = data.get("records", [])

    first_lift = next(
        (r["step"] for r in records
         if r.get("b611_phase") == "LIFT"),
        None,
    )

    first_abort = next(
        (r["step"] for r in records
         if r.get("b611_phase") == "ABORT"),
        None,
    )

    lift_records = [
        r for r in records
        if r.get("b611_phase") == "LIFT"
    ]

    both_lift = sum(
        bool(
            r.get("fixed_pad_contact")
            and r.get("moving_pad_contact")
        )
        for r in lift_records
    )

    table_far_contacts_in_lift = sum(
        any(
            p.get("geom1") == "b409_table_far"
            or p.get("geom2") == "b409_table_far"
            for p in r.get("all_contact_pairs", [])
        )
        for r in lift_records
    )

    row = {
        "episode": 56,
        "offset_y_mm": offset,
        "execution": (
            "PASS"
            if data.get("finite") is True
            and len(records) == 359
            else "FAIL"
        ),
        "latch_step": data.get("gripper_latch_step"),
        "first_lift_step": first_lift,
        "first_abort_step": first_abort,
        "lift_contact_frames": both_lift,
        "table_far_contact_frames_during_lift": table_far_contacts_in_lift,
        "final_phase": data.get("b611_phase"),
        "abort_reason": data.get("b611_abort_reason"),
        "object_rise_mm": data.get("b611_max_object_rise_mm"),
        "lift_progress_mm": data.get("b611_lift_progress_mm"),
        "max_slip_mm": data.get("max_relative_slip_mm"),
        "report": str(report_path),
    }

    results.append(row)

    print(json.dumps(row, ensure_ascii=False), flush=True)

baseline = json.loads(
    (SRC / "B409_6_15_FINAL.json").read_text()
)

baseline_rows = baseline["cases"]

print("\n========== B409.6.17 COMPARISON ==========")

for row in results:

    offset = row["offset_y_mm"]

    old = next(
        x for x in baseline_rows
        if x["offset_y_mm"] == offset
    )

    print(f"\nEP56 Y={offset}mm")

    print(
        "BASELINE:",
        "RISE=", old.get("object_rise_mm"),
        "SLIP=", old.get("max_slip_mm"),
        "ABORT=", old.get("abort_reason"),
    )

    print(
        "ABLATION:",
        "RISE=", row.get("object_rise_mm"),
        "SLIP=", row.get("max_slip_mm"),
        "ABORT=", row.get("abort_reason"),
    )

summary = {
    "stage": "B409.6.17",
    "baseline": baseline_rows,
    "ablation": results,
    "scene_sha256": EXPECTED,
    "diagnostic_only": True,
    "physical_success_claim": False,
    "xml_modified": False,
    "original_source_modified": False,
    "active_scale": 0.0,
    "real_robot_connection": False,
    "torque_enable": False,
}

output = OUT / "B409_6_17_FINAL.json"

output.write_text(
    json.dumps(summary, indent=2, ensure_ascii=False)
)

print("\n========== B409.6.17 FINAL ==========")
print("CASES:", len(results))
print("EXECUTION_PASS:", sum(
    r.get("execution") == "PASS" for r in results
))
print("PHYSICAL_SUCCESS_CLAIM: NO")
print("SCENE_HASH: PASS")
print("SOURCE_MODIFIED: NO")
print("XML_MODIFIED: NO")
print("ACTIVE_SCALE: 0.0")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("RESULT_JSON:", output)
print("B409.6.17 COMPLETE")
