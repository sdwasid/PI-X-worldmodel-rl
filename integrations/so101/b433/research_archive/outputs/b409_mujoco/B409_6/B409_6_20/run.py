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
SRC = BASE / "B409_6_19"
OUT = BASE / "B409_6_20"

SCENE = (
    ROOT / "outputs/b409_mujoco/B409_4/"
    "scene_b409_bin1_physical.xml"
)

EXPECTED = (
    "36f7921358a162ed09f8e2ba03e8d175"
    "822224fa14993398ce3a0deaf92644aa"
)

assert hashlib.sha256(SCENE.read_bytes()).hexdigest() == EXPECTED

env = os.environ.copy()
env["ACTIVE_SCALE"] = "0.0"
env.pop("HARDWARE_APPROVED", None)
env["B386_EXPECTED_HASH"] = EXPECTED

def replace_once(s, old, new, label):
    n = s.count(old)
    assert n == 1, f"{label}: ANCHOR_COUNT={n}"
    return s.replace(old, new, 1)

results = []

print("========== B409.6.20 CONTACT GEOMETRY ==========", flush=True)
print("SCENE_HASH: PASS", flush=True)

for label, offset in [("YM4", -4), ("YM2", -2)]:

    source = SRC / f"B409_6_19_EP56_{label}.py"
    assert source.is_file(), f"MISSING_SOURCE: {source}"

    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    s = source.read_text()

    # Add physical contact coordinates and normals.
    # Diagnostics only: no change to simulation dynamics.
    old = '''            "normal_force_N": round(
                abs(float(contact_force[0])), 4
            ),'''

    new = '''            "normal_force_N": round(
                abs(float(contact_force[0])), 4
            ),
            "contact_pos_xyz": np.asarray(
                contact.pos, dtype=float
            ).tolist(),
            "contact_normal_xyz": np.asarray(
                contact.frame, dtype=float
            ).reshape(3, 3)[0].tolist(),
            "contact_distance_mm": float(
                contact.dist * 1000.0
            ),'''

    s = replace_once(s, old, new, "CONTACT_FIELDS")

    # Record jaw and object geometry positions.
    s = replace_once(
        s,
        '        "all_contact_pairs": contact_pairs,',
        '''        "all_contact_pairs": contact_pairs,
        "b620_fixed_pad_xyz": fixed_xyz.tolist(),
        "b620_moving_pad_xyz": moving_xyz.tolist(),
        "b620_gripper_body_xyz": (
            d.xpos[fixed_body].copy().tolist()
        ),''',
        "FRAME_GEOMETRY",
    )

    target = OUT / label / "EP56"

    s, count = re.subn(
        r'^OUT = Path\("[^"]+"\)$',
        f'OUT = Path("{target}")',
        s,
        count=1,
        flags=re.M,
    )
    assert count == 1, "OUTPUT_PATCH_FAILED"

    s = replace_once(
        s,
        'report_path = OUT / "B409_6_19_EP56.json"',
        '''report["b620_mode"] = "CONTACT_GEOMETRY_DIAGNOSTIC"
report["b620_dynamics_modified"] = False
report["b620_xml_modified"] = False

report_path = OUT / "B409_6_20_EP56.json"''',
        "REPORT_PATH",
    )

    script = OUT / f"B409_6_20_EP56_{label}.py"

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
    ).hexdigest() == source_hash

    report_path = target / "B409_6_20_EP56.json"

    if proc.returncode != 0 or not report_path.is_file():

        print("EXECUTION: FAIL", flush=True)

        print(
            "\n".join(
                log.read_text(errors="replace").splitlines()[-20:]
            ),
            flush=True,
        )

        results.append({
            "offset_y_mm": offset,
            "execution": "FAIL",
        })

        continue

    report = json.loads(report_path.read_text())
    rows = report["records"]

    first_lift = next(
        (
            r["step"] for r in rows
            if r.get("b611_phase") == "LIFT"
        ),
        None,
    )

    first_abort = next(
        (
            r["step"] for r in rows
            if r.get("b611_phase") == "ABORT"
        ),
        None,
    )

    assert first_lift is not None, "LIFT_NOT_REACHED"

    start = max(1, first_lift - 2)
    end = min(
        len(rows),
        (first_abort or first_lift + 15) + 1,
    )

    timeline = []

    print("\nSTEP PHASE CONTACT GEOMETRY")

    for r in rows:

        step = r["step"]

        if not (start <= step <= end):
            continue

        object_pairs = [
            p for p in r.get("all_contact_pairs", [])
            if "b386_object_geom" in (
                str(p.get("geom1", ""))
                + str(p.get("geom2", ""))
            )
        ]

        fixed = [
            p for p in object_pairs
            if "fixed_jaw" in (
                str(p.get("geom1", ""))
                + str(p.get("geom2", ""))
            )
        ]

        moving = [
            p for p in object_pairs
            if "moving_jaw" in (
                str(p.get("geom1", ""))
                + str(p.get("geom2", ""))
            )
        ]

        table = [
            p for p in object_pairs
            if "b409_table_far" in (
                str(p.get("geom1", ""))
                + str(p.get("geom2", ""))
            )
        ]

        item = {
            "step": step,
            "phase": r.get("b611_phase"),
            "object_xyz": r.get("object_xyz"),
            "fixed_pad_xyz": r.get("b620_fixed_pad_xyz"),
            "moving_pad_xyz": r.get("b620_moving_pad_xyz"),
            "gripper_body_xyz": r.get(
                "b620_gripper_body_xyz"
            ),
            "jaw_gap_mm": r.get("jaw_gap_mm"),
            "relative_slip_mm": r.get("relative_slip_mm"),
            "fixed_contacts": fixed,
            "moving_contacts": moving,
            "table_far_contacts": table,
        }

        timeline.append(item)

        print(
            "\nSTEP:", step,
            "PHASE:", item["phase"],
        )

        print(
            "OBJECT_XYZ:",
            item["object_xyz"],
        )

        print(
            "JAW_GAP_MM:",
            round(item["jaw_gap_mm"], 3),
        )

        for name, pairs in [
            ("FIXED", fixed),
            ("MOVING", moving),
            ("TABLE_FAR", table),
        ]:

            print(name + ":")

            for p in pairs:
                print(
                    "  GEOMS:",
                    p.get("geom1"),
                    "<->",
                    p.get("geom2"),
                )
                print(
                    "  POINT_XYZ:",
                    p.get("contact_pos_xyz"),
                )
                print(
                    "  NORMAL_XYZ:",
                    p.get("contact_normal_xyz"),
                )
                print(
                    "  FORCE_N:",
                    p.get("normal_force_N"),
                )
                print(
                    "  PENETRATION_MM:",
                    p.get("contact_distance_mm"),
                )

    results.append({
        "episode": 56,
        "offset_y_mm": offset,
        "execution": (
            "PASS"
            if report.get("finite") is True
            and len(rows) == 359
            else "FAIL"
        ),
        "first_lift_step": first_lift,
        "first_abort_step": first_abort,
        "abort_reason": report.get("b611_abort_reason"),
        "object_rise_mm": report.get(
            "b611_max_object_rise_mm"
        ),
        "max_slip_mm": report.get(
            "max_relative_slip_mm"
        ),
        "timeline": timeline,
        "report": str(report_path),
    })

summary = {
    "stage": "B409.6.20",
    "cases": results,
    "scene_sha256": EXPECTED,
    "dynamics_modified": False,
    "xml_modified": False,
    "active_scale": 0.0,
    "real_robot_connection": False,
    "torque_enable": False,
}

output = OUT / "B409_6_20_FINAL.json"

output.write_text(
    json.dumps(
        summary,
        indent=2,
        ensure_ascii=False,
    )
)

assert hashlib.sha256(SCENE.read_bytes()).hexdigest() == EXPECTED

print("\n========== B409.6.20 FINAL ==========")
print("CASES:", len(results))
print("EXECUTION_PASS:", sum(
    r.get("execution") == "PASS" for r in results
))
print("DYNAMICS_MODIFIED: NO")
print("SOURCE_MODIFIED: NO")
print("XML_MODIFIED: NO")
print("ACTIVE_SCALE: 0.0")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("RESULT_JSON:", output)
print("B409.6.20 COMPLETE")
