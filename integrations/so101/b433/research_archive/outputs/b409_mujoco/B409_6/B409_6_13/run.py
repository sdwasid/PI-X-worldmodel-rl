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
SRC = BASE / "B409_6_12/generated"
OUT = BASE / "B409_6_13"

SCENE = (
    ROOT
    / "outputs/b409_mujoco/B409_4"
    / "scene_b409_bin1_physical.xml"
)

EXPECTED = (
    "36f7921358a162ed09f8e2ba03e8d175"
    "822224fa14993398ce3a0deaf92644aa"
)

assert hashlib.sha256(SCENE.read_bytes()).hexdigest() == EXPECTED
assert SRC.is_dir()

def replace_once(s, old, new, label):
    count = s.count(old)
    assert count == 1, f"{label}: ANCHOR_COUNT={count}"
    return s.replace(old, new, 1)

generated = []

print("========== B409.6.13 MULTI-PAD GENERATION ==========", flush=True)
print("SCENE_HASH: PASS", flush=True)

for ep in [37, 56]:

    name = f"EP{ep:02d}"

    source = SRC / f"HOLD_FIXED_{name}.py"
    assert source.is_file(), f"MISSING: {source}"

    s = source.read_text()

    # Restore additional spherical fingertip collision proxies.
    # Original tip3 proxies remain enabled.
    # No XML files are changed.
    anchor = 'print("ENVIRONMENT COLLISION: UNCHANGED")'

    insert = '''
# B409.6.13: restore fingertip sphere contacts in memory only.
b613_fixed_ids = set()
b613_moving_ids = set()

for side, bucket in [
    ("fixed", b613_fixed_ids),
    ("moving", b613_moving_ids),
]:
    for index in (1, 2, 3):

        name = f"{side}_jaw_sph_tip{index}"
        gid = mujoco.mj_name2id(
            m,
            mujoco.mjtObj.mjOBJ_GEOM,
            name,
        )

        assert gid >= 0, f"MISSING_TIP: {name}"

        assert int(m.geom_type[gid]) == int(
            mujoco.mjtGeom.mjGEOM_SPHERE
        ), f"NOT_SPHERE: {name}"

        expected_body = (
            fixed_body if side == "fixed" else moving_body
        )
        assert int(m.geom_bodyid[gid]) == expected_body

        m.geom_contype[gid] = 1
        m.geom_conaffinity[gid] = 1

        bucket.add(int(gid))

assert len(b613_fixed_ids) == 3
assert len(b613_moving_ids) == 3

print("B613_FIXED_PAD_IDS:", sorted(b613_fixed_ids))
print("B613_MOVING_PAD_IDS:", sorted(b613_moving_ids))
print("B613_PHYSICAL_CONTACTS: ENABLED")
print("B613_XML_MODIFIED: NO")
'''

    s = replace_once(
        s,
        anchor,
        anchor + "\n" + insert,
        f"{name}: GEOMETRY",
    )

    # Aggregate actual contact forces across all active fingertip
    # spheres. No force is fabricated.
    s = replace_once(
        s,
        "if other == fixed_pad_gid:",
        "if other in b613_fixed_ids:",
        f"{name}: FIXED_CONTACT",
    )

    s = replace_once(
        s,
        "elif other == moving_pad_gid:",
        "elif other in b613_moving_ids:",
        f"{name}: MOVING_CONTACT",
    )

    target = OUT / name

    s, n = re.subn(
        r'^OUT = Path\("[^"]+"\)$',
        f'OUT = Path("{target}")',
        s,
        count=1,
        flags=re.M,
    )
    assert n == 1, f"{name}: OUT_PATCH_FAILED"

    s = replace_once(
        s,
        f'report_path = OUT / "B409_6_12_{name}.json"',
        f'report_path = OUT / "B409_6_13_{name}.json"',
        f"{name}: REPORT",
    )

    # Explicitly label this as a changed collision model.
    s = replace_once(
        s,
        f'report_path = OUT / "B409_6_13_{name}.json"',
        '''report["b613_contact_model"] = "THREE_SPHERES_PER_JAW"
report["b613_xml_modified"] = False
report["b613_control_source"] = "B409.6.12 HOLD_FIXED"
report["b613_fixed_pad_names"] = [
    f"fixed_jaw_sph_tip{i}" for i in (1, 2, 3)
]
report["b613_moving_pad_names"] = [
    f"moving_jaw_sph_tip{i}" for i in (1, 2, 3)
]

''' + f'report_path = OUT / "B409_6_13_{name}.json"',
        f"{name}: METADATA",
    )

    dst = OUT / f"B409_6_13_{name}.py"

    compile(s, str(dst), "exec")
    dst.write_text(s)

    generated.append((ep, dst))

    print(f"{name} PATCH: PASS", flush=True)

env = os.environ.copy()
env["ACTIVE_SCALE"] = "0.0"
env.pop("HARDWARE_APPROVED", None)
env["B386_EXPECTED_HASH"] = EXPECTED

results = []

for ep, script in generated:

    name = f"EP{ep:02d}"
    log = OUT / f"{name}.log"

    print(f"\n========== RUN {name} ==========", flush=True)

    with log.open("w") as f:
        proc = subprocess.run(
            [sys.executable, "-u", str(script)],
            cwd=ROOT,
            env=env,
            stdout=f,
            stderr=subprocess.STDOUT,
        )

    path = OUT / name / f"B409_6_13_{name}.json"

    if proc.returncode != 0 or not path.is_file():

        print("EXECUTION: FAIL", flush=True)
        print(
            "\n".join(
                log.read_text(errors="replace").splitlines()[-20:]
            ),
            flush=True,
        )

        results.append({
            "episode": ep,
            "execution": "FAIL",
            "reason": "SCRIPT_ERROR",
        })
        continue

    r = json.loads(path.read_text())
    records = r.get("records", [])

    latch = r.get("gripper_latch_step")

    post_latch = [
        x for x in records
        if latch is not None and x["step"] >= latch
    ]

    both_after_latch = sum(
        bool(
            x.get("fixed_pad_contact")
            and x.get("moving_pad_contact")
        )
        for x in post_latch
    )

    # Check actual contact after the hold period.
    hold_confirmed = any(
        x.get("b611_phase") == "LIFT"
        for x in records
    )

    row = {
        "episode": ep,
        "execution": (
            "PASS"
            if r.get("finite") is True and len(records) == 359
            else "FAIL"
        ),
        "contact_model": "THREE_SPHERES_PER_JAW",
        "latch_step": latch,
        "both_pad_total": r["pad_contact_frames"]["both"],
        "both_after_latch": both_after_latch,
        "entered_lift": hold_confirmed,
        "final_phase": r.get("b611_phase"),
        "abort_reason": r.get("b611_abort_reason"),
        "lift_progress_mm": r.get("b611_lift_progress_mm"),
        "object_rise_mm": r.get("b611_max_object_rise_mm"),
        "max_slip_mm": r.get("max_relative_slip_mm"),
        "grasp_lift_verified": r.get(
            "b611_guarded_lift_verified"
        ),
        "report": str(path),
    }

    results.append(row)

    print(
        json.dumps(row, ensure_ascii=False),
        flush=True,
    )

baseline = json.loads(
    (BASE / "B409_6_12/B409_6_12_FINAL.json").read_text()
)

baseline_rows = [
    x for x in baseline["experiments"]
    if x.get("mode") == "HOLD_FIXED"
]

summary = {
    "stage": "B409.6.13",
    "baseline": baseline_rows,
    "multi_pad": results,
    "scene_sha256": EXPECTED,
    "source_modified": False,
    "xml_modified": False,
    "real_robot_connection": False,
    "torque_enable": False,
    "active_scale": 0.0,
}

output = OUT / "B409_6_13_FINAL.json"

output.write_text(
    json.dumps(summary, indent=2, ensure_ascii=False)
)

print("\n========== B409.6.13 FINAL ==========")

for row in results:
    print(
        f"EP{row['episode']:02d}",
        "EXECUTION:", row["execution"],
        "BOTH:", row.get("both_pad_total"),
        "LIFT:", row.get("lift_progress_mm"),
        "RISE:", row.get("object_rise_mm"),
        "SLIP:", row.get("max_slip_mm"),
        "PHASE:", row.get("final_phase"),
        "ABORT:", row.get("abort_reason"),
        flush=True,
    )

print("SCENE_HASH: PASS")
print("SOURCE_MODIFIED: NO")
print("XML_MODIFIED: NO")
print("ACTIVE_SCALE: 0.0")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("RESULT_JSON:", output)
print("B409.6.13 COMPLETE")
