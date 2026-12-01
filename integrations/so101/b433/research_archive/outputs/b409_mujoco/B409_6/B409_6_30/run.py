import os
import sys
import json
import re
import hashlib
import subprocess
from pathlib import Path

import numpy as np

assert os.environ.get("ACTIVE_SCALE") == "0.0"
assert not os.environ.get("HARDWARE_APPROVED")

ROOT = Path.cwd()
BASE = ROOT / "outputs/b409_mujoco/B409_6"
OUT = BASE / "B409_6_30"

SRC = (
    BASE / "B409_6_20"
    / "B409_6_20_EP56_YM2.py"
)

CANDIDATES = (
    BASE / "B409_6_29"
    / "B409_6_29_GRASP_ENTRY.json"
)

SCENE = (
    ROOT / "outputs/b409_mujoco/B409_4"
    / "scene_b409_bin1_physical.xml"
)

EXPECTED = (
    "36f7921358a162ed09f8e2ba03e8d175"
    "822224fa14993398ce3a0deaf92644aa"
)

assert SRC.is_file(), SRC
assert CANDIDATES.is_file(), CANDIDATES
assert hashlib.sha256(SCENE.read_bytes()).hexdigest() == EXPECTED

OUT.mkdir(parents=True, exist_ok=True)

source_hash = hashlib.sha256(SRC.read_bytes()).hexdigest()

candidate_data = json.loads(CANDIDATES.read_text())

candidate = next(
    c for c in candidate_data["candidates"]
    if c["offset_y_mm"] == -2
    and c["step"] == 123
    and c["fixed_face"] == "-Y"
    and c["moving_face"] == "+Y"
)

actual_deg = np.asarray(
    candidate["actual_deg"], dtype=float
)

assert actual_deg.shape == (6,)
assert np.isfinite(actual_deg).all()

target_rad = np.deg2rad(actual_deg[:5])

print("========== B409.6.30 CANDIDATE ==========")
print("EPISODE: 56")
print("OFFSET_Y_MM: -2")
print("CANDIDATE_STEP: 123")
print("CANDIDATE_PHASE:", candidate["phase"])
print("TARGET_DEG:", actual_deg[:5].tolist())
print("TARGET_RAD:", target_rad.tolist())
print("SCENE_HASH: PASS")

code = SRC.read_text()

# 仅在每个控制周期写入 ctrl 之前修改 HOLD 的关节目标。
# 不修改 qpos、qvel、模型或接触力。
anchor = "    d.ctrl[aids] = ctrl"

intervention = '''
    # B409.6.30: bounded candidate-pose guidance during HOLD.
    # No teleportation and no direct writes to qpos/qvel.
    if gripper_latched and b611_phase == "HOLD":

        b630_target = np.array(
            B630_TARGET_RAD,
            dtype=float,
        )

        b630_current = d.qpos[qids[:5]].copy()

        b630_error = b630_target - b630_current

        # Reject a candidate requiring a large unexpected
        # configuration change.
        assert np.max(np.abs(b630_error)) <= np.deg2rad(10.0), (
            "B630_CANDIDATE_TOO_FAR_FROM_CURRENT"
        )

        b630_step = np.clip(
            b630_error,
            -0.004,
            0.004,
        )

        b630_command = b630_current + b630_step

        for b630_i in range(5):
            b630_jid = int(jids[b630_i])
            b630_aid = int(aids[b630_i])

            if m.jnt_limited[b630_jid]:
                b630_lo, b630_hi = m.jnt_range[b630_jid]
                b630_command[b630_i] = np.clip(
                    b630_command[b630_i],
                    b630_lo,
                    b630_hi,
                )

            if m.actuator_ctrllimited[b630_aid]:
                b630_lo, b630_hi = m.actuator_ctrlrange[b630_aid]
                b630_command[b630_i] = np.clip(
                    b630_command[b630_i],
                    b630_lo,
                    b630_hi,
                )

        ctrl[:5] = b630_command

    d.ctrl[aids] = ctrl
'''

# 只修改循环内的这一个控制写入位置。
assert code.count(anchor) == 1, (
    "CONTROL_WRITE_ANCHOR_MISMATCH",
    code.count(anchor),
)

code = code.replace(anchor, intervention, 1)

# 插入候选姿态常量。
constant_anchor = 'from b379_act_sim_adapter import act_to_mujoco'

assert code.count(constant_anchor) == 1

code = code.replace(
    constant_anchor,
    constant_anchor
    + "\nB630_TARGET_RAD = "
    + repr(target_rad.tolist()),
    1,
)

# 独立输出路径。
target_dir = OUT / "YM2" / "EP56"

code, count = re.subn(
    r'^OUT\s*=\s*Path\("[^"]+"\)$',
    f'OUT = Path("{target_dir}")',
    code,
    count=1,
    flags=re.M,
)

assert count == 1, "OUTPUT_PATCH_FAILED"

old = 'report_path = OUT / "B409_6_20_EP56.json"'

new = '''report["b630_mode"] = "BOUNDED_HOLD_CANDIDATE_POSE"
report["b630_candidate_step"] = 123
report["b630_candidate_offset_y_mm"] = -2
report["b630_joint_step_limit_rad"] = 0.004
report["b630_target_rad"] = B630_TARGET_RAD
report["b630_xml_modified"] = False
report["b630_physics_modified"] = False

report_path = OUT / "B409_6_30_EP56.json"'''

assert code.count(old) == 1, "REPORT_PATH_ANCHOR_MISMATCH"
code = code.replace(old, new, 1)

script = OUT / "B409_6_30_EP56_YM2.py"

compile(code, str(script), "exec")
script.write_text(code)

print("PATCH: PASS")
print("SOURCE_MODIFIED: NO")

log_path = OUT / "EP56_YM2.log"

env = os.environ.copy()
env["ACTIVE_SCALE"] = "0.0"
env.pop("HARDWARE_APPROVED", None)
env["B386_EXPECTED_HASH"] = EXPECTED

print("\n========== B409.6.30 RUN ==========", flush=True)

with log_path.open("w") as f:
    proc = subprocess.run(
        [sys.executable, "-u", str(script)],
        cwd=ROOT,
        env=env,
        stdout=f,
        stderr=subprocess.STDOUT,
    )

assert hashlib.sha256(SRC.read_bytes()).hexdigest() == source_hash
assert hashlib.sha256(SCENE.read_bytes()).hexdigest() == EXPECTED

result_path = target_dir / "B409_6_30_EP56.json"

if proc.returncode != 0 or not result_path.is_file():
    print("EXECUTION: FAIL")
    print(
        "\n".join(
            log_path.read_text(
                errors="replace"
            ).splitlines()[-30:]
        )
    )
    raise SystemExit(1)

new_report = json.loads(result_path.read_text())

baseline_path = (
    BASE / "B409_6_20"
    / "YM2/EP56/B409_6_20_EP56.json"
)

baseline = json.loads(baseline_path.read_text())

assert len(new_report["records"]) == 359
assert new_report.get("finite") is True

def metrics(report):
    rows = report["records"]

    latch = report.get("gripper_latch_step")

    abort = next(
        (
            r["step"]
            for r in rows
            if r.get("b611_phase") == "ABORT"
        ),
        None,
    )

    lift = next(
        (
            r["step"]
            for r in rows
            if r.get("b611_phase") == "LIFT"
        ),
        None,
    )

    first_loss = next(
        (
            r["step"]
            for r in rows
            if lift is not None
            and r["step"] >= lift
            and not (
                r.get("fixed_pad_contact")
                and r.get("moving_pad_contact")
            )
        ),
        None,
    )

    # 只统计中止之前的双指接触，不把 ABORT
    # 之后的接触计入成功证据。
    valid_rows = [
        r for r in rows
        if abort is None or r["step"] < abort
    ]

    both_before_abort = sum(
        bool(
            r.get("fixed_pad_contact")
            and r.get("moving_pad_contact")
        )
        for r in valid_rows
    )

    return {
        "latch_step": latch,
        "first_lift_step": lift,
        "first_lift_contact_loss": first_loss,
        "first_abort_step": abort,
        "both_before_abort": both_before_abort,
        "object_rise_mm": report.get(
            "b611_max_object_rise_mm"
        ),
        "max_slip_mm": report.get(
            "max_relative_slip_mm"
        ),
        "final_phase": report.get("b611_phase"),
        "abort_reason": report.get(
            "b611_abort_reason"
        ),
        "grasp_lift_verified": bool(
            report.get("b611_guarded_lift_verified")
        ),
    }

before = metrics(baseline)
after = metrics(new_report)

summary = {
    "stage": "B409.6.30",
    "episode": 56,
    "offset_y_mm": -2,
    "candidate_step": 123,
    "candidate_target_deg": actual_deg[:5].tolist(),
    "baseline": before,
    "intervention": after,
    "execution": "PASS",
    "scene_hash": EXPECTED,
    "source_modified": False,
    "xml_modified": False,
    "real_robot_connection": False,
    "torque_enable": False,
    "active_scale": 0.0,
}

output = OUT / "B409_6_30_FINAL.json"

output.write_text(
    json.dumps(
        summary,
        indent=2,
        ensure_ascii=False,
    )
)

print("\n========== B409.6.30 COMPARISON ==========")

for key in before:
    print(
        f"{key:<28}",
        "BASE:",
        before[key],
        "NEW:",
        after[key],
    )

print("\n========== B409.6.30 FINAL ==========")
print("EXECUTION: PASS")
print("GRASP_LIFT_PASS:", int(after["grasp_lift_verified"]))
print("SCENE_HASH: PASS")
print("SOURCE_MODIFIED: NO")
print("XML_MODIFIED: NO")
print("ACTIVE_SCALE: 0.0")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("RESULT_JSON:", output)
print("B409.6.30 COMPLETE")
