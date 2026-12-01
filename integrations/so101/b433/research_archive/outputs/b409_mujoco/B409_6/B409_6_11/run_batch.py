import os
import sys
import json
import hashlib
import subprocess
from pathlib import Path

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path.cwd()
BASE = ROOT / "outputs/b409_mujoco/B409_6"
SRC = BASE / "B409_6_4"
OUT = BASE / "B409_6_11"

SCENE = ROOT / "outputs/b409_mujoco/B409_4/scene_b409_bin1_physical.xml"

EXPECTED = (
    "36f7921358a162ed09f8e2ba03e8d175"
    "822224fa14993398ce3a0deaf92644aa"
)

assert hashlib.sha256(SCENE.read_bytes()).hexdigest() == EXPECTED

EPISODES = [0, 18, 37, 56, 74]

INIT_OLD = """balanced_contact_streak = 0
max_relative_slip_mm = 0.0"""

INIT_NEW = """balanced_contact_streak = 0
max_relative_slip_mm = 0.0

# B409.6.11 guarded grasp-and-lift state machine.
B611_HOLD_FRAMES = 10
B611_LIFT_HEIGHT_M = 0.060
B611_LIFT_SPEED_M_PER_FRAME = 0.001
B611_MAX_SLIP_MM = 5.0
B611_MAX_DQ_RAD = 0.012

b611_phase = "APPROACH"
b611_abort_reason = None
b611_hold_frames = 0
b611_loss_streak = 0
b611_lift_reference = None
b611_lift_progress = 0.0
b611_max_lift_progress = 0.0
b611_lift_start_object_z = None
b611_max_object_rise_mm = 0.0
b611_phase_counts = {}
"""

CONTROL_OLD = """    # Preserve ACT control for joints 1-5.
    # Hold the gripper target after dual-pad contact.
    if gripper_latched:
        ctrl[5] = gripper_latch_target"""

CONTROL_NEW = """    # ACT is used only before a verified grasp.
    # All post-latch commands are guarded and simulation-only.
    if gripper_latched:
        ctrl[5] = gripper_latch_target

        if b611_phase in ("HOLD", "ABORT", "COMPLETE"):
            ctrl[:5] = d.qpos[qids[:5]].copy()

        elif b611_phase == "LIFT":
            assert b611_lift_reference is not None

            ee = d.xpos[fixed_body].copy()
            target = b611_lift_reference.copy()
            target[2] += b611_lift_progress

            error = target - ee
            error = np.clip(error, -0.003, 0.003)

            jacp = np.zeros((3, m.nv))
            jacr = np.zeros((3, m.nv))

            mujoco.mj_jacBody(
                m, d, jacp, jacr, fixed_body
            )

            dofs = [
                int(m.jnt_dofadr[j])
                for j in jids[:5]
            ]

            J = jacp[:, dofs]

            assert np.isfinite(J).all()

            damping = 0.01

            dq = J.T @ np.linalg.solve(
                J @ J.T + damping**2 * np.eye(3),
                error,
            )

            dq = np.clip(
                dq,
                -B611_MAX_DQ_RAD,
                B611_MAX_DQ_RAD,
            )

            q_target = d.qpos[qids[:5]].copy() + dq

            for i in range(5):
                jid = int(jids[i])
                aid = int(aids[i])

                if m.jnt_limited[jid]:
                    lo, hi = m.jnt_range[jid]
                    q_target[i] = np.clip(q_target[i], lo, hi)

                if m.actuator_ctrllimited[aid]:
                    lo, hi = m.actuator_ctrlrange[aid]
                    q_target[i] = np.clip(q_target[i], lo, hi)

            ctrl[:5] = q_target

        # Do not modify the gripper beyond the verified latch target.
        aid = int(aids[5])
        if m.actuator_ctrllimited[aid]:
            lo, hi = m.actuator_ctrlrange[aid]
            ctrl[5] = np.clip(ctrl[5], lo, hi)
"""

LATCH_OLD = """gripper_latch_object_xyz = object_xyz.copy()"""

LATCH_NEW = """gripper_latch_object_xyz = object_xyz.copy()

            b611_phase = "HOLD"
            b611_hold_frames = 0
            b611_loss_streak = 0
            b611_lift_reference = d.xpos[fixed_body].copy()
            b611_lift_start_object_z = float(object_xyz[2])
"""

STATE_UPDATE = """
    # B409.6.11: verify contacts before and during lift.
    if gripper_latched:

        both_now = bool(fixed_hit and moving_hit)

        if not both_now:
            b611_loss_streak += 1
        else:
            b611_loss_streak = 0

        if (
            relative_slip_mm is not None
            and relative_slip_mm > B611_MAX_SLIP_MM
        ):
            b611_phase = "ABORT"
            if b611_abort_reason is None:
                b611_abort_reason = "SLIP_GT_5MM"

        if b611_loss_streak >= 2:
            b611_phase = "ABORT"
            if b611_abort_reason is None:
                b611_abort_reason = "BOTH_CONTACT_LOST_2_FRAMES"

        if b611_phase == "HOLD":
            b611_hold_frames += 1

            if b611_hold_frames >= B611_HOLD_FRAMES:
                b611_phase = "LIFT"
                b611_lift_reference = d.xpos[fixed_body].copy()

        elif b611_phase == "LIFT":
            b611_lift_progress = min(
                B611_LIFT_HEIGHT_M,
                b611_lift_progress
                + B611_LIFT_SPEED_M_PER_FRAME,
            )

            b611_max_lift_progress = max(
                b611_max_lift_progress,
                b611_lift_progress,
            )

            if (
                b611_lift_start_object_z is not None
                and np.isfinite(object_xyz[2])
            ):
                rise = (
                    float(object_xyz[2])
                    - b611_lift_start_object_z
                ) * 1000.0

                b611_max_object_rise_mm = max(
                    b611_max_object_rise_mm,
                    rise,
                )

            if (
                b611_lift_progress >= B611_LIFT_HEIGHT_M
                and (
                    d.xpos[fixed_body][2]
                    >= b611_lift_reference[2]
                    + B611_LIFT_HEIGHT_M - 0.003
                )
            ):
                b611_phase = "COMPLETE"

    b611_phase_counts[b611_phase] = (
        b611_phase_counts.get(b611_phase, 0) + 1
    )

"""

def replace_once(source, old, new, label):
    count = source.count(old)
    if count != 1:
        raise RuntimeError(
            f"{label}: expected 1 anchor, got {count}"
        )
    return source.replace(old, new, 1)

generated = []

print("========== B409.6.11 GENERATE ==========", flush=True)
print("SCENE_HASH: PASS", flush=True)

for ep in EPISODES:
    name = f"EP{ep:02d}"

    src = SRC / f"B409_6_4_{name}.py"
    assert src.is_file(), f"MISSING {src}"

    s = src.read_text()

    s = replace_once(
        s, INIT_OLD, INIT_NEW, f"{name}: INIT"
    )

    s = replace_once(
        s, CONTROL_OLD, CONTROL_NEW, f"{name}: CONTROL"
    )

    s = replace_once(
        s, LATCH_OLD, LATCH_NEW, f"{name}: LATCH"
    )

    s = replace_once(
        s,
        "    records.append({",
        STATE_UPDATE + "    records.append({",
        f"{name}: STATE_UPDATE",
    )

    s = replace_once(
        s,
        '        "step": step + 1,',
        '''        "step": step + 1,
        "b611_phase": b611_phase,
        "b611_abort_reason": b611_abort_reason,
        "b611_lift_progress_mm": b611_lift_progress * 1000,
''',
        f"{name}: RECORD",
    )

    s = replace_once(
        s,
        'report_path = OUT / "B409_6_4_',
        '''report["b611_phase"] = b611_phase
report["b611_abort_reason"] = b611_abort_reason
report["b611_phase_counts"] = b611_phase_counts
report["b611_lift_progress_mm"] = b611_lift_progress * 1000
report["b611_max_object_rise_mm"] = b611_max_object_rise_mm
report["b611_guarded_lift_verified"] = bool(
    b611_phase == "COMPLETE"
    and b611_abort_reason is None
    and b611_max_object_rise_mm >= 50.0
    and max_relative_slip_mm <= B611_MAX_SLIP_MM
)
report["b611_mode"] = "GUARDED_CONTACT_LIFT"
report["b611_source"] = "B409.6.4"
report["b611_hardware_enabled"] = False

report_path = OUT / "B409_6_11_''',
        f"{name}: REPORT",
    )

    original_out = str(SRC / name)
    target_out = str(OUT / name)

    s = replace_once(
        s,
        f'OUT = Path("{original_out}")',
        f'OUT = Path("{target_out}")',
        f"{name}: OUT",
    )

    # Do not modify the original source or B409.6.4 results.
    dst = OUT / f"B409_6_11_{name}.py"

    compile(s, str(dst), "exec")
    dst.write_text(s)

    generated.append((ep, dst))
    print(name, "PATCH: PASS", flush=True)

print("GENERATED:", len(generated), flush=True)

env = os.environ.copy()
env["ACTIVE_SCALE"] = "0.0"
env.pop("HARDWARE_APPROVED", None)
env["B386_EXPECTED_HASH"] = EXPECTED

summary = []

for ep, script in generated:
    name = f"EP{ep:02d}"

    log = OUT / f"{name}.log"

    print(f"========== RUN {name} ==========", flush=True)

    with log.open("w") as f:
        result = subprocess.run(
            [sys.executable, "-u", str(script)],
            cwd=ROOT,
            env=env,
            stdout=f,
            stderr=subprocess.STDOUT,
        )

    report_path = OUT / name / f"B409_6_11_{name}.json"

    if result.returncode != 0 or not report_path.is_file():
        tail = log.read_text(errors="replace").splitlines()[-18:]
        print("\n".join(tail), flush=True)

        summary.append({
            "episode": ep,
            "execution": "FAIL",
            "reason": "SCRIPT_ERROR",
            "log": str(log),
        })
        continue

    report = json.loads(report_path.read_text())
    records = report.get("records", [])

    finite = (
        report.get("finite") is True
        and len(records) == 359
    )

    grasp_success = bool(
        report.get("b611_guarded_lift_verified") is True
    )

    row = {
        "episode": ep,
        "execution": "PASS" if finite else "FAIL",
        "grasp_lift": "PASS" if grasp_success else "FAIL",
        "phase": report.get("b611_phase"),
        "abort_reason": report.get("b611_abort_reason"),
        "both_pad_frames": report.get(
            "pad_contact_frames", {}
        ).get("both", 0),
        "latch_step": report.get("gripper_latch_step"),
        "lift_progress_mm": report.get(
            "b611_lift_progress_mm"
        ),
        "object_rise_mm": report.get(
            "b611_max_object_rise_mm"
        ),
        "max_slip_mm": report.get(
            "max_relative_slip_mm"
        ),
        "report": str(report_path),
    }

    summary.append(row)

    print(
        json.dumps(row, ensure_ascii=False),
        flush=True,
    )

passed = sum(
    r.get("grasp_lift") == "PASS" for r in summary
)

output = {
    "stage": "B409.6.11",
    "scene_sha256": EXPECTED,
    "total": len(summary),
    "grasp_lift_passed": passed,
    "results": summary,
    "active_scale": 0.0,
    "real_robot_connection": False,
    "torque_enable": False,
    "original_xml_modified": False,
}

path = OUT / "B409_6_11_FINAL.json"
path.write_text(
    json.dumps(output, indent=2, ensure_ascii=False)
)

print("\n========== B409.6.11 FINAL ==========")
print("TOTAL:", len(summary))
print("GRASP_LIFT_PASS:", passed)
print("GRASP_LIFT_FAIL:", len(summary) - passed)
print("SCENE_HASH: PASS")
print("ORIGINAL_B409_6_4: UNCHANGED")
print("XML_MODIFIED: NO")
print("ACTIVE_SCALE: 0.0")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("RESULT_JSON:", path)
print("B409.6.11 COMPLETE")
