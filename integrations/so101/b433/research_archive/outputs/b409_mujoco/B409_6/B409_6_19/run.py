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
SRC = BASE / "B409_6_15"
OUT = BASE / "B409_6_19"

EXPECTED = (
    "36f7921358a162ed09f8e2ba03e8d175"
    "822224fa14993398ce3a0deaf92644aa"
)

SCENE = ROOT / (
    "outputs/b409_mujoco/B409_4/"
    "scene_b409_bin1_physical.xml"
)

assert hashlib.sha256(SCENE.read_bytes()).hexdigest() == EXPECTED

def replace_one(s, old, new):
    assert s.count(old) == 1, (
        "ANCHOR_MISMATCH", old[:80], s.count(old)
    )
    return s.replace(old, new, 1)

env = os.environ.copy()
env["ACTIVE_SCALE"] = "0.0"
env.pop("HARDWARE_APPROVED", None)
env["B386_EXPECTED_HASH"] = EXPECTED

results = []

print("========== B409.6.19 ROTATION STABILIZED LIFT ==========")
print("SCENE_HASH: PASS", flush=True)

for label, offset in [("YM4", -4), ("YM2", -2)]:

    source = SRC / f"B409_6_15_EP56_{label}.py"
    assert source.is_file(), source

    original_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    s = source.read_text()

    # Initialize rotational reference.
    s = replace_one(
        s,
        'b611_phase = "APPROACH"',
        '''b619_rot_ref = None
b611_phase = "APPROACH"''',
    )

    # Capture the gripper orientation at the actual HOLD -> LIFT transition.
    s = replace_one(
        s,
        '                b611_lift_reference = d.xpos[fixed_body].copy()',
        '''                b611_lift_reference = d.xpos[fixed_body].copy()
                b619_rot_ref = d.xmat[fixed_body].reshape(3, 3).copy()''',
    )

    # Replace only the lift controller, leaving contact detection,
    # actuator constraints, object setup and physics unchanged.
    pattern = (
        r'(?ms)^        elif b611_phase == "LIFT":\n'
        r'.*?(?=^        # Do not modify the gripper)'
    )

    replacement = '''        elif b611_phase == "LIFT":
            assert b611_lift_reference is not None
            assert b619_rot_ref is not None

            ee = d.xpos[fixed_body].copy()
            R = d.xmat[fixed_body].reshape(3, 3).copy()

            target = b611_lift_reference.copy()
            target[2] += b611_lift_progress

            # Keep the original XY position while lifting vertically.
            pos_error = np.clip(
                target - ee,
                -0.003,
                0.003,
            )

            # Small-angle orientation error in world coordinates.
            rot_error = 0.5 * (
                np.cross(R[:, 0], b619_rot_ref[:, 0])
                + np.cross(R[:, 1], b619_rot_ref[:, 1])
                + np.cross(R[:, 2], b619_rot_ref[:, 2])
            )

            rot_error = np.clip(
                rot_error, -0.05, 0.05
            )

            jacp = np.zeros((3, m.nv))
            jacr = np.zeros((3, m.nv))

            mujoco.mj_jacBody(
                m, d, jacp, jacr, fixed_body
            )

            dofs = [
                int(m.jnt_dofadr[j])
                for j in jids[:5]
            ]

            # Weighted 6D task for a five-joint arm.
            orientation_weight = 0.06

            J = np.vstack([
                jacp[:, dofs],
                orientation_weight * jacr[:, dofs],
            ])

            e = np.concatenate([
                pos_error,
                orientation_weight * rot_error,
            ])

            damping = 0.01

            dq = np.linalg.solve(
                J.T @ J + damping**2 * np.eye(5),
                J.T @ e,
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

'''

    s, n = re.subn(pattern, replacement, s, count=1)
    assert n == 1, "LIFT_CONTROLLER_PATCH_FAILED"

    # Add physical orientation diagnostics to every record.
    s = replace_one(
        s,
        '        "step": step + 1,',
        '''        "step": step + 1,
        "b619_orientation_error_deg": (
            float(np.rad2deg(np.arccos(np.clip(
                (
                    np.trace(
                        b619_rot_ref.T
                        @ d.xmat[fixed_body].reshape(3, 3)
                    ) - 1.0
                ) / 2.0,
                -1.0, 1.0,
            ))))
            if b619_rot_ref is not None else None
        ),
''',
    )

    target = OUT / label / "EP56"

    s, n = re.subn(
        r'^OUT = Path\("[^"]+"\)$',
        f'OUT = Path("{target}")',
        s,
        count=1,
        flags=re.M,
    )
    assert n == 1, "OUTPUT_PATCH_FAILED"

    s = replace_one(
        s,
        'report_path = OUT / "B409_6_15_EP56.json"',
        '''report["b619_controller"] = "WEIGHTED_6D_DLS"
report["b619_rotation_weight"] = 0.06
report["b619_ablation"] = False

report_path = OUT / "B409_6_19_EP56.json"''',
    )

    script = OUT / f"B409_6_19_EP56_{label}.py"

    compile(s, str(script), "exec")
    script.write_text(s)

    print(
        f"========== RUN EP56 Y={offset}mm ==========",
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
    ).hexdigest() == original_hash

    report_file = target / "B409_6_19_EP56.json"

    if proc.returncode != 0 or not report_file.is_file():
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

    d = json.loads(report_file.read_text())
    rows = d.get("records", [])

    lift_rows = [
        r for r in rows
        if r.get("b611_phase") == "LIFT"
    ]

    both_lift = sum(
        bool(
            r.get("fixed_pad_contact")
            and r.get("moving_pad_contact")
        )
        for r in lift_rows
    )

    orientation_errors = [
        r["b619_orientation_error_deg"]
        for r in lift_rows
        if r.get("b619_orientation_error_deg") is not None
    ]

    if lift_rows:
        initial_xyz = lift_rows[0]["object_xyz"]
        last_xyz = lift_rows[-1]["object_xyz"]

        xy_drift_mm = (
            (
                (last_xyz[0] - initial_xyz[0]) ** 2
                + (last_xyz[1] - initial_xyz[1]) ** 2
            ) ** 0.5
        ) * 1000
    else:
        xy_drift_mm = None

    row = {
        "episode": 56,
        "offset_y_mm": offset,
        "execution": (
            "PASS"
            if d.get("finite") is True and len(rows) == 359
            else "FAIL"
        ),
        "latch_step": d.get("gripper_latch_step"),
        "entered_lift": bool(lift_rows),
        "lift_both_contact_frames": both_lift,
        "max_orientation_error_deg": (
            max(orientation_errors)
            if orientation_errors else None
        ),
        "object_xy_drift_during_lift_mm": xy_drift_mm,
        "object_rise_mm": d.get("b611_max_object_rise_mm"),
        "max_slip_mm": d.get("max_relative_slip_mm"),
        "lift_progress_mm": d.get("b611_lift_progress_mm"),
        "final_phase": d.get("b611_phase"),
        "abort_reason": d.get("b611_abort_reason"),
        "grasp_lift_verified": bool(
            d.get("b611_guarded_lift_verified")
        ),
        "report": str(report_file),
    }

    results.append(row)

    print(json.dumps(row, ensure_ascii=False), flush=True)

baseline = json.loads(
    (SRC / "B409_6_15_FINAL.json").read_text()
)

output = OUT / "B409_6_19_FINAL.json"

summary = {
    "stage": "B409.6.19",
    "baseline": baseline["cases"],
    "rotation_stabilized": results,
    "scene_sha256": EXPECTED,
    "execution_pass": sum(
        r.get("execution") == "PASS" for r in results
    ),
    "grasp_lift_pass": sum(
        r.get("grasp_lift_verified") is True for r in results
    ),
    "source_modified": False,
    "xml_modified": False,
    "active_scale": 0.0,
    "real_robot_connection": False,
    "torque_enable": False,
}

output.write_text(
    json.dumps(summary, indent=2, ensure_ascii=False)
)

print("\n========== B409.6.19 FINAL ==========")

for r in results:
    print(
        "Y_MM:", r["offset_y_mm"],
        "EXEC:", r.get("execution"),
        "LIFT_BOTH:", r.get("lift_both_contact_frames"),
        "OBJECT_RISE_MM:", r.get("object_rise_mm"),
        "XY_DRIFT_MM:", r.get(
            "object_xy_drift_during_lift_mm"
        ),
        "ROT_ERR_DEG:", r.get(
            "max_orientation_error_deg"
        ),
        "SLIP_MM:", r.get("max_slip_mm"),
        "PHASE:", r.get("final_phase"),
        "ABORT:", r.get("abort_reason"),
        flush=True,
    )

print("EXECUTION_PASS:", summary["execution_pass"])
print("GRASP_LIFT_PASS:", summary["grasp_lift_pass"])
print("SOURCE_MODIFIED: NO")
print("XML_MODIFIED: NO")
print("ACTIVE_SCALE: 0.0")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("RESULT_JSON:", output)
print("B409.6.19 COMPLETE")
