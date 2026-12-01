import os
import json
import ast
import runpy
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs/b393_mujoco")
OUT = ROOT / "b393_18_dynamic_robustness"
OUT.mkdir(parents=True, exist_ok=True)

SOURCE_CLOSURE = ROOT / "b393_16_dynamic_retest/closure.py"
SOURCE_LIFT = ROOT / "b393_16_dynamic_retest/lift.py"
SOURCE_CANDIDATE = ROOT / (
    "b393_15_micro_clearance/B393_15_RESULTS.json"
)

assert SOURCE_CLOSURE.exists()
assert SOURCE_LIFT.exists()
assert SOURCE_CANDIDATE.exists()

candidate = json.loads(SOURCE_CANDIDATE.read_text())
qbase = np.asarray(candidate["best"]["q_deg"], dtype=float)

closure_source = SOURCE_CLOSURE.read_text()
lift_source = SOURCE_LIFT.read_text()

# B393.16 already inserted a qbase override.
# Replace only that override in each isolated copy.
tree = ast.parse(closure_source)

overrides = []

for node in tree.body:
    if not isinstance(node, ast.Assign):
        continue

    if any(
        isinstance(t, ast.Name) and t.id == "qbase"
        for t in node.targets
    ):
        overrides.append(node)

assert overrides, "QBASE_OVERRIDE_NOT_FOUND"

target = overrides[-1]

original_step = mujoco.mj_step
results = []

for name, delta in [
    ("A", -0.10),
    ("B", -0.25),
    ("C", -0.50),
]:
    case_dir = OUT / name
    case_dir.mkdir(parents=True, exist_ok=True)

    q = qbase.copy()
    q[3] += delta

    lines = closure_source.splitlines()

    replacement = (
        f"qbase = np.asarray({q.tolist()!r}, dtype=float)"
    )

    lines[
        target.lineno - 1:target.end_lineno
    ] = [replacement]

    patched_closure = "\n".join(lines) + "\n"

    # Redirect copied closure/lift scripts to the case directory.
    patched_closure = patched_closure.replace(
        "outputs/b393_mujoco/b393_16_dynamic_retest",
        str(case_dir)
    )

    patched_lift = lift_source.replace(
        "outputs/b393_mujoco/b393_16_dynamic_retest",
        str(case_dir)
    )

    patched_lift = patched_lift.replace(
        "b393_16_dynamic_retest/closure.py",
        f"b393_18_dynamic_robustness/{name}/closure.py"
    )

    closure_file = case_dir / "closure.py"
    lift_file = case_dir / "lift.py"

    closure_file.write_text(patched_closure)
    lift_file.write_text(patched_lift)

    stats = {
        "contact_frames": 0,
        "max_penetration_mm": 0.0,
        "first_contact_s": None,
        "last_contact_s": None,
    }

    def monitored_step(m, d, *args, **kwargs):
        result = original_step(m, d, *args, **kwargs)

        bin_id = mujoco.mj_name2id(
            m,
            mujoco.mjtObj.mjOBJ_GEOM,
            "b386_visual_bin2_near"
        )

        frame_contact = False

        for c in d.contact[:d.ncon]:
            if {
                int(c.geom1),
                int(c.geom2)
            } != {bin_id, 42}:
                continue

            if c.dist <= 0:
                frame_contact = True

                stats["max_penetration_mm"] = max(
                    stats["max_penetration_mm"],
                    -float(c.dist) * 1000
                )

        if frame_contact:
            stats["contact_frames"] += 1

            if stats["first_contact_s"] is None:
                stats["first_contact_s"] = float(d.time)

            stats["last_contact_s"] = float(d.time)

        return result

    mujoco.mj_step = monitored_step

    try:
        runpy.run_path(str(lift_file))
    finally:
        mujoco.mj_step = original_step

    lift_result_path = case_dir / "B393_8_RESULTS.json"

    assert lift_result_path.exists(), (
        f"{name}: LIFT_RESULT_MISSING"
    )

    lift_result = json.loads(
        lift_result_path.read_text()
    )

    lift_pass = bool(
        lift_result.get("lift_screen_pass", False)
    )

    target_collision_pass = (
        stats["contact_frames"] == 0
    )

    result = {
        "case": name,
        "wrist_flex_delta_deg": delta,
        "q_deg": q.tolist(),
        "lift_screen_pass": lift_pass,
        "contact_frames": stats["contact_frames"],
        "max_penetration_mm": stats["max_penetration_mm"],
        "first_contact_s": stats["first_contact_s"],
        "last_contact_s": stats["last_contact_s"],
        "target_collision_pass": target_collision_pass,
        "combined_screen_pass": (
            lift_pass and target_collision_pass
        ),
    }

    results.append(result)

    print("\n" + "=" * 60)
    print("CASE:", name)
    print("WRIST_FLEX_DELTA_DEG:", delta)
    print("LIFT_SCREEN_PASS:", lift_pass)
    print("CONTACT_FRAMES:", stats["contact_frames"])
    print(
        "MAX_PENETRATION_MM:",
        round(stats["max_penetration_mm"], 6)
    )
    print("TARGET_COLLISION_PASS:", target_collision_pass)
    print(
        "COMBINED_SCREEN_PASS:",
        result["combined_screen_pass"]
    )

# Rank collision-free successful lifts first.
results.sort(
    key=lambda x: (
        not x["combined_screen_pass"],
        not x["lift_screen_pass"],
        x["contact_frames"],
        x["max_penetration_mm"],
    )
)

best = results[0]

report = {
    "stage": "B393.18",
    "cases": results,
    "best": best,
    "all_collision_pairs_verified": False,
    "complete_grasp_success_verified": False,
    "original_scripts_modified": False,
    "original_xml_modified": False,
    "active_scale": 0.0,
    "hardware_connected": False,
    "torque_enable": False,
}

result_path = OUT / "B393_18_RESULTS.json"
result_path.write_text(json.dumps(report, indent=2))

print("\n" + "=" * 70)
print("B393.18 FINAL SUMMARY")
print("=" * 70)

for r in results:
    print(
        f"CASE={r['case']} "
        f"DELTA={r['wrist_flex_delta_deg']:+.2f}deg "
        f"LIFT={r['lift_screen_pass']} "
        f"CONTACT_FRAMES={r['contact_frames']} "
        f"MAX_PEN={r['max_penetration_mm']:.6f}mm "
        f"COMBINED={r['combined_screen_pass']}"
    )

print("BEST_CASE:", best["case"])
print("BEST_COMBINED_SCREEN_PASS:", best["combined_screen_pass"])
print("ALL_COLLISION_PAIRS_VERIFIED: False")
print("COMPLETE_GRASP_SUCCESS_VERIFIED: False")
print("ORIGINAL_SCRIPTS_MODIFIED: False")
print("ORIGINAL_XML_MODIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", result_path)
print("B393.18 COMPLETE")
