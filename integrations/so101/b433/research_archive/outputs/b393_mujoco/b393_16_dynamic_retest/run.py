import os
import json
import runpy
import shutil
from pathlib import Path

import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path("outputs/b393_mujoco")
OUT = ROOT / "b393_16_dynamic_retest"
OUT.mkdir(parents=True, exist_ok=True)

candidate = json.loads(
    (ROOT / "b393_15_micro_clearance/B393_15_RESULTS.json").read_text()
)

assert candidate["target_contact_removed"] is True

qnew = candidate["best"]["q_deg"]

source_closure = ROOT / "b393_6_dynamic_closure/run.py"
source_lift = ROOT / "b393_8_dynamic_lift/run.py"

assert source_closure.exists()
assert source_lift.exists()

closure_text = source_closure.read_text()
lift_text = source_lift.read_text()

# Inspect the source anchor before changing the reference pose.
anchor = 'qbase = np.asarray('

if anchor not in closure_text:
    print("PATCH_ABORTED: CLOSURE_QBASE_ANCHOR_NOT_FOUND")
    print("No original scripts were modified.")
    raise SystemExit(1)

# Insert the candidate override immediately before
# the first use of the reference pose in the closure script.
# This requires the original script to define qbase
# before its first use.
lines = closure_text.splitlines()

insert_at = None

for i, line in enumerate(lines):
    if line.startswith("qbase = "):
        insert_at = i
        break

if insert_at is None:
    print("PATCH_ABORTED: QBASE_ASSIGNMENT_NOT_FOUND")
    raise SystemExit(1)

# Find the end of the qbase assignment conservatively.
# Do not guess where a multiline assignment ends.
import ast

tree = ast.parse(closure_text)

target_node = None

for node in tree.body:
    if isinstance(node, (ast.Assign, ast.AnnAssign)):
        targets = (
            node.targets
            if isinstance(node, ast.Assign)
            else [node.target]
        )

        if any(
            isinstance(t, ast.Name) and t.id == "qbase"
            for t in targets
        ):
            target_node = node
            break

if target_node is None:
    print("PATCH_ABORTED: QBASE_AST_NOT_FOUND")
    raise SystemExit(1)

override = (
    "\n"
    "# B393.16: local collision-free candidate\n"
    f"qbase = np.asarray({qnew!r}, dtype=float)\n"
)

lines.insert(target_node.end_lineno, override)

patched_closure = "\n".join(lines) + "\n"

# B393.8 runs B393.6 by path.
# Redirect only the copied lift script.
old_path = (
    "b393_6_dynamic_closure/run.py"
)

new_path = (
    "b393_16_dynamic_retest/closure.py"
)

assert lift_text.count(old_path) == 1, (
    "LIFT_CLOSURE_REFERENCE_MISMATCH"
)

patched_lift = lift_text.replace(
    old_path, new_path, 1
)

closure_copy = OUT / "closure.py"
lift_copy = OUT / "lift.py"

closure_copy.write_text(patched_closure)
lift_copy.write_text(patched_lift)

# Keep all output files from the original experiments intact.
# The copied scripts still contain original output paths,
# so redirect those paths to this isolated directory.
for path in (closure_copy, lift_copy):
    s = path.read_text()

    s = s.replace(
        "b393_6_dynamic_closure",
        "b393_16_dynamic_retest"
    )

    s = s.replace(
        "b393_8_dynamic_lift",
        "b393_16_dynamic_retest"
    )

    path.write_text(s)

print("=" * 70)
print("B393.16 DYNAMIC RETEST")
print("=" * 70)
print("CANDIDATE_Q_DEG:", qnew)
print("ORIGINAL_SCRIPTS_MODIFIED: False")
print("ORIGINAL_XML_MODIFIED: False")

# Monitor the exact collision pair throughout the replay.
original_step = mujoco.mj_step

contact_frames = 0
max_pen_mm = 0.0
first_contact_s = None
last_contact_s = None

def monitored_step(m, d, *args, **kwargs):
    global contact_frames
    global max_pen_mm
    global first_contact_s
    global last_contact_s

    result = original_step(m, d, *args, **kwargs)

    bin_id = mujoco.mj_name2id(
        m,
        mujoco.mjtObj.mjOBJ_GEOM,
        "b386_visual_bin2_near"
    )

    assert bin_id >= 0

    frame_contact = False

    for c in d.contact[:d.ncon]:
        if {
            int(c.geom1), int(c.geom2)
        } != {bin_id, 42}:
            continue

        if c.dist <= 0:
            frame_contact = True
            max_pen_mm = max(
                max_pen_mm,
                -float(c.dist) * 1000
            )

    if frame_contact:
        contact_frames += 1

        if first_contact_s is None:
            first_contact_s = float(d.time)

        last_contact_s = float(d.time)

    return result

mujoco.mj_step = monitored_step

try:
    runpy.run_path(str(lift_copy))
finally:
    mujoco.mj_step = original_step

# Read the newly generated lift result.
result_files = list(
    OUT.glob("B393_8_RESULTS.json")
)

assert len(result_files) == 1, (
    "RETEST_LIFT_RESULT_NOT_FOUND"
)

lift_result = json.loads(
    result_files[0].read_text()
)

lift_pass = bool(
    lift_result.get("lift_screen_pass", False)
)

collision_pass = contact_frames == 0

overall_pass = lift_pass and collision_pass

report = {
    "stage": "B393.16",
    "candidate_q_deg": qnew,
    "lift_screen_pass": lift_pass,
    "bin_gripper_contact_frames": contact_frames,
    "bin_gripper_max_pen_mm": max_pen_mm,
    "first_contact_s": first_contact_s,
    "last_contact_s": last_contact_s,
    "target_collision_path_pass": collision_pass,
    "combined_screen_pass": overall_pass,
    "all_collision_pairs_verified": False,
    "complete_grasp_success_verified": False,
    "original_scripts_modified": False,
    "original_xml_modified": False,
    "active_scale": 0.0,
    "hardware_connected": False,
    "torque_enable": False
}

path = OUT / "B393_16_RESULTS.json"

path.write_text(
    json.dumps(report, indent=2)
)

print("\n========== B393.16 SUMMARY ==========")
print("LIFT_SCREEN_PASS:", lift_pass)
print("BIN_GRIPPER_CONTACT_FRAMES:", contact_frames)
print("BIN_GRIPPER_MAX_PEN_MM:", round(max_pen_mm, 6))
print("FIRST_CONTACT_S:", first_contact_s)
print("LAST_CONTACT_S:", last_contact_s)
print("TARGET_COLLISION_PATH_PASS:", collision_pass)
print("COMBINED_SCREEN_PASS:", overall_pass)
print("ALL_COLLISION_PAIRS_VERIFIED: False")
print("COMPLETE_GRASP_SUCCESS_VERIFIED: False")
print("ORIGINAL_SCRIPTS_MODIFIED: False")
print("ORIGINAL_XML_MODIFIED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_CONNECTED: False")
print("TORQUE_ENABLE: False")
print("RESULT_FILE:", path)
print("B393.16 COMPLETE")
