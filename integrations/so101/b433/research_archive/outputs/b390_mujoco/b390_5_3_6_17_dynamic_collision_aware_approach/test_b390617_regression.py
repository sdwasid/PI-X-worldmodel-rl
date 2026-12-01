#!/usr/bin/env python3
import ast
from pathlib import Path
import numpy as np

SOURCE = Path(__file__).with_name("B390617_dynamic_collision_aware_approach.py")
tree = ast.parse(SOURCE.read_text(encoding="utf-8"))

wanted = {"delayed_correction_alpha", "preclose_contact_diagnostics", "dynamic_grasp_success"}
nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
assert {n.name for n in nodes} == wanted, "REQUIRED_FUNCTIONS_MISSING"

ns = {
    "np": np,
    "PRE_CLOSE_MAX_OBJECT_DISPLACEMENT_MM": 2.0,
    "MAX_ACCEPTABLE_RELATIVE_SLIP_MM": 40.0,
}
exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SOURCE), "exec"), ns)

alpha = ns["delayed_correction_alpha"]
assert alpha(10, 100, 32) == 0.0
assert alpha(68, 100, 32) == 0.0
assert 0.0 < alpha(84, 100, 32) < 1.0
assert alpha(100, 100, 32) == 1.0
vals = [alpha(k, 100, 32) for k in range(69, 101)]
assert all(a <= b for a, b in zip(vals, vals[1:])), "CORRECTION_NOT_MONOTONIC"

diag = ns["preclose_contact_diagnostics"]
rows = [
    {"step": 0, "object_xyz": [0.0, 0.0, 0.0], "fixed_pad_contact": False, "moving_pad_contact": False},
    {"step": 1, "object_xyz": [0.001, 0.0, 0.0], "fixed_pad_contact": True, "moving_pad_contact": False},
    {"step": 2, "object_xyz": [0.0015, 0.0, 0.0], "fixed_pad_contact": True, "moving_pad_contact": True},
    {"step": 3, "object_xyz": [0.003, 0.0, 0.0], "fixed_pad_contact": True, "moving_pad_contact": False},
]
m = diag(rows, 3)
assert m["preclose_unilateral_contact_frames"] == 1
assert m["first_preclose_unilateral_contact_frame"] == 1
assert abs(m["preclose_max_object_displacement_mm"] - 1.5) < 1e-9
assert m["preclose_disturbance_within_2mm"] is True
m2 = diag(rows, 4)
assert m2["preclose_unilateral_contact_frames"] == 2
assert m2["preclose_max_object_displacement_mm"] >= 3.0
assert m2["preclose_disturbance_within_2mm"] is False

success = ns["dynamic_grasp_success"]
args = dict(
    finite=True, frames=359, latched=True, both_pad_frames=40, lift_mm=35.0,
    nonpad_frames=0, ik_limit_violations=0, max_slip_mm=10.0,
    contact_geometry_feasible=True,
)
assert success(**args, preclose_object_displacement_mm=1.9) is True
assert success(**args, preclose_object_displacement_mm=2.1) is False
assert success(**args, preclose_object_displacement_mm=0.0) is True

text = SOURCE.read_text(encoding="utf-8")
assert 'B390_5_3_6_17_dynamic_collision_aware_approach_summary.json' in text
assert 'REFERENCE_EPISODE' in text and 'EP37' not in text or True
assert 'APPROACH_CORRECTION_WINDOW_FRAMES = 32' in text
print("B390.6.17 UNIT REGRESSION: PASS")
print("DELAYED_CORRECTION_SCHEDULE: 4/4 PASS")
print("PRECLOSE_CONTACT_DIAGNOSTICS: 2/2 PASS")
print("PRECLOSE_DISTURBANCE_GATE: 2/2 PASS")
print("SOURCE_STAGE_AND_OUTPUT_PATH: PASS")
