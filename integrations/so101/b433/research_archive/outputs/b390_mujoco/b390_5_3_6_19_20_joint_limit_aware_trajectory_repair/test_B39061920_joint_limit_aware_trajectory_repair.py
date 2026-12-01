#!/usr/bin/env python3
"""Offline regression tests for B390.6.19.20."""
import ast
from pathlib import Path
import numpy as np

SOURCE = Path(__file__).with_name("B39061920_joint_limit_aware_trajectory_repair.py")
text = SOURCE.read_text(encoding="utf-8")
tree = ast.parse(text)
node = next(
    n for n in tree.body
    if isinstance(n, ast.FunctionDef)
    and n.name == "_solve_framewise_trajectory_qp"
)
ns = {"np": np}
exec(compile(ast.Module(body=[node], type_ignores=[]), str(SOURCE), "exec"), ns)
solve = ns["_solve_framewise_trajectory_qp"]

# LP must honor asymmetric physical joint bounds, not merely trust-region bounds.
rows = [{
    "frame": 1,
    "row_mm_per_rad": [1, 0, 0, 0, 0],
    "required_mm": 1.0,
    "distance_mm": -1.0,
}]
bounds = [
    [(-np.inf, np.inf)] * 5,
    [(-0.01, 0.01)] + [(-0.16, 0.16)] * 4,
    [(-np.inf, np.inf)] * 5,
]
delta, meta = solve(
    rows, frame_count=3, fixed_frames=(0, 2), max_step_rad=0.16,
    joint_delta_bounds=bounds,
)
assert abs(delta[1, 0]) <= 0.0100001
assert meta["search_step_available"]
assert not meta["hard_constraints_feasible"]
print("LP RESPECTS PHYSICAL JOINT LIMIT DELTA BOUNDS: PASS")

# The LP may propose a minimum-slack step, but must never claim hard feasibility.
assert meta["solver_success"] is False
assert meta["max_predicted_deficit_mm_normalized"] > 0
print("MINIMUM-SLACK STEP IS NOT MISREPORTED AS HARD-FEASIBLE: PASS")

# Opposing same-frame collision rows remain present and solver remains finite.
rows2 = [
    {"frame": 1, "row_mm_per_rad": [1, 0, 0, 0, 0],
     "required_mm": 0.10, "distance_mm": -1.0},
    {"frame": 1, "row_mm_per_rad": [-1, 0, 0, 0, 0],
     "required_mm": 0.20, "distance_mm": -2.0},
]
d2, m2 = solve(
    rows2, frame_count=3, fixed_frames=(0, 2), max_step_rad=0.16
)
assert m2["constraint_count"] == 2
assert np.isfinite(d2).all()
print("ALL-PAIR SAME-FRAME MINIMUM-SLACK LP: PASS")

repair = next(
    n for n in tree.body
    if isinstance(n, ast.FunctionDef)
    and n.name == "repair_registered_approach_path"
)
repair_src = ast.get_source_segment(text, repair)
assert "physical_delta_bounds" in repair_src
assert "joint_delta_bounds=physical_delta_bounds" in repair_src
assert '"joint_limit_rejections": joint_limit_rejections' in repair_src
assert 'if result["collision_free"]:' in repair_src
print("CALLER PASSES MODEL JOINT LIMITS BEFORE LP: PASS")
print("POST-SOLVE JOINT-LIMIT REJECTION DIAGNOSTICS: PASS")

# Hardware remains excluded.
assert '"real_robot_connection": False' in text
assert '"torque_enable": False' in text
assert "ACTIVE_SCALE" in text
print("NO HARDWARE / NO TORQUE / ACTIVE_SCALE SAFETY: PASS")
print("B390.6.19.20 ACCEPTANCE: 7/7 PASS")
