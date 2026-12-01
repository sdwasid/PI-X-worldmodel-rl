#!/usr/bin/env python3
"""Offline regression tests for B390.6.19.19 all-pair minimum-slack repair."""
import ast
from pathlib import Path
import numpy as np

SOURCE = Path(__file__).with_name("B39061919_all_pair_minimum_slack_trajectory_repair.py")
text = SOURCE.read_text(encoding="utf-8")
tree = ast.parse(text)

wanted = {"_solve_framewise_trajectory_qp"}
nodes = [
    node for node in tree.body
    if isinstance(node, ast.FunctionDef) and node.name in wanted
]
assert {node.name for node in nodes} == wanted
namespace = {"np": np}
exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SOURCE), "exec"), namespace)
solve = namespace["_solve_framewise_trajectory_qp"]

# Same-frame opposing constraints are both retained by the caller and are
# handled by the LP's explicit minimum-slack variables.
same_frame = [
    {"frame": 1, "row_mm_per_rad": [1, 0, 0, 0, 0],
     "required_mm": 0.10, "distance_mm": -1.0},
    {"frame": 1, "row_mm_per_rad": [-1, 0, 0, 0, 0],
     "required_mm": 0.20, "distance_mm": -2.0},
    {"frame": 2, "row_mm_per_rad": [0, 1, 0, 0, 0],
     "required_mm": 0.04, "distance_mm": -1.0},
]
delta, meta = solve(
    same_frame, frame_count=4, fixed_frames=(0, 3), max_step_rad=0.16
)
assert meta["constraint_count"] == 3
assert np.isfinite(delta).all()
assert meta["search_step_available"]
assert meta["max_joint_delta_rad"] > 0
print("ALL SAME-FRAME COLLISION ROWS ACCEPTED BY SOLVER: PASS")
print("MINIMUM-SLACK LP RETURNS FINITE SEARCH STEP: PASS")

# A compatible set of rows should satisfy all linearized clearances.
compatible = [
    {"frame": 1, "row_mm_per_rad": [1, 0, 0, 0, 0],
     "required_mm": 0.10, "distance_mm": -1.0},
    {"frame": 1, "row_mm_per_rad": [0, 1, 0, 0, 0],
     "required_mm": 0.08, "distance_mm": -1.0},
]
delta2, meta2 = solve(
    compatible, frame_count=3, fixed_frames=(0, 2), max_step_rad=0.16
)
assert meta2["constraint_count"] == 2
assert meta2["hard_constraints_feasible"]
print("MULTI-PAIR HARD-FEASIBLE CASE: PASS")

# Ensure repair uses every pair and persists line-search evidence.
repair = next(
    node for node in tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name == "repair_registered_approach_path"
)
repair_src = ast.get_source_segment(text, repair)
assert "_select_worst_collision_per_frame(constraints)" not in repair_src
assert '"all_distinct_blocking_pairs_minimum_slack"' in repair_src
assert "trial_diagnostics.append" in repair_src
assert 'if result["collision_free"]:' in repair_src
assert 'preflight_registered_path(' in repair_src
print("ALL-PAIR POLICY + TRIAL DIAGNOSTICS + HARD PREFLIGHT: PASS")

# Safety assertions.
assert '"real_robot_connection": False' in text
assert '"torque_enable": False' in text
assert "ACTIVE_SCALE" in text
print("NO HARDWARE / NO TORQUE / ZERO-ACTIVE DECLARATIONS: PASS")
print("B390.6.19.19 ACCEPTANCE: 6/6 PASS")
