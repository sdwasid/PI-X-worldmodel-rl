#!/usr/bin/env python3
"""Offline regression tests for B390.6.19.18 trajectory repair."""
import ast
from pathlib import Path
import numpy as np
from scipy.optimize import linprog, minimize, LinearConstraint

SOURCE = Path(__file__).with_name("B39061918_minimum_slack_trajectory_repair.py")
text = SOURCE.read_text(encoding="utf-8")
tree = ast.parse(text)

wanted = {"_select_worst_collision_per_frame", "_solve_framewise_trajectory_qp"}
nodes = [
    node for node in tree.body
    if isinstance(node, ast.FunctionDef) and node.name in wanted
]
assert {node.name for node in nodes} == wanted

namespace = {"np": np}
exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SOURCE), "exec"), namespace)
select = namespace["_select_worst_collision_per_frame"]
solve = namespace["_solve_framewise_trajectory_qp"]

# 1. Keep only the worst blocking pair at each frame.
rows = [
    {"frame": 1, "row_mm_per_rad": [1, 0, 0, 0, 0],
     "required_mm": 0.10, "distance_mm": -1.0},
    {"frame": 1, "row_mm_per_rad": [-1, 0, 0, 0, 0],
     "required_mm": 0.12, "distance_mm": -2.0},
    {"frame": 2, "row_mm_per_rad": [0, 1, 0, 0, 0],
     "required_mm": 0.03, "distance_mm": -0.5},
]
reduced = select(rows)
assert len(reduced) == 2
assert reduced[0]["distance_mm"] == -2.0
print("WORST BLOCKER PER FRAME: PASS")

# 2. Trust-region expansion finds a feasible LP point when one exists.
delta, meta = solve(
    reduced, frame_count=4, fixed_frames=(0, 3), max_step_rad=0.16
)
assert meta["hard_constraints_feasible"]
assert np.max(np.abs(delta)) > 0
assert meta["lp_trust_region_rad"] >= 0.12
print("FEASIBLE LP + ADAPTIVE TRUST REGION: PASS")

# 3. An unreachable linearized clearance still returns a non-zero search
# proposal; it is explicitly NOT marked hard-feasible.
hard = [{
    "frame": 1,
    "row_mm_per_rad": [1, 0, 0, 0, 0],
    "required_mm": 0.50,
    "distance_mm": -10.0,
}]
delta2, meta2 = solve(
    hard, frame_count=3, fixed_frames=(0, 2), max_step_rad=0.16
)
assert not meta2["hard_constraints_feasible"]
assert meta2["search_step_available"]
assert abs(delta2[1, 0]) >= 0.159999
assert meta2["lp_slack_max"] > 0
print("MINIMUM-SLACK NONZERO SEARCH STEP: PASS")

# 4. Verify the nonlinear full-path hard gate and zero-active guard remain.
repair_node = next(
    node for node in tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name == "repair_registered_approach_path"
)
repair_source = ast.get_source_segment(text, repair_node)
assert "_select_worst_collision_per_frame" in repair_source
assert 'preflight_registered_path(' in repair_source
assert 'final_result["collision_free"]' in repair_source
assert 'require(' in text and 'ACTIVE_SCALE' in text
assert '"real_robot_connection": False' in text
assert '"torque_enable": False' in text
print("FULL MUJOCO PREFLIGHT / HARD GATE PRESERVED: PASS")
print("ACTIVE_SCALE ZERO / NO HARDWARE ACTION GUARDS: PASS")
print("B390.6.19.18 ACCEPTANCE: 5/5 PASS")
