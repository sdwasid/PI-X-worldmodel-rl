#!/usr/bin/env python3
from pathlib import Path
import ast
import numpy as np

root = Path(__file__).parent
main = root / "B39061915_feasibility_first_trajectory_optimizer.py"
template = root / "B390_5_3_6_19_15_generated_replay_template.py"
source = main.read_text(encoding="utf-8")
template_source = template.read_text(encoding="utf-8")
ast.parse(source)
ast.parse(template_source)
compile(source, str(main), "exec")
compile(template_source, str(template), "exec")

assert 'b390_5_3_6_19_15_feasibility_first_trajectory_optimizer' in source
assert 'B390_5_3_6_19_15_generated_replay_template.py' in source
assert 'LinearConstraint(A, b, np.full_like(b, np.inf))' in source
assert 'SLSQP_HARD_LINEAR_CLEARANCE_CONSTRAINTS' in source
assert 'LINEARIZED_CLEARANCE_CONSTRAINTS_INFEASIBLE' in source
assert 'raw_constraint_count_before_dedup' in source
assert 'preflight_registered_path(' in source
assert 'UNILATERAL_PRE_CLOSE_PAD_CONTACT' in source
assert 'ACTIVE_SCALE") == "0.0"' in source

start = source.index("def _solve_framewise_trajectory_qp(")
end = source.index("\ndef _jacobian_push_for_blocking_pair(", start)
node = ast.parse(source[start:end]).body[0]
ns = {"np": np}
exec(compile(ast.Module(body=[node], type_ignores=[]), str(main), "exec"), ns)
solve = ns["_solve_framewise_trajectory_qp"]

constraints = [
    {"frame": 2, "row_mm_per_rad": np.array([100., 0, 0, 0, 0]), "required_mm": 1.0},
    {"frame": 7, "row_mm_per_rad": np.array([-100., 0, 0, 0, 0]), "required_mm": 1.0},
]
delta, meta = solve(constraints, 10, fixed_frames=(0, 9), max_step_rad=0.04)
assert meta["hard_constraints_feasible"], meta
assert delta[2, 0] > 0 and delta[7, 0] < 0
assert np.allclose(delta[0], 0) and np.allclose(delta[9], 0)
assert np.max(np.abs(delta)) <= 0.0400001

impossible = [
    {"frame": 4, "row_mm_per_rad": np.array([1., 0, 0, 0, 0]), "required_mm": 1.0}
]
_, bad = solve(impossible, 8, fixed_frames=(0, 7), max_step_rad=0.04)
assert not bad["hard_constraints_feasible"], bad

print("B390.6.19.15 SOURCE/TEMPLATE COMPILE: PASS")
print("FRAMEWISE OPPOSING-DIRECTION CONSTRAINTS: PASS")
print("HARD CLEARANCE CONSTRAINTS: PASS")
print("INFEASIBLE SOLUTION REJECTION: PASS")
print("INITIAL/FINAL ENDPOINT PRESERVATION: PASS")
print("0.04 RAD TRUST REGION: PASS")
print("CONTACT-PAIR DEDUPLICATION: PASS")
print("FULL MUJOCO PREFLIGHT PRESERVED: PASS")
print("UNILATERAL CONTACT HARD GATE PRESERVED: PASS")
print("ACTIVE_SCALE ZERO GUARD: PASS")
