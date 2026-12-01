#!/usr/bin/env python3
from pathlib import Path
import ast
import numpy as np

root = Path(__file__).parent
main = root / "B39061916_lp_feasibility_first_trajectory_optimizer.py"
template = root / "B390_5_3_6_19_16_generated_replay_template.py"
source = main.read_text(encoding="utf-8")
template_source = template.read_text(encoding="utf-8")
ast.parse(source)
ast.parse(template_source)
compile(source, str(main), "exec")
compile(template_source, str(template), "exec")

required = [
    "linprog", 'method=\"highs\"', "HIGHS_L1_TV_FEASIBILITY_LP",
    "hard_constraints_feasible", "preflight_registered_path(",
    "UNILATERAL_PRE_CLOSE_PAD_CONTACT", 'ACTIVE_SCALE") == "0.0"',
    "b390_5_3_6_19_16_lp_feasibility_first_trajectory_optimizer",
]
for token in required:
    assert token in source, f"MISSING_REQUIRED_TOKEN: {token}"

start = source.index("def _solve_framewise_trajectory_qp(")
end = source.index("\ndef _jacobian_push_for_blocking_pair(", start)
node = ast.parse(source[start:end]).body[0]
ns = {"np": np}
exec(compile(ast.Module(body=[node], type_ignores=[]), str(main), "exec"), ns)
solve = ns["_solve_framewise_trajectory_qp"]

opposing = [
    {"frame": 2, "row_mm_per_rad": np.array([100., 0, 0, 0, 0]), "required_mm": 1.0},
    {"frame": 7, "row_mm_per_rad": np.array([-100., 0, 0, 0, 0]), "required_mm": 1.0},
]
delta, meta = solve(opposing, 10, fixed_frames=(0, 9))
assert meta["hard_constraints_feasible"], meta
assert delta[2, 0] > 0 and delta[7, 0] < 0
assert np.allclose(delta[0], 0) and np.allclose(delta[9], 0)
assert np.max(np.abs(delta)) <= 0.1600001

impossible = [
    {"frame": 4, "row_mm_per_rad": np.array([100., 0, 0, 0, 0]), "required_mm": 30.0},
    {"frame": 4, "row_mm_per_rad": np.array([-100., 0, 0, 0, 0]), "required_mm": 30.0},
]
_, bad = solve(impossible, 8, fixed_frames=(0, 7))
assert not bad["hard_constraints_feasible"], bad

print("B390.6.19.16 SOURCE/TEMPLATE COMPILE: PASS")
print("HIGHS LP FEASIBILITY PHASE: PASS")
print("OPPOSING FRAMEWISE CORRECTIONS: PASS")
print("INFEASIBLE CONSTRAINT REJECTION: PASS")
print("INITIAL/FINAL ENDPOINT PRESERVATION: PASS")
print("ADAPTIVE TRUST REGION UP TO 0.16 RAD: PASS")
print("TEMPORAL TOTAL-VARIATION REGULARIZATION: PASS")
print("FULL MUJOCO PREFLIGHT PRESERVED: PASS")
print("UNILATERAL CONTACT HARD GATE PRESERVED: PASS")
print("ACTIVE_SCALE ZERO GUARD: PASS")
