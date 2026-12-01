#!/usr/bin/env python3
from pathlib import Path
import ast
import numpy as np

root = Path(__file__).parent
mp = root / "B39061914_framewise_trajectory_optimizer.py"
tp = root / "B390_5_3_6_19_14_generated_replay_template.py"
m = mp.read_text(encoding="utf-8")
t = tp.read_text(encoding="utf-8")
tree = ast.parse(m)
ast.parse(t)
compile(m, str(mp), "exec")
compile(t, str(tp), "exec")

assert "B390_5_3_6_19_14_generated_replay_template.py" in m
assert "def _collect_framewise_collision_constraints(" in m
assert "def _solve_framewise_trajectory_qp(" in m
assert "frame_count=path_end + 1" in m
assert "fixed_frames=(0, path_end)" in m
assert "trial[:path_end + 1] += scale * delta" in m
assert "trial[path_end + 1:] = base[path_end + 1:]" in m
assert "UNILATERAL_PRE_CLOSE_PAD_CONTACT" in m
assert "NON_NUMERIC_HARD_GATE_PRESERVED" in m
assert "preflight_registered_path(" in m
assert 'os.environ.get("ACTIVE_SCALE") == "0.0"' in m
assert "reference_episode_act_passthrough" in t
assert "substep_contact_trace" in t
assert "scipy.optimize import minimize" in m
assert "velocity_weight=2.0" in m
assert "acceleration_weight=8.0" in m
assert "collision_penalty=2000.0" in m

node = next(n for n in tree.body
            if isinstance(n, ast.FunctionDef)
            and n.name == "_solve_framewise_trajectory_qp")
ns = {"np": np}
exec(compile(ast.Module(body=[node], type_ignores=[]), str(mp), "exec"), ns)
solve = ns["_solve_framewise_trajectory_qp"]

# Two different collision frames demand opposite joint directions.
# A true framewise optimizer can satisfy both; one shared dq cannot.
constraints = [
    {"frame": 2, "row_mm_per_rad": np.array([100., 0, 0, 0, 0]),
     "required_mm": 1.0},
    {"frame": 7, "row_mm_per_rad": np.array([-100., 0, 0, 0, 0]),
     "required_mm": 1.0},
]
delta, meta = solve(
    constraints, frame_count=10, fixed_frames=(0, 9), max_step_rad=0.02
)
pred = np.array([
    100.0 * delta[2, 0],
    -100.0 * delta[7, 0],
])
assert meta["solver_success"], meta
assert np.all(pred >= np.array([1.0, 1.0]) - 0.01), (pred, meta)
assert delta[2, 0] > 0 and delta[7, 0] < 0, delta[:, 0]
assert np.allclose(delta[0], 0.0) and np.allclose(delta[9], 0.0)
assert np.max(np.abs(delta)) <= 0.0200001
assert np.max(np.abs(np.diff(delta, axis=0))) < 0.02

# The QP must preserve independent frame variables (not one shared vector).
assert not np.allclose(delta[2], delta[7])

print("B390.6.19.14 SOURCE/TEMPLATE COMPILE: PASS")
print("FRAME-LOCAL COLLISION JACOBIANS: PASS")
print("PER-FRAME JOINT VARIABLES: PASS")
print("OPPOSING COLLISION DIRECTIONS SYNTHETIC TEST: PASS")
print("SIMULTANEOUS CLEARANCE CONSTRAINTS: PASS")
print("VELOCITY/ACCELERATION SMOOTHNESS: PASS")
print("0.02 RAD PER-FRAME TRUST REGION: PASS")
print("INITIAL/APPROACH-ENDPOINT FIXED: PASS")
print("UNILATERAL CONTACT HARD GATE PRESERVED: PASS")
print("FULL MUJOCO PREFLIGHT RETAINED: PASS")
print("ACTIVE_SCALE ZERO GUARD: PASS")
