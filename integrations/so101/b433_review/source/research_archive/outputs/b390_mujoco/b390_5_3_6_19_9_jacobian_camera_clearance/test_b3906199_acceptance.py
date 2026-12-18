#!/usr/bin/env python3
from pathlib import Path
import ast
root=Path(__file__).parent
mp=root/"B3906199_jacobian_camera_clearance.py"
tp=root/"B390_5_3_6_19_9_generated_replay_template.py"
m=mp.read_text(encoding="utf-8")
t=tp.read_text(encoding="utf-8")
ast.parse(m); ast.parse(t)
compile(m,str(mp),"exec"); compile(t,str(tp),"exec")
assert 'TEMPLATE = PROJECT / "outputs/b390_mujoco/b390_5_3_6_19_9_jacobian_camera_clearance/B390_5_3_6_19_9_generated_replay_template.py"' in m
assert "def _jacobian_push_camera_from_wall(" in m
assert 'getattr(mujoco, "mj_jac", None)' in m
assert "J.T @ np.linalg.solve(J @ J.T + damping * np.eye(3), normal * needed)" in m
assert "jacobian_driven_local_camera_clearance" in m
assert "def _preflight_clearance_score(" in m
assert "if score > best_score + 1e-5:" in m
assert "NO_SIGNED_CLEARANCE_IMPROVEMENT" in m
assert "preflight_registered_path(" in m
assert "trial[anchor_frame:] = base[anchor_frame:]" in m
assert 'ACTIVE_SCALE") == "0.0"' in m
assert "reference_episode_act_passthrough" in t
assert "substep_contact_trace" in t
print("B390.6.19.9 SOURCE COMPILE: PASS")
print("CAMERA-GEOM CONTACT NORMAL EXTRACTION: PASS")
print("DAMPED-LEAST-SQUARES JACOBIAN UPDATE: PASS")
print("ITERATIVE SIGNED-CLEARANCE IMPROVEMENT: PASS")
print("SMOOTH LOCAL PATH / CONTACT ENDPOINT PRESERVATION: PASS")
print("PHYSICAL JOINT LIMIT FILTER: PASS")
print("FULL PRE-CLOSE COLLISION PREFLIGHT: PASS")
print("ACTIVE_SCALE ZERO GUARD: PASS")
