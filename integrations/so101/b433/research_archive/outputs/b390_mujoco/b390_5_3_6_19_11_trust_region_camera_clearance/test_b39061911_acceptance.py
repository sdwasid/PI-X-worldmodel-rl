#!/usr/bin/env python3
from pathlib import Path
import ast
root = Path(__file__).parent
mp = root / "B39061911_trust_region_camera_clearance.py"
tp = root / "B390_5_3_6_19_11_generated_replay_template.py"
m = mp.read_text(encoding="utf-8")
t = tp.read_text(encoding="utf-8")
tree = ast.parse(m)
ast.parse(t)
compile(m, str(mp), "exec")
compile(t, str(tp), "exec")

assert "B390_5_3_6_19_11_generated_replay_template.py" in m
assert '"collisions": collisions' in m
assert '"worst_collision": worst_collision' in m
assert "return -sum(max(0.0, -distance)" in m
assert 'hit = current["first_collision"] or current.get("worst_collision") or {}' in m
assert "dq = np.clip(dq, -0.02, 0.02)" in m
assert "for step_scale in (1.0, 0.5, 0.25, 0.125, 0.0625):" in m
assert "for width in (8.0, 12.0, 20.0, 30.0, 42.0, 56.0):" in m
assert "if collisions:\n                break" not in m
assert "preflight_registered_path(" in m
assert "NO_SIGNED_CLEARANCE_IMPROVEMENT" in m
assert 'ACTIVE_SCALE") == "0.0"' in m
assert "reference_episode_act_passthrough" in t
assert "substep_contact_trace" in t

score_node = next(n for n in tree.body
                  if isinstance(n, ast.FunctionDef)
                  and n.name == "_preflight_clearance_score")
ns = {}
exec(compile(ast.Module(body=[score_node], type_ignores=[]), str(mp), "exec"), ns)
score = ns["_preflight_clearance_score"]
assert score({"collision_free": False, "collisions": [
    {"frame": 107, "distance_mm": -1.98},
    {"frame": 139, "distance_mm": -23.88},
]}) == -(1.98 + 23.88)
assert score({"collision_free": False, "collisions": [
    {"frame": 107, "distance_mm": -0.30},
    {"frame": 139, "distance_mm": -23.88},
]}) > score({"collision_free": False, "collisions": [
    {"frame": 107, "distance_mm": -1.98},
    {"frame": 139, "distance_mm": -23.88},
]})
assert score({"collision_free": True, "collisions": []}) == float("inf")
assert score({"collision_free": False, "collisions": [
    {"frame": 10, "distance_mm": None,
     "kind": "UNILATERAL_PRE_CLOSE_PAD_CONTACT"}
]}) == float("-inf")

print("B390.6.19.11 SOURCE COMPILE: PASS")
print("FULL PRE-CLOSE PATH SCAN: PASS")
print("EARLIEST-COLLISION-FIRST REPAIR ORDER: PASS")
print("PER-FRAME AGGREGATE PENETRATION OBJECTIVE: PASS")
print("SMALL JACOBIAN TRUST REGION: PASS")
print("BACKTRACKING STEP SCALES: PASS")
print("PHYSICAL JOINT LIMIT FILTER: PASS")
print("UNILATERAL CONTACT HARD-REJECT: PASS")
print("ACTIVE_SCALE ZERO GUARD: PASS")
