#!/usr/bin/env python3
from pathlib import Path
import ast
root = Path(__file__).parent
mp = root / "B39061910_full_path_clearance_scoring.py"
tp = root / "B390_5_3_6_19_10_generated_replay_template.py"
m = mp.read_text(encoding="utf-8")
t = tp.read_text(encoding="utf-8")
ast.parse(m); ast.parse(t)
compile(m, str(mp), "exec"); compile(t, str(tp), "exec")
assert "B390_5_3_6_19_10_generated_replay_template.py" in m
assert '"collisions": collisions' in m
assert '"worst_collision": worst_collision' in m
assert '"minimum_signed_clearance_mm"' in m
assert "def _preflight_clearance_score(result):" in m
assert "return min(distances)" in m
assert 'hit = current.get("worst_collision") or current["first_collision"] or {}' in m
assert "if collisions:\n                break" not in m
assert "preflight_registered_path(" in m
assert "NO_SIGNED_CLEARANCE_IMPROVEMENT" in m
assert 'ACTIVE_SCALE") == "0.0"' in m
assert "reference_episode_act_passthrough" in t
assert "substep_contact_trace" in t
tree = ast.parse(m)
score_node = next(n for n in tree.body
                  if isinstance(n, ast.FunctionDef)
                  and n.name == "_preflight_clearance_score")
ns = {}
exec(compile(ast.Module(body=[score_node], type_ignores=[]), str(mp), "exec"), ns)
score = ns["_preflight_clearance_score"]
assert score({"collision_free": False, "collisions": [
    {"distance_mm": -0.30}, {"distance_mm": -1.98}, {"distance_mm": -0.70}
]}) == -1.98
assert score({"collision_free": False, "collisions": [
    {"distance_mm": -0.30}, {"distance_mm": -0.10}
]}) == -0.30
assert score({"collision_free": True, "collisions": []}) == float("inf")
assert score({"collision_free": False, "collisions": [
    {"distance_mm": None, "kind": "UNILATERAL_PRE_CLOSE_PAD_CONTACT"}
]}) == float("-inf")
print("B390.6.19.10 SOURCE COMPILE: PASS")
print("FULL PRE-CLOSE PATH SCAN: PASS")
print("ALL BLOCKING CONTACTS RETAINED: PASS")
print("WORST SIGNED CLEARANCE SCORING: PASS")
print("WORST-PENETRATION JACOBIAN TARGET: PASS")
print("UNILATERAL CONTACT HARD-REJECT: PASS")
print("TEMPLATE PATH: PASS")
print("ACTIVE_SCALE ZERO GUARD: PASS")
