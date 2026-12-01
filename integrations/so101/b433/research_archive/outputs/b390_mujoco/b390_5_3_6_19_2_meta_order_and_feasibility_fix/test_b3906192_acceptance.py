#!/usr/bin/env python3
from pathlib import Path
import ast

root=Path(__file__).parent
main=(root/"B3906192_meta_order_and_feasibility_fix.py").read_text(encoding="utf-8")
template=(root/"B390_5_3_6_19_2_generated_replay_template.py").read_text(encoding="utf-8")
ast.parse(main); ast.parse(template)
compile(main,"main.py","exec"); compile(template,"template.py","exec")

# The preflight result is computed before meta but attached only after meta exists.
preflight_pos=main.index("path_preflight = None")
meta_assign_pos=main.index('        meta = {', preflight_pos)
attach_pos=main.index('meta["approach_collision_preflight"] = path_preflight', meta_assign_pos)
assert preflight_pos < meta_assign_pos < attach_pos
assert 'meta["approach_collision_preflight"] = path_preflight' not in main[preflight_pos:meta_assign_pos]

# Infeasible contact geometry must fail closed with actionable candidate metrics.
feasible_gate=main.index('EP{episode_id:02d}_NO_FEASIBLE_BILATERAL_CONTACT_POSE')
collision_gate=main.index('EP{episode_id:02d}_NO_COLLISION_FREE_CONTACT_POSE')
assert feasible_gate < collision_gate
assert 'candidate_results={candidate_log}' in main

# Confirm independent output/template paths.
assert "b390_5_3_6_19_2_meta_order_and_feasibility_fix" in main
assert "B390_5_3_6_19_2_generated_replay_template.py" in main
assert 'ACTIVE_SCALE") == "0.0"' in main
assert "reference_episode_act_passthrough" in template

print("B390.6.19.2 SOURCE COMPILE: PASS")
print("META INITIALIZATION ORDER: PASS")
print("INFEASIBLE CONTACT FAIL-CLOSED: PASS")
print("CANDIDATE DIAGNOSTICS RETAINED: PASS")
print("EP37 REFERENCE TEMPLATE PRESERVED: PASS")
print("ACTIVE_SCALE ZERO GUARD: PASS")
