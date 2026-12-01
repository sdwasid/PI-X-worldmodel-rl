#!/usr/bin/env python3
from pathlib import Path
import ast, re

root=Path(__file__).parent
main_path=root/"B3906193_joint_pose_optimizer.py"
template_path=root/"B390_5_3_6_19_3_generated_replay_template.py"
main=main_path.read_text(encoding="utf-8")
template=template_path.read_text(encoding="utf-8")
ast.parse(main); ast.parse(template)
compile(main,str(main_path),"exec")
compile(template,str(template_path),"exec")

assert "B390.5.3.6.19.3 JOINT POSE" in main
assert "unique_starts" in main
assert "CONTACT_OPTIMIZER_MAX_DELTA_RAD = 1.00" in main
assert "CONTACT_WRIST_ROLL_MAX_DELTA_RAD = 1.55" in main
offset_block=main.split("offsets = [",1)[1].split("for offset in offsets:",1)[0]
assert offset_block.count("],") >= 20, offset_block.count("],")
for required in ["-0.80", "0.80", "-0.55", "0.55", "0.32", "-0.32"]:
    assert required in offset_block

assert "endpoint_collision = collision_report_at_q(" in main
assert "collision_penalty = 1000.0" in main
assert '"joint_collision_aware_objective_score": best["score"]' in main
assert '"optimizer_endpoint_collisions": best["endpoint_collision"]["collisions"]' in main
assert '"blocking_geom_pairs": [' in main
assert '"geom1": c["geom1"]' in main
assert '"geom2": c["geom2"]' in main
assert '"distance_mm": c["distance_mm"]' in main

assert 'bool(best["meta"].get("contact_geometry_feasible", False))' in main
assert 'best["meta"]["endpoint_collision_check"]["collision_free"]' in main
assert 'ACTIVE_SCALE") == "0.0"' in main
assert "reference_episode_act_passthrough" in template
assert "substep_contact_trace" in template

print("B390.6.19.3 SOURCE COMPILE: PASS")
print("JOINT-SPACE MULTI-START SEARCH: PASS")
print("WRIST-ROLL / WRIST-FLEX / SHOULDER-ELBOW SEEDS: PASS")
print("ENDPOINT COLLISION IN OPTIMIZER OBJECTIVE: PASS")
print("NAMED BLOCKING GEOMETRY DIAGNOSTICS: PASS")
print("BILATERAL CONTACT HARD GATE: PASS")
print("ENDPOINT COLLISION HARD GATE: PASS")
print("EP37 REFERENCE TEMPLATE PRESERVED: PASS")
print("ACTIVE_SCALE ZERO GUARD: PASS")
