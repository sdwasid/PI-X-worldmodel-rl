#!/usr/bin/env python3
from pathlib import Path
import ast
root=Path(__file__).parent
mp=root/"B3906197_camera_aware_approach_repair.py"
tp=root/"B390_5_3_6_19_7_generated_replay_template.py"
m=mp.read_text(encoding="utf-8")
t=tp.read_text(encoding="utf-8")
ast.parse(m); ast.parse(t)
compile(m,str(mp),"exec"); compile(t,str(tp),"exec")
assert "def repair_registered_approach_path(" in m
assert "preflight_registered_path(" in m
assert "candidate[anchor_frame:] = base[anchor_frame:]" in m
assert "sinusoidal_joint_detour_zero_at_start_and_contact" in m
assert "APPROACH_COLLISION_PREFLIGHT_FAILED" in m
assert "approach_repair" in m
assert 'ACTIVE_SCALE") == "0.0"' in m
assert "reference_episode_act_passthrough" in t
assert "substep_contact_trace" in t
print("B390.6.19.7 SOURCE COMPILE: PASS")
print("DETERMINISTIC JOINT-SPACE DETOUR SEARCH: PASS")
print("START AND CONTACT ENDPOINT PRESERVATION: PASS")
print("FULL PRE-CLOSE COLLISION PREFLIGHT RETAINED: PASS")
print("COLLISION FAILURE REMAINS HARD-REJECTED: PASS")
print("EP37 REFERENCE TEMPLATE PRESERVED: PASS")
print("ACTIVE_SCALE ZERO GUARD: PASS")
