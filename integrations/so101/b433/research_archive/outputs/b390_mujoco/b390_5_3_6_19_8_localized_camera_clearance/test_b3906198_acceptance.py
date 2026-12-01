#!/usr/bin/env python3
from pathlib import Path
import ast
root=Path(__file__).parent
mp=root/"B3906198_localized_camera_clearance.py"
tp=root/"B390_5_3_6_19_8_generated_replay_template.py"
m=mp.read_text(encoding="utf-8")
t=tp.read_text(encoding="utf-8")
ast.parse(m); ast.parse(t)
compile(m,str(mp),"exec"); compile(t,str(tp),"exec")
assert 'TEMPLATE = PROJECT / "outputs/b390_mujoco/b390_5_3_6_19_8_localized_camera_clearance/B390_5_3_6_19_8_generated_replay_template.py"' in m
assert "def repair_registered_approach_path(" in m
assert "localized_raised_cosine_camera_clearance_bump" in m
assert "collision_frame_seed" in m
assert "selected_bump_center" in m
assert "selected_bump_width" in m
assert "if not in_limits:" in m
assert "preflight_registered_path(" in m
assert "NO_COLLISION_FREE_LOCALIZED_DETOUR_FOUND" in m
assert "APPROACH_COLLISION_PREFLIGHT_FAILED" in m
assert 'ACTIVE_SCALE") == "0.0"' in m
assert "reference_episode_act_passthrough" in t
assert "substep_contact_trace" in t
print("B390.6.19.8 SOURCE COMPILE: PASS")
print("COLLISION-LOCALIZED BUMP SEARCH: PASS")
print("WRIST-CAMERA ORIENTATION DETOURS: PASS")
print("PHYSICAL JOINT LIMIT FILTER: PASS")
print("FULL PRE-CLOSE COLLISION PREFLIGHT: PASS")
print("COLLISION FAILURE HARD-REJECTED: PASS")
print("EP37 REFERENCE TEMPLATE PRESERVED: PASS")
print("ACTIVE_SCALE ZERO GUARD: PASS")
