#!/usr/bin/env python3
from pathlib import Path
import ast

ROOT = Path(__file__).parent
MAIN = ROOT / "B3906191_stage_aware_endpoint_policy.py"
TEMPLATE = ROOT / "B390_5_3_6_19_generated_replay_template.py"
src = MAIN.read_text(encoding="utf-8")
template = TEMPLATE.read_text(encoding="utf-8")
ast.parse(src); ast.parse(template)
compile(src, str(MAIN), "exec")
compile(template, str(TEMPLATE), "exec")

tree = ast.parse(src)
fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
          and n.name == "endpoint_contact_is_blocking")
ns = {"COLLISION_BIN_PREFIX": "b386_visual_bin2_"}
exec(compile(ast.Module(body=[fn], type_ignores=[]), "<endpoint_policy>", "exec"), ns)
block = ns["endpoint_contact_is_blocking"]
assert block("camera_box1", "b386_visual_bin2_near") is True
assert block("b386_visual_bin2_right", "b386_object_geom") is True
assert block("moving_jaw_sph_tip1", "b386_object_geom") is False
assert block("geom_53", "b386_object_geom") is False
assert block("fixed_jaw_sph_tip3", "b386_object_geom") is False
assert block("moving_jaw_sph_tip3", "b386_object_geom") is False

report_start = src.index("def collision_report_at_q(")
report_end = src.index("def preflight_registered_path(", report_start)
report = src[report_start:report_end]
assert '"object_contact_advisories": object_contact_pairs' in report
assert '"collision_policy": "BIN_WALL_BLOCKING_OBJECT_CONTACT_ADVISORY_AT_CLOSED_ENDPOINT"' in report

preflight_start = src.index("def preflight_registered_path(")
preflight_end = src.index("def search_contact_anchor(", preflight_start)
preflight = src[preflight_start:preflight_end]
assert "kind = collision_pair_kind(n1, n2)" in preflight
assert "UNILATERAL_PRE_CLOSE_PAD_CONTACT" in preflight

assert "B390_5_3_6_19_generated_replay_template.py" in src
assert "b390_5_3_6_19_1_stage_aware_endpoint_policy" in src
assert 'ACTIVE_SCALE") == "0.0"' in src

print("B390.6.19.1 SOURCE COMPILE: PASS")
print("ENDPOINT BIN-WALL BLOCKING POLICY: 2/2 PASS")
print("INTENDED GRIPPER-OBJECT ENDPOINT CONTACT: 4/4 PASS")
print("PRE-CLOSE STRICT COLLISION GATE PRESERVED: PASS")
print("EP37 REFERENCE PATH PRESERVED: PASS")
print("ACTIVE_SCALE ZERO GUARD: PASS")
