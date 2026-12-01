#!/usr/bin/env python3
from pathlib import Path
import ast

ROOT = Path(__file__).parent
MAIN = ROOT / "B390619_collision_aware_approach.py"
TEMPLATE = ROOT / "B390_5_3_6_19_generated_replay_template.py"

src = MAIN.read_text(encoding="utf-8")
template = TEMPLATE.read_text(encoding="utf-8")
ast.parse(src)
ast.parse(template)
compile(src, str(MAIN), "exec")
compile(template, str(TEMPLATE), "exec")

# Extract the pure collision classifier without importing MuJoCo.
tree = ast.parse(src)
fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
          and n.name == "collision_pair_kind")
ns = {
    "COLLISION_BIN_PREFIX": "b386_visual_bin2_",
    "COLLISION_ALLOWED_OBJECT_CONTACTS": {
        "fixed_jaw_sph_tip3", "moving_jaw_sph_tip3", "b386_table"
    },
}
exec(compile(ast.Module(body=[fn], type_ignores=[]), "<collision_classifier>", "exec"), ns)
classify = ns["collision_pair_kind"]

cases = [
    (("camera_box1", "b386_object_geom"), "NONPAD_OBJECT_CONTACT"),
    (("b386_object_geom", "b386_visual_bin2_near"), "BIN_WALL"),
    (("camera_box2", "b386_visual_bin2_left"), "BIN_WALL"),
    (("b386_visual_bin2_right", "b386_object_geom"), "BIN_WALL"),
    (("fixed_jaw_sph_tip3", "b386_object_geom"), None),
    (("moving_jaw_sph_tip3", "b386_object_geom"), None),
    (("b386_table", "b386_object_geom"), None),
]
for pair, expected in cases:
    got = classify(*pair)
    assert got == expected, (pair, got, expected)

assert 'if ep != REFERENCE_EPISODE:' in src
assert 'preflight_registered_path(' in src
assert 'EP{ep:02d}_APPROACH_COLLISION_PREFLIGHT_FAILED' in src
assert 'NO_COLLISION_FREE_CONTACT_POSE' in src
assert 'ACTIVE_SCALE") == "0.0"' in src
assert 'reference_episode_act_passthrough' in template
assert 'substep_contact_trace' in template
assert 'object_substep_max_speed_m_s' in template

# Check EP37 is excluded from the new path preflight block.
block = src.split("path_preflight = None", 1)[1].split("raw_target_range_exceedances", 1)[0]
assert 'if ep != REFERENCE_EPISODE:' in block

print("B390.6.19 SOURCE COMPILE: PASS")
print("COLLISION CLASSIFIER: 7/7 PASS")
print("BIN WALL COLLISION GUARD: PASS")
print("NONPAD OBJECT COLLISION GUARD: PASS")
print("PAD/TABLE CONTACT ALLOWLIST: PASS")
print("EP37 REFERENCE EXEMPTION: PASS")
print("ACTIVE_SCALE ZERO GUARD: PASS")
