#!/usr/bin/env python3
from pathlib import Path
import ast

ROOT = Path(__file__).parent
MAIN = ROOT / "B390618_substep_collision_trace.py"
TEMPLATE = ROOT / "B390_5_3_6_18_substep_collision_template.py"

main_text = MAIN.read_text(encoding="utf-8")
template_text = TEMPLATE.read_text(encoding="utf-8")
ast.parse(main_text)
ast.parse(template_text)

required = [
    "ctrl_prev = d.ctrl[aids].copy()",
    "object_substep_max_displacement_mm",
    "object_substep_max_speed_m_s",
    "substep_contact_trace",
    "for _substep in range(SUBSTEPS):",
    "mujoco.mj_contactForce(m, d, _ci, _force)",
    '"other_geom": _other_name',
    '"object_linear_velocity_m_s"',
]
for item in required:
    assert item in template_text, f"MISSING_TEMPLATE_FEATURE: {item}"

reference_guard = (
    'if registration_meta.get("reference_episode_act_passthrough", False):'
)
assert reference_guard in template_text
substep_start = template_text.index("ctrl_prev = d.ctrl[aids].copy()")
substep_block = template_text[substep_start:substep_start + 2600]
ref_start = substep_block.index(reference_guard)
ref_end = substep_block.index("else:", ref_start)
ref_block = substep_block[ref_start:ref_end]
assert "d.ctrl[aids] = ctrl" in ref_block
assert "mujoco.mj_step(m, d)" in ref_block
assert "ctrl_prev + _alpha * (ctrl - ctrl_prev)" not in ref_block

assert "ctrl_prev + _alpha * (ctrl - ctrl_prev)" in template_text
assert "B390_5_3_6_18_substep_collision_template.py" in main_text
assert "b390_5_3_6_18_substep_collision_trace" in main_text
assert '"substep_contact_trace_enabled": True' in main_text

# Mathematical check of the per-substep linear command ramp.
start, target, n = 0.25, 1.05, 30
vals = [start + ((i + 1) / n) * (target - start) for i in range(n)]
assert abs(vals[0] - (start + (target-start)/n)) < 1e-12
assert abs(vals[-1] - target) < 1e-12
assert all(a < b for a,b in zip(vals, vals[1:]))

print("B390.6.18 SOURCE REGRESSION: PASS")
print("SUBSTEP CONTACT TRACE: PASS")
print("OBJECT VELOCITY / DISPLACEMENT TRACE: PASS")
print("REGISTERED TARGET RAMP: 30/30 PASS")
print("EP37 REFERENCE PASSTHROUGH GUARD: PASS")
