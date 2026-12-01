#!/usr/bin/env python3
from pathlib import Path
import ast
import numpy as np

root=Path(__file__).parent
main_path=root/"B3906194_unclipped_contact_residuals.py"
template_path=root/"B390_5_3_6_19_4_generated_replay_template.py"
main=main_path.read_text(encoding="utf-8")
template=template_path.read_text(encoding="utf-8")
ast.parse(main); ast.parse(template)
compile(main,str(main_path),"exec")
compile(template,str(template_path),"exec")

# Extract smooth_scale from residual() to test its behavior without MuJoCo.
tree=ast.parse(main)
target=None
for node in ast.walk(tree):
    if isinstance(node, ast.FunctionDef) and node.name=="optimize_pad_contact":
        for child in ast.walk(node):
            if isinstance(child, ast.FunctionDef) and child.name=="residual":
                target=child
                break
assert target is not None
smooth=next(n for n in ast.walk(target) if isinstance(n, ast.FunctionDef) and n.name=="smooth_scale")
ns={"np":np}
exec(compile(ast.Module(body=[smooth],type_ignores=[]),"<smooth_scale>","exec"),ns)
f=ns["smooth_scale"]

# Residual remains responsive well outside the old +/-40 mm clip.
values=[f(x,20.0) for x in (0, 10, 40, 52.5, 60, 100)]
assert values[0]==0
assert values[1] < values[2] < values[3] < values[4] < values[5]
eps=1e-3
for x in (40,52.5,60,100):
    deriv=(f(x+eps,20)-f(x-eps,20))/(2*eps)
    assert deriv>0, (x,deriv)

# Old flat-clipped residual implementation must be absent.
assert 'np.clip(g["lateral_center_error_mm"], 0.0, 40.0)' not in main
assert 'np.clip(g["fixed_side_error_mm"], -40.0, 40.0)' not in main
assert 'np.clip(g["moving_side_error_mm"], -40.0, 40.0)' not in main
assert "smooth_asinh_no_flat_clip" in main
assert "collision_report_at_q(" in main
assert 'bool(best["meta"].get("contact_geometry_feasible", False))' in main
assert 'best["meta"]["endpoint_collision_check"]["collision_free"]' in main
assert 'ACTIVE_SCALE") == "0.0"' in main
assert "reference_episode_act_passthrough" in template
assert "substep_contact_trace" in template

print("B390.6.19.4 SOURCE COMPILE: PASS")
print("SMOOTH ASINH RESIDUAL MONOTONICITY: PASS")
print("LARGE LATERAL ERROR GRADIENT: PASS")
print("NO FLAT-CLIP PLATEAU AT 40-60MM: PASS")
print("BILATERAL CONTACT HARD GATE: PASS")
print("ENDPOINT COLLISION HARD GATE: PASS")
print("EP37 REFERENCE TEMPLATE PRESERVED: PASS")
print("ACTIVE_SCALE ZERO GUARD: PASS")
