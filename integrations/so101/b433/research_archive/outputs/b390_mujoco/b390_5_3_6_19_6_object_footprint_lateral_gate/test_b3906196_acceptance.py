#!/usr/bin/env python3
from pathlib import Path
import ast
import numpy as np

root=Path(__file__).parent
main_path=root/"B3906196_object_footprint_lateral_gate.py"
template_path=root/"B390_5_3_6_19_6_generated_replay_template.py"
main=main_path.read_text(encoding="utf-8")
template=template_path.read_text(encoding="utf-8")
tree=ast.parse(main); ast.parse(template)
compile(main,str(main_path),"exec")
compile(template,str(template_path),"exec")

# Execute the exact geometry evaluator against a synthetic elongated object.
node=next(n for n in tree.body if isinstance(n,ast.FunctionDef)
          and n.name=="evaluate_pad_layout")
ns={"np":np,"CONTACT_SIDE_ACCEPT_MM":10.0}
exec(compile(ast.Module(body=[node],type_ignores=[]),"<layout_test>","exec"),ns)
evaluate=ns["evaluate_pad_layout"]
R=np.eye(3)
half=np.array([0.010,0.060,0.005])
fixed=np.array([-0.015,0.0516,0.0])
moving=np.array([0.015,0.0516,0.0])
inside=evaluate(fixed,moving,np.zeros(3),R,half,0.004,0.004)
assert inside["straddle_valid"]
assert inside["jaw_axis_alignment"] > 0.99
assert abs(inside["lateral_center_error_mm"]-51.6)<1e-6
assert abs(inside["lateral_usable_radius_mm"]-56.0)<1e-6
assert inside["lateral_footprint_valid"]
outside=evaluate(np.array([-0.015,0.057,0.0]),
                 np.array([0.015,0.057,0.0]),
                 np.zeros(3),R,half,0.004,0.004)
assert not outside["lateral_footprint_valid"]

# The optimizer penalizes only footprint overflow, not valid off-center placement.
assert 'float(g["lateral_center_error_mm"])' in main
assert 'float(g["lateral_usable_radius_mm"])' in main
assert 'and bool(g["lateral_footprint_valid"])' in main
assert 'lateral - lateral_usable' in main
assert 'lateral - CONTACT_LATERAL_ACCEPT_MM' not in main

# Candidate output reports actual footprint envelope for auditability.
assert '"lateral_support_radius_mm": float(meta["lateral_support_radius_mm"])' in main
assert '"lateral_usable_radius_mm": float(meta["lateral_usable_radius_mm"])' in main
assert '"lateral_footprint_valid": bool(meta["lateral_footprint_valid"])' in main

# Preserve all other hard acceptance/safety conditions.
assert 'bool(best["meta"].get("contact_geometry_feasible", False))' in main
assert 'best["meta"]["endpoint_collision_check"]["collision_free"]' in main
assert 'ACTIVE_SCALE") == "0.0"' in main
assert "reference_episode_act_passthrough" in template
assert "substep_contact_trace" in template

print("B390.6.19.6 SOURCE COMPILE: PASS")
print("ELONGATED-OBJECT VALID OFF-CENTER CONTACT: PASS")
print("OUTSIDE-FOOTPRINT CONTACT REJECTED: PASS")
print("LATERAL FOOTPRINT GEOMETRY GATE: PASS")
print("NO FIXED 6MM CENTERLINE GATE: PASS")
print("BILATERAL CONTACT HARD GATE: PASS")
print("ENDPOINT COLLISION HARD GATE: PASS")
print("EP37 REFERENCE TEMPLATE PRESERVED: PASS")
print("ACTIVE_SCALE ZERO GUARD: PASS")
