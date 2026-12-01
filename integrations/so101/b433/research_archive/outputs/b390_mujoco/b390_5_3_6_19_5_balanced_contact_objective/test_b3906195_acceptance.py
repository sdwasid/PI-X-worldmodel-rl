#!/usr/bin/env python3
from pathlib import Path
import ast
import numpy as np

root=Path(__file__).parent
main_path=root/"B3906195_balanced_contact_objective.py"
template_path=root/"B390_5_3_6_19_5_generated_replay_template.py"
main=main_path.read_text(encoding="utf-8")
template=template_path.read_text(encoding="utf-8")
ast.parse(main); ast.parse(template)
compile(main,str(main_path),"exec")
compile(template,str(template_path),"exec")

# Validate that optimizer now gives jaw-axis alignment substantially more weight.
assert '1.0 - g["jaw_axis_alignment"]) * 100.0' in main
assert '1.50 * fixed_gap' in main and '1.50 * moving_gap' in main
assert '1.25 * side_fixed' in main and '1.25 * side_moving' in main
assert '0.35 * lateral' in main
assert '5.0 * wrong_side' in main
assert "smooth_asinh_no_flat_clip" in main

# Extract the exact rank function and test that better bilateral geometry wins
# over a smaller lateral error when neither candidate is feasible.
tree=ast.parse(main)
rank_node=next(n for n in tree.body if isinstance(n,ast.FunctionDef)
               and n.name=="contact_candidate_rank")
ns={"CONTACT_GAP_ACCEPT_MM":1.5,"CONTACT_SIDE_ACCEPT_MM":10.0,
    "CONTACT_AXIS_ALIGNMENT_MIN":0.80,"CONTACT_LATERAL_ACCEPT_MM":6.0}
exec(compile(ast.Module(body=[rank_node],type_ignores=[]),
             "<rank_test>","exec"),ns)
rank=ns["contact_candidate_rank"]
collision={"collision_count":0}
def meta(gf,gm,lat,axis,straddle,feasible,sidef=0,sidem=0,score=10,delta=0.2):
    return {"fixed_pad_gap_mm":gf,"moving_pad_gap_mm":gm,
      "fixed_side_error_mm":sidef,"moving_side_error_mm":sidem,
      "lateral_center_error_mm":lat,"jaw_axis_alignment":axis,
      "straddle_valid":straddle,"contact_geometry_feasible":feasible,
      "geometry_objective_score":score,"joint_delta_norm_rad":delta}
# Candidate A mimics 19.4 selected EP00: close lateral, poor axis and gaps.
a=meta(-15.87,6.34,6.42,0.692,False,False,score=176)
# Candidate B: slightly worse lateral, but opposing geometry/axis/gaps are much better.
b=meta(-2.0,1.0,8.0,0.93,True,False,score=80)
assert rank(b,collision,143,146) < rank(a,collision,143,146)

# A fully feasible candidate must rank before every infeasible one.
good=meta(-1.0,0.5,2.0,0.98,True,True)
assert rank(good,collision,146,146) < rank(b,collision,143,146)

# Preserve safety hard gates and zero-active guard.
assert 'bool(best["meta"].get("contact_geometry_feasible", False))' in main
assert 'best["meta"]["endpoint_collision_check"]["collision_free"]' in main
assert 'ACTIVE_SCALE") == "0.0"' in main
assert "reference_episode_act_passthrough" in template
assert "substep_contact_trace" in template

print("B390.6.19.5 SOURCE COMPILE: PASS")
print("AXIS ALIGNMENT PRIORITY: PASS")
print("BILATERAL GAP/SIDE WEIGHTING: PASS")
print("CANDIDATE RANKING GEOMETRY-FIRST: PASS")
print("FEASIBLE CANDIDATE PRIORITY: PASS")
print("ENDPOINT COLLISION HARD GATE: PASS")
print("EP37 REFERENCE TEMPLATE PRESERVED: PASS")
print("ACTIVE_SCALE ZERO GUARD: PASS")
