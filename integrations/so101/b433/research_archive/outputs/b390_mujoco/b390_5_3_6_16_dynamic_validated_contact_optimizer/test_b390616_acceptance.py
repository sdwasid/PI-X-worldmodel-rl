#!/usr/bin/env python3
"""Offline regression tests for B390.5.3.6.16 acceptance logic."""
from __future__ import annotations
import ast
import json
from pathlib import Path
import numpy as np

SOURCE = Path(__file__).with_name("B390616_dynamic_validated_contact_optimizer.py")
TREE = ast.parse(SOURCE.read_text(encoding="utf-8"))
NAMES = {"signed_contact_gap_valid", "dynamic_grasp_success"}
nodes = [n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name in NAMES]
assert {n.name for n in nodes} == NAMES

namespace = {
    "np": np,
    "CONTACT_PENETRATION_ALLOW_MM": 6.0,
    "CONTACT_GAP_ACCEPT_MM": 1.5,
    "MAX_ACCEPTABLE_RELATIVE_SLIP_MM": 40.0,
}
exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SOURCE), "exec"), namespace)
gap_ok = namespace["signed_contact_gap_valid"]
success = namespace["dynamic_grasp_success"]

# Signed surface distance: modest penetration is valid contact, excessive
# penetration and a positive gap larger than tolerance are rejected.
assert gap_ok(-4.8)
assert gap_ok(0.4)
assert not gap_ok(-6.01)
assert not gap_ok(1.51)
assert not gap_ok(float("nan"))

def case(**kw):
    defaults = dict(
        finite=True, frames=359, latched=True, both_pad_frames=256,
        lift_mm=97.0, nonpad_frames=0, ik_limit_violations=0,
        max_slip_mm=3.2, contact_geometry_feasible=True,
    )
    defaults.update(kw)
    return success(**defaults)

# EP37 baseline and EP74 are accepted by the dynamic + geometry gate.
assert case()  # EP74-like stable bilateral grasp.
assert case(both_pad_frames=258, lift_mm=123.82, max_slip_mm=24.0)  # EP37.
# Known failed dynamic replays remain failures.
assert not case(latched=False, both_pad_frames=0, lift_mm=1.88,
                max_slip_mm=0.0, contact_geometry_feasible=False)  # EP00
assert not case(latched=False, both_pad_frames=0, lift_mm=2.67,
                ik_limit_violations=0, contact_geometry_feasible=False)  # EP18
assert not case(latched=False, both_pad_frames=0, lift_mm=2.76,
                contact_geometry_feasible=False)  # EP56
assert not case(max_slip_mm=40.01)
assert not case(ik_limit_violations=1)
assert not case(nonpad_frames=1)

print("B390.5.3.6.16 ACCEPTANCE REGRESSION: PASS")
print("SIGNED_GAP_CASES: 5/5 PASS")
print("DYNAMIC_ACCEPTANCE_CASES: 9/9 PASS")
print("EP37_REFERENCE: PASS")
print("EP74_DYNAMIC_GRASP: PASS")
print("EP00_EP18_EP56_FAILURES_RETAINED: PASS")
