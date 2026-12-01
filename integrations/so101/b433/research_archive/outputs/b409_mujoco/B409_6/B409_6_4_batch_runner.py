import os
import re
import sys
import json
import hashlib
import subprocess
from pathlib import Path

ROOT = Path.cwd()

SOURCE_DIR = (
    ROOT / "outputs/b390_mujoco/"
    "b390_5_3_pose_registration/_generated_sources"
)

SCENE = (
    ROOT / "outputs/b409_mujoco/B409_4/"
    "scene_b409_bin1_physical.xml"
)

OUT = ROOT / "outputs/b409_mujoco/B409_6/B409_6_4"

EPISODES = [0, 18, 37, 56, 74]

TIMESTEP = 0.0025
ITERATIONS = 10
SOLREF = 0.01

EXPECTED_HASH = (
    "36f7921358a162ed09f8e2ba03e8d175"
    "822224fa14993398ce3a0deaf92644aa"
)

assert os.environ.get("ACTIVE_SCALE", "0.0") == "0.0"
assert SCENE.is_file(), "B409_SCENE_MISSING"

actual_hash = hashlib.sha256(SCENE.read_bytes()).hexdigest()
assert actual_hash == EXPECTED_HASH, "SCENE_HASH_MISMATCH"

OUT.mkdir(parents=True, exist_ok=True)

print("========== B409.6.4 BATCH RUNNER ==========")
print("SCENE:", SCENE)
print("SCENE_HASH: PASS")
print("TIMESTEP:", TIMESTEP)
print("ITERATIONS:", ITERATIONS)
print("SOLREF:", SOLREF)
print("EPISODES:", EPISODES)
print("ACTIVE_SCALE: 0.0")

generated = []

for ep in EPISODES:

    src = SOURCE_DIR / f"EP{ep:02d}.py"
    assert src.is_file(), f"SOURCE_MISSING: {src}"

    code = src.read_text()

    # 1. Replace scene
    code, n = re.subn(
        r"^SCENE\s*=.*$",
        f'SCENE = Path("{SCENE}")',
        code,
        count=1,
        flags=re.M,
    )
    assert n == 1, f"SCENE_PATCH_FAILED: EP{ep}"

    # 2. Independent output directory
    episode_out = OUT / f"EP{ep:02d}"

    code, n = re.subn(
        r"^OUT\s*=\s*Path\(.*\)$",
        f'OUT = Path("{episode_out}")',
        code,
        count=1,
        flags=re.M,
    )
    assert n == 1, f"OUT_PATCH_FAILED: EP{ep}"

    # 3. Ensure correct episode selection
    code, n = re.subn(
        r"^indices\s*=\s*np\.flatnonzero\(eps\s*==\s*\d+\)",
        f"indices = np.flatnonzero(eps == {ep})",
        code,
        count=1,
        flags=re.M,
    )
    assert n == 1, f"EPISODE_PATCH_FAILED: EP{ep}"

    code, n = re.subn(
        r'print\("EPISODE:\s*\d+"\)',
        f'print("EPISODE: {ep}")',
        code,
        count=1,
    )
    assert n == 1

    code, n = re.subn(
        r'"episode":\s*\d+,',
        f'"episode": {ep},',
        code,
        count=1,
    )
    assert n == 1

    code, n = re.subn(
        r'report_path\s*=\s*OUT\s*/\s*"[^"]+"',
        f'report_path = OUT / "B409_6_4_EP{ep:02d}.json"',
        code,
        count=1,
    )
    assert n == 1

    # 4. Inject B409 physics configuration
    anchor = 'm = mujoco.MjModel.from_xml_path(str(SCENE))'

    physics = f'''
m.opt.timestep = {TIMESTEP}
m.opt.iterations = {ITERATIONS}

# B409.6.4: apply solref to object and floor.
_object_gid = mujoco.mj_name2id(
    m, mujoco.mjtObj.mjOBJ_GEOM, "b386_object_geom"
)
assert _object_gid >= 0, "B409_OBJECT_GEOM_MISSING"

_floor_ids = []
for _gid in range(m.ngeom):
    _name = (
        mujoco.mj_id2name(
            m, mujoco.mjtObj.mjOBJ_GEOM, _gid
        ) or ""
    )
    if "floor" in _name.lower():
        _floor_ids.append(_gid)

assert _floor_ids, "B409_FLOOR_GEOM_MISSING"

for _gid in [_object_gid] + _floor_ids:
    m.geom_solref[_gid, 0] = {SOLREF}

assert abs(m.opt.timestep - {TIMESTEP}) < 1e-12
assert m.opt.iterations == {ITERATIONS}

print("B409_TIMESTEP:", m.opt.timestep)
print("B409_ITERATIONS:", m.opt.iterations)
print("B409_SOLREF:", {SOLREF})
print("B409_FLOOR_GEOMS:", len(_floor_ids))
'''

    assert code.count(anchor) == 1
    code = code.replace(anchor, anchor + "\n" + physics, 1)

    # 5. Add configuration to JSON report
    anchor2 = 'report["gripper_collision_mode"] = "pad_only"'

    metadata = '''
report["stage"] = "B409.6.4_batch_replay"
report["physics_config"] = {
    "timestep": 0.0025,
    "iterations": 10,
    "solref": 0.01,
    "substeps": SUBSTEPS,
    "active_scale": 0.0,
}
'''

    assert code.count(anchor2) == 1
    code = code.replace(anchor2, anchor2 + "\n" + metadata, 1)

    dst = OUT / f"B409_6_4_EP{ep:02d}.py"
    dst.write_text(code)
    generated.append((ep, dst))

print("\nGENERATED SCRIPTS:", len(generated))

# 6. Execute five episodes sequentially
env = os.environ.copy()
env["ACTIVE_SCALE"] = "0.0"
env["B386_EXPECTED_HASH"] = EXPECTED_HASH

results = []

for ep, script in generated:

    print(f"\n========== RUN EP{ep:02d} ==========")

    log = OUT / f"EP{ep:02d}.log"

    with log.open("w") as f:
        proc = subprocess.run(
            [sys.executable, str(script)],
            cwd=ROOT,
            env=env,
            stdout=f,
            stderr=subprocess.STDOUT,
        )

    report_path = (
        OUT / f"EP{ep:02d}"
        / f"B409_6_4_EP{ep:02d}.json"
    )

    if proc.returncode != 0 or not report_path.is_file():
        print("STATUS: FAIL")
        print("LOG:", log)
        results.append({
            "episode": ep,
            "status": "FAIL",
        })
        continue

    report = json.loads(report_path.read_text())

    passed = (
        report["finite"]
        and report["frames_executed"]
            == report["frames_expected"]
    )

    result = {
        "episode": ep,
        "status": "PASS" if passed else "FAIL",
        "frames": report["frames_executed"],
        "expected": report["frames_expected"],
        "pad_contact_frames": report["pad_contact_frames"],
        "lift_mm": report["object_lift_mm"],
        "latched": report["gripper_latched"],
        "max_slip_mm": report["max_relative_slip_mm"],
        "max_force_N": report["max_normal_force_N"],
        "report": str(report_path),
    }

    results.append(result)

    print(json.dumps(result, indent=2, ensure_ascii=False))

# 7. Final summary
summary = {
    "stage": "B409.6.4",
    "episodes": results,
    "total": len(results),
    "passed": sum(r["status"] == "PASS" for r in results),
    "failed": sum(r["status"] == "FAIL" for r in results),
    "scene_hash": actual_hash,
    "xml_modified": False,
    "real_robot_connection": False,
    "torque_enable": False,
    "active_scale": 0.0,
}

summary_path = OUT / "B409_6_4_FINAL.json"
summary_path.write_text(
    json.dumps(summary, indent=2, ensure_ascii=False)
)

print("\n========== B409.6.4 FINAL ==========")
for r in results:
    print(
        f"EP{r['episode']:02d}: {r['status']}"
    )

print("TOTAL:", summary["total"])
print("PASS:", summary["passed"])
print("FAIL:", summary["failed"])
print("RESULT:", summary_path)
print("XML_MODIFIED: NO")
print("REAL_ROBOT_CONNECTION: NO")
print("TORQUE_ENABLE: NO")
print("ACTIVE_SCALE: 0.0")

if summary["failed"]:
    sys.exit(1)

print("B409.6.4 COMPLETE")
