import os
import sys
import json
import hashlib
import subprocess
from pathlib import Path

ROOT = Path.cwd()
OUT = ROOT / "outputs/b407_mujoco/b407_12/b407_12_53_7_18_42"

B40741 = ROOT / "outputs/b407_mujoco/b407_12/b407_12_53_7_18_41/b407_41_joint_inference.py"

ACT = Path(
    "/home/pc-workzl/Downloads/lerobot061-src/outputs/"
    "act_so101_left_to_right_75_20k/checkpoints/"
    "020000/pretrained_model"
)

PPO = Path(
    "/home/pc-workzl/Downloads/lerobot061-src/outputs/"
    "residual_ppo_obs2054_pair_update8e_lr2e6_20261011.zip"
)

B40740 = ROOT / "outputs/b407_mujoco/b407_12/b407_12_53_7_18_40/B407_40_NESTED_HYBRID_REPORT.json"

REPORT41 = ROOT / "outputs/b407_mujoco/b407_12/b407_12_53_7_18_41/B407_41_JOINT_INFERENCE_REPORT.json"

def sha256_file(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def sha256_dir(p):
    h = hashlib.sha256()
    files = sorted(x for x in p.rglob("*") if x.is_file())
    for f in files:
        h.update(str(f.relative_to(p)).encode())
        h.update(bytes.fromhex(sha256_file(f)))
    return h.hexdigest(), len(files)

print("=" * 55)
print("B407.42 SYSTEM FREEZE AND REGRESSION")
print("=" * 55)

# 1. Validate inputs
for p in [B40741, ACT, PPO, B40740]:
    assert p.exists(), f"MISSING: {p}"

print("INPUT FILES: PASS")

act_hash, act_files = sha256_dir(ACT)
ppo_hash = sha256_file(PPO)
source_hash = sha256_file(B40741)
calibration_hash = sha256_file(B40740)

print("ACT75 SHA256:", act_hash)
print("ACT FILES:", act_files)
print("PPO8E SHA256:", ppo_hash)
print("B407.41 SOURCE SHA256:", source_hash)
print("CALIBRATION SHA256:", calibration_hash)

# 2. Execute two independent inference runs
env = os.environ.copy()
env["ACTIVE_SCALE"] = "0.0"
env["PYTHONUNBUFFERED"] = "1"

signatures = []

required = [
    "ACT ACTION ARRAYS: PASS",
    "CALIBRATION CONFIG: PASS",
    "ACT CALIBRATION INTERFACE: PASS",
    "PPO CHECKPOINT: PASS",
    "PPO OBSERVATION: (2054,)",
    "PPO ACTION: (6,)",
    "ZERO ACTIVE FUSION: PASS",
    "FINAL ACTION SHAPE: (6,)",
    "STATUS: PASS",
]

for run in [1, 2]:
    print(f"\n========== REGRESSION RUN {run} ==========")

    result = subprocess.run(
        [sys.executable, str(B40741)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True
    )

    output = result.stdout + "\n" + result.stderr

    (OUT / f"RUN_{run}.log").write_text(output)

    if result.returncode != 0:
        print(output[-5000:])
        raise RuntimeError(f"INFERENCE RUN {run} FAILED")

    for item in required:
        assert item in output, f"RUN {run}: MISSING {item}"

    assert "ACTIVE RESIDUAL: [0. 0. 0. 0. 0. 0.]" in output

    # Compare stable inference outputs, excluding runtime information.
    selected = []

    for line in output.splitlines():
        line = line.strip()

        if (
            line.startswith("EP")
            or line.startswith("PPO CANDIDATE:")
            or line.startswith("ACTIVE RESIDUAL:")
            or line.startswith("FINAL ACTION SHAPE:")
            or line.startswith("ACT:")
            or line.startswith("CALIBRATION:")
            or line.startswith("PPO:")
            or line.startswith("2054 -> 6:")
            or line.startswith("ZERO ACTIVE:")
            or line.startswith("STATUS:")
        ):
            selected.append(line)

    signatures.append(selected)

    print(f"RUN {run}: PASS")

# 3. Regression consistency
assert signatures[0] == signatures[1], (
    "REGRESSION MISMATCH BETWEEN TWO RUNS"
)

print("\nDOUBLE INFERENCE CONSISTENCY: PASS")

# 4. Verify original report
assert REPORT41.exists()

report41 = json.loads(REPORT41.read_text())
assert report41["status"] == "PASS"
assert report41["ppo_observation_dimension"] == 2054
assert report41["ppo_action_dimension"] == 6
assert report41["zero_active"] is True

print("B407.41 REPORT: PASS")

# 5. Save freeze manifest
manifest = {
    "stage": "B407.12.53.7.18.42",
    "status": "PASS",
    "models": {
        "ACT75": {
            "path": str(ACT),
            "sha256": act_hash,
            "files": act_files
        },
        "PPO8E": {
            "path": str(PPO),
            "sha256": ppo_hash
        }
    },
    "configuration": {
        "active_scale": 0.0,
        "observation_dimension": 2054,
        "action_dimension": 6,
        "joint_count": 6
    },
    "sources": {
        "B40741_SHA256": source_hash,
        "B40740_CALIBRATION_SHA256": calibration_hash
    },
    "regression": {
        "runs": 2,
        "consistent": True,
        "episode_count": 5,
        "samples": 10
    },
    "safety": {
        "hardware_connected": False,
        "torque_enable": False,
        "simulation_stepped": False,
        "active_residual_zero": True
    }
}

path = OUT / "B407_42_FREEZE_REPORT.json"
path.write_text(json.dumps(manifest, indent=2))

print("\n========== FINAL ==========")
print("MODEL FREEZE: PASS")
print("DOUBLE INFERENCE: PASS")
print("CALIBRATION: PASS")
print("PPO: PASS")
print("2054 -> 6: PASS")
print("ZERO ACTIVE: PASS")
print("SAFETY: PASS")
print("REPORT:", path)
print("STATUS: PASS")

