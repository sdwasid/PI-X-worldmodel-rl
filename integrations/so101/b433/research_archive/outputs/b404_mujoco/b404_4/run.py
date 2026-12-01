import os
import json
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"
assert os.environ.get("SO101_HARDWARE_APPROVED") == "0"

ROOT = Path.cwd()
OUT = ROOT / "outputs/b404_mujoco/b404_4"

DATA_FILE = ROOT / (
    "outputs/b402_mujoco/b402_5/"
    "B402_5_REAL_STATES.npz"
)

CANDIDATE_FILE = ROOT / (
    "outputs/b404_mujoco/b404_3/"
    "B404_3_CANDIDATES.json"
)

SCENE = ROOT / (
    "outputs/b386_mujoco/b386_9_84/"
    "scene_v15_shifted_wall/"
    "scene_b388_1_gap50.xml"
)

with np.load(DATA_FILE, allow_pickle=False) as f:
    states = np.asarray(f["states"], dtype=np.float64)
    actions = np.asarray(f["finetuned"], dtype=np.float64)

assert states.shape == (20, 6)
assert actions.shape == (20, 50, 6)
assert np.isfinite(states).all()
assert np.isfinite(actions).all()

candidate_data = json.loads(
    CANDIDATE_FILE.read_text(encoding="utf-8")
)

candidates = candidate_data["environment_clear_candidates"]

assert len(candidates) == 9

model = mujoco.MjModel.from_xml_path(str(SCENE))

joint_names = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
]

joint_ids = []
actuator_ids = []

for name in joint_names:
    jid = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        name,
    )
    aid = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_ACTUATOR,
        name,
    )

    assert jid >= 0 and aid >= 0

    joint_ids.append(jid)
    actuator_ids.append(aid)

records = []

print("========== B404.4 SMOLVLA FIRST-ACTION PREFLIGHT ==========")

for sample in candidates:

    state = states[sample, :5]
    action = actions[sample, 0, :5]

    delta = np.abs(action - state)

    step_pass = bool(np.all(delta <= 5.0))

    qpos = np.deg2rad(action)

    range_pass = True

    for j, (jid, aid) in enumerate(
        zip(joint_ids, actuator_ids)
    ):

        jlo, jhi = model.jnt_range[jid]
        alo, ahi = model.actuator_ctrlrange[aid]

        lower = max(jlo, alo)
        upper = min(jhi, ahi)

        if not (lower <= qpos[j] <= upper):
            range_pass = False

    accepted = step_pass and range_pass

    record = {
        "sample": int(sample),
        "max_delta_deg": float(delta.max()),
        "step_pass": step_pass,
        "range_pass": range_pass,
        "accepted": accepted,
    }

    records.append(record)

    print(
        f"SAMPLE={sample:02d}",
        f"MAX_DELTA_DEG={delta.max():.4f}",
        f"STEP_PASS={step_pass}",
        f"RANGE_PASS={range_pass}",
        f"ACCEPTED={accepted}",
    )

accepted_samples = [
    r["sample"]
    for r in records
    if r["accepted"]
]

report = {
    "stage": "B404.4",
    "candidate_count": len(candidates),
    "accepted_count": len(accepted_samples),
    "accepted_samples": accepted_samples,
    "records": records,
    "step_limit_deg": 5.0,
    "gripper_frozen": True,
    "historical_units_verified": False,
    "coordinate_alignment_verified": False,
    "object_initialization_verified": False,
    "safety_adapter_invoked": False,
    "simulation_stepped": False,
    "active_scale": 0.0,
    "hardware_deployment_allowed": False,
}

path = OUT / "B404_4_REPORT.json"

path.write_text(
    json.dumps(
        report,
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)

print()
print("========== B404.4 FINAL ==========")
print("CANDIDATE_COUNT:", len(candidates))
print("ACCEPTED_COUNT:", len(accepted_samples))
print("ACCEPTED_SAMPLES:", accepted_samples)
print("SAFETY_ADAPTER_INVOKED: False")
print("COORDINATE_ALIGNMENT_VERIFIED: False")
print("OBJECT_INITIALIZATION_VERIFIED: False")
print("SIMULATION_STEPPED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_DEPLOYMENT_ALLOWED: False")
print("REPORT:", path)
