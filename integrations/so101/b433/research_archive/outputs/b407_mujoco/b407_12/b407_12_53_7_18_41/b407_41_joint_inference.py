import os
import json
import hashlib
from pathlib import Path

import numpy as np

ROOT = Path.cwd()
OUT = ROOT / "outputs/b407_mujoco/b407_12/b407_12_53_7_18_41"
SRC = ROOT / "outputs/b407_mujoco/b407_12/b407_12_53_7_18_31"

PPO_PATH = Path(
    "/home/pc-workzl/Downloads/lerobot061-src/outputs/"
    "residual_ppo_obs2054_pair_update8e_lr2e6_20261011.zip"
)

EPISODES = [0, 18, 37, 56, 74]

JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

ACTIVE_SCALE = float(os.environ.get("ACTIVE_SCALE", "0.0"))

assert ACTIVE_SCALE == 0.0, "B407.41 ONLY ALLOWS ZERO ACTIVE"
assert PPO_PATH.exists(), f"PPO CHECKPOINT MISSING: {PPO_PATH}"

print("=" * 55)
print("B407.41 ACT + RESIDUAL PPO JOINT INFERENCE")
print("=" * 55)


# --------------------------------------------------
# 1. Load five offline ACT inference arrays
# --------------------------------------------------

episodes = {}

for ep in EPISODES:

    path = SRC / f"EP{ep:02d}_ACTIONS.npz"
    assert path.exists(), f"MISSING {path}"

    with np.load(path) as d:
        predicted = np.asarray(d["predicted"], dtype=np.float64)
        demonstrated = np.asarray(d["demonstrated"], dtype=np.float64)

    assert predicted.shape == demonstrated.shape
    assert predicted.ndim == 2
    assert predicted.shape[1] == 6
    assert np.isfinite(predicted).all()
    assert np.isfinite(demonstrated).all()

    episodes[ep] = {
        "predicted": predicted,
        "demonstrated": demonstrated,
    }

print("ACT ACTION ARRAYS: PASS")


# --------------------------------------------------
# 2. Fit final velocity-conditioned calibration
#    using all five episodes.
#    This is a deployment candidate, NOT an
#    independent test result.
# --------------------------------------------------

def fit_affine(x, y):
    A = np.column_stack([
        np.asarray(x, dtype=np.float64),
        np.ones(len(x))
    ])

    scale, bias = np.linalg.lstsq(
        A, y, rcond=None
    )[0]

    return float(scale), float(bias)


def get_velocity(x):
    return np.abs(
        np.diff(x, axis=0, prepend=x[:1])
    )


calibration = {}

for j, name in enumerate(JOINTS):

    x = np.concatenate([
        episodes[ep]["predicted"][:, j]
        for ep in EPISODES
    ])

    y = np.concatenate([
        episodes[ep]["demonstrated"][:, j]
        for ep in EPISODES
    ])

    v = np.concatenate([
        get_velocity(episodes[ep]["predicted"])[:, j]
        for ep in EPISODES
    ])

    global_params = fit_affine(x, y)

    q1, q2 = np.quantile(v, [1/3, 2/3])

    bins = np.digitize(v, [q1, q2])

    bin_models = []

    for k in range(3):

        mask = bins == k

        if mask.sum() >= 100:
            params = fit_affine(x[mask], y[mask])
            fallback = False
        else:
            params = global_params
            fallback = True

        bin_models.append({
            "scale": params[0],
            "bias": params[1],
            "samples": int(mask.sum()),
            "fallback": fallback,
        })

    calibration[name] = {
        "global_scale": global_params[0],
        "global_bias": global_params[1],
        "velocity_q1": float(q1),
        "velocity_q2": float(q2),
        "bins": bin_models,
    }


def calibrate_action(action, previous_action):
    action = np.asarray(action, dtype=np.float64)
    previous_action = np.asarray(previous_action, dtype=np.float64)

    assert action.shape == (6,)
    assert previous_action.shape == (6,)

    v = np.abs(action - previous_action)

    result = np.zeros(6, dtype=np.float64)

    for j, name in enumerate(JOINTS):

        model = calibration[name]

        k = int(np.digitize(
            v[j],
            [model["velocity_q1"], model["velocity_q2"]]
        ))

        params = model["bins"][k]

        result[j] = (
            action[j] * params["scale"]
            + params["bias"]
        )

    return result


# --------------------------------------------------
# 3. Save calibration configuration
# --------------------------------------------------

calibration_path = OUT / "ACT_VELOCITY_CALIBRATION.json"

calibration_path.write_text(
    json.dumps({
        "stage": "B407.41",
        "method": "velocity_conditioned_piecewise_affine",
        "fitted_episodes": EPISODES,
        "joints": calibration,
        "independent_test": False,
        "deployment_candidate": True,
    }, indent=2),
    encoding="utf-8"
)

print("CALIBRATION CONFIG: PASS")


# --------------------------------------------------
# 4. Validate ACT calibration interface
# --------------------------------------------------

act_results = []

for ep in EPISODES:

    pred = episodes[ep]["predicted"]
    demo = episodes[ep]["demonstrated"]

    previous = np.concatenate([
        pred[:1],
        pred[:-1]
    ], axis=0)

    calibrated = np.vstack([
        calibrate_action(pred[t], previous[t])
        for t in range(len(pred))
    ])

    assert calibrated.shape == pred.shape
    assert np.isfinite(calibrated).all()

    raw_mae = float(np.mean(np.abs(pred - demo)))
    calibrated_mae = float(np.mean(np.abs(calibrated - demo)))

    act_results.append({
        "episode": ep,
        "frames": len(pred),
        "raw_mae": raw_mae,
        "calibrated_mae": calibrated_mae,
    })

    np.savez_compressed(
        OUT / f"EP{ep:02d}_CALIBRATED_ACTIONS.npz",
        predicted=pred,
        calibrated=calibrated,
        demonstrated=demo,
    )

    print(
        f"EP{ep:02d} "
        f"RAW={raw_mae:.4f} "
        f"CALIBRATED={calibrated_mae:.4f}"
    )

print("ACT CALIBRATION INTERFACE: PASS")


# --------------------------------------------------
# 5. Load PPO and validate 2054 -> 6 interface
# --------------------------------------------------

from stable_baselines3 import PPO

ppo = PPO.load(
    str(PPO_PATH),
    device="cpu"
)

assert tuple(ppo.observation_space.shape) == (2054,)
assert tuple(ppo.action_space.shape) == (6,)

print("PPO CHECKPOINT: PASS")
print("PPO OBSERVATION:", ppo.observation_space.shape)
print("PPO ACTION:", ppo.action_space.shape)


# --------------------------------------------------
# 6. Zero-active joint inference interface
#
# The zero observation below is ONLY a shape/API
# smoke test. It is NOT a real camera observation.
# --------------------------------------------------

zero_obs = np.zeros(2054, dtype=np.float32)

candidate, _ = ppo.predict(
    zero_obs,
    deterministic=True
)

candidate = np.asarray(candidate, dtype=np.float64).reshape(-1)

assert candidate.shape == (6,)
assert np.isfinite(candidate).all()

active_residual = np.zeros(6, dtype=np.float64)

assert ACTIVE_SCALE == 0.0

# Interface-level fusion test.
test_action = episodes[37]["predicted"][100]

previous_action = episodes[37]["predicted"][99]

calibrated_action = calibrate_action(
    test_action,
    previous_action
)

final_action = calibrated_action + active_residual

assert np.allclose(final_action, calibrated_action)

print("PPO CANDIDATE:", candidate)
print("ACTIVE RESIDUAL:", active_residual)
print("ZERO ACTIVE FUSION: PASS")
print("FINAL ACTION SHAPE:", final_action.shape)


# --------------------------------------------------
# 7. Report
# --------------------------------------------------

report = {
    "stage": "B407.41",
    "status": "PASS",
    "act_action_dimension": 6,
    "ppo_observation_dimension": 2054,
    "ppo_action_dimension": 6,
    "episodes": EPISODES,
    "act_results": act_results,
    "calibration_file": str(calibration_path),
    "ppo_checkpoint": str(PPO_PATH),
    "ppo_checkpoint_sha256": hashlib.sha256(
        PPO_PATH.read_bytes()
    ).hexdigest(),
    "ppo_candidate_finite": True,
    "zero_active": True,
    "active_scale": ACTIVE_SCALE,
    "active_residual_zero": True,
    "final_equals_calibrated_act": True,
    "real_camera_observation_tested": False,
    "simulation_stepped": False,
    "hardware_connected": False,
    "torque_enable": False,
}

report_path = OUT / "B407_41_JOINT_INFERENCE_REPORT.json"

report_path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n========== FINAL ==========")
print("ACT: PASS")
print("CALIBRATION: PASS")
print("PPO: PASS")
print("2054 -> 6: PASS")
print("ZERO ACTIVE: PASS")
print("REPORT:", report_path)
print("STATUS: PASS")

print("ACTIVE_SCALE=0.0")
print("HARDWARE_CONNECTED=FALSE")
print("TORQUE_ENABLE=FALSE")
print("SIMULATION_STEPPED=FALSE")
