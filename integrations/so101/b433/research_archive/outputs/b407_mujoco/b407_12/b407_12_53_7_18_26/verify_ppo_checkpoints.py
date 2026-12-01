import os
import json
from pathlib import Path

os.environ["ACTIVE_SCALE"] = "0.0"
assert os.environ["ACTIVE_SCALE"] == "0.0"

from stable_baselines3 import PPO

HOME = Path.home()

SEARCH_DIRS = [
    HOME / "Projects/SO101-ACT-Residual-PPO/outputs",
    HOME / "Downloads/lerobot061-src/outputs",
]

EXPECTED = [
    "residual_ppo_obs2054_safe_init_20261009.zip",
    "residual_ppo_obs2054_pair_update8e_lr2e6_20261011.zip",
]

candidates = set()

for root in SEARCH_DIRS:
    if root.exists():
        for name in EXPECTED:
            candidates.update(root.rglob(name))

        for pattern in [
            "*PPO*.zip",
            "*ppo*.zip",
            "*residual*.zip",
        ]:
            candidates.update(root.glob(pattern))

print("========== PPO CHECKPOINT VALIDATION ==========")

results = []

for path in sorted(candidates):
    row = {
        "path": str(path),
        "load": False,
    }

    try:
        model = PPO.load(str(path), device="cpu")

        obs_shape = model.observation_space.shape
        act_shape = model.action_space.shape

        row.update({
            "load": True,
            "observation_shape": obs_shape,
            "action_shape": act_shape,
            "observation_2054": obs_shape == (2054,),
            "action_6": act_shape == (6,),
            "compatible": (
                obs_shape == (2054,)
                and act_shape == (6,)
            ),
        })

        print("\nMODEL:", path)
        print("OBSERVATION:", obs_shape)
        print("ACTION:", act_shape)
        print("COMPATIBLE:", row["compatible"])

        del model

    except Exception as e:
        row["error"] = repr(e)
        print("\nMODEL:", path)
        print("LOAD_ERROR:", repr(e))

    results.append(row)

valid = [
    r for r in results
    if r.get("compatible") is True
]

report = {
    "stage": "B407.12.53.7.18.26",
    "candidate_count": len(results),
    "compatible_count": len(valid),
    "compatible_models": valid,
    "results": results,
    "active_scale": 0.0,
    "hardware_connected": False,
    "torque_enable": False,
    "simulation_stepped": False,
}

out = Path(
    "outputs/b407_mujoco/b407_12/"
    "b407_12_53_7_18_26"
)

(out / "PPO_CHECKPOINT_VALIDATION.json").write_text(
    json.dumps(report, indent=2, default=str)
)

print("\n========== FINAL ==========")
print("CANDIDATES:", len(results))
print("COMPATIBLE:", len(valid))
print("REPORT:", out / "PPO_CHECKPOINT_VALIDATION.json")
print("ACTIVE_SCALE=0.0")
print("HARDWARE_CONNECTED=FALSE")
print("TORQUE_ENABLE=FALSE")
print("SIMULATION_STEPPED=FALSE")
