import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

ROOT = Path.cwd()
OUT = ROOT / "outputs/b396_mujoco/b396_8_autoreset"

assert os.environ.get("ACTIVE_SCALE") == "0.0"

sys.path.insert(
    0,
    str(ROOT / "outputs/b395_mujoco/b395_2_random_reset"),
)

sys.path.insert(
    0,
    str(ROOT / "outputs/b394_mujoco/b394_3_reward_validation"),
)

sys.path.insert(
    0,
    str(ROOT / "outputs/b394_mujoco/b394_4_ppo_training"),
)

sys.path.insert(
    0,
    str(ROOT / "outputs/b396_mujoco/b396_7_training_preflight"),
)

from randomized_env import RandomizedSO101Env
from reward_v3_wrapper import RewardV3Wrapper
from mixed_training_env import MixedTrainingEnv


def sha256(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)

    return h.hexdigest()


models = {
    "B394": (
        ROOT /
        "outputs/b394_mujoco/b394_4_ppo_training/"
        "B394_4_1_PPO.zip"
    ),
    "B395": (
        ROOT /
        "outputs/b395_mujoco/b395_4_training/"
        "B395_4_3_RANDOM_PPO.zip"
    ),
}

expected = {
    "B394": "2ceb3176d93e739e5d993b95780b10c270b798e202d75aba8fb9d8b7eae38e84",
    "B395": "4130c7b7d799b98c056711cd835a49077a6b4c53c6a2acf7f354a1bbc17610c7",
}

for name, path in models.items():
    assert path.is_file(), f"{name}_MODEL_MISSING"
    assert sha256(path) == expected[name], f"{name}_HASH_MISMATCH"

print("========== B396.8 AUTO RESET PREFLIGHT ==========")

base = RandomizedSO101Env()
reward_env = RewardV3Wrapper(base)
mixed = MixedTrainingEnv(reward_env)
monitored = Monitor(mixed)

vec = DummyVecEnv([lambda: monitored])

episodes = []
steps = 0
max_steps = 5000

try:
    vec.seed(10000)
    obs = vec.reset()

    assert obs.shape == (1, 18)
    assert np.isfinite(obs).all()

    initial_history = len(mixed.history)
    assert initial_history == 1

    print("INITIAL_GROUP:", mixed.history[-1]["group"])

    while len(episodes) < 2 and steps < max_steps:

        # 只在MuJoCo中发送零残差动作。
        # 不涉及任何真实机械臂控制。
        action = np.zeros((1, 6), dtype=np.float32)

        obs, rewards, dones, infos = vec.step(action)

        steps += 1

        assert obs.shape == (1, 18)
        assert np.isfinite(obs).all()
        assert np.isfinite(rewards).all()

        if bool(dones[0]):

            info = infos[0]

            episodes.append({
                "episode": len(episodes) + 1,
                "steps_total": steps,
                "reward": float(
                    info.get("episode", {}).get("r", 0.0)
                ),
                "screen_pass": bool(
                    info.get("episode_screen_pass", False)
                ),
                "terminal_observation_present":
                    "terminal_observation" in info,
            })

            print(
                "EPISODE_COMPLETE:",
                len(episodes),
                "TOTAL_STEPS:",
                steps,
                "SCREEN_PASS:",
                episodes[-1]["screen_pass"],
            )

    assert len(episodes) == 2, "EPISODES_NOT_COMPLETED"

    # DummyVecEnv在done后自动调用reset。
    assert len(mixed.history) == 3, "AUTO_RESET_COUNT_MISMATCH"

    groups = [item["group"] for item in mixed.history]

    assert groups == [
        "original",
        "hard",
        "original",
    ], f"GROUP_SEQUENCE_MISMATCH: {groups}"

    assert all(
        ep["terminal_observation_present"]
        for ep in episodes
    ), "TERMINAL_OBSERVATION_MISSING"

    for name, path in models.items():
        assert sha256(path) == expected[name], f"{name}_MODEL_CHANGED"

    summary = {
        "experiment": "B396.8",
        "episodes_completed": len(episodes),
        "total_steps": steps,
        "reset_groups": groups,
        "episodes": episodes,
        "model_files_intact": True,
        "training_started": False,
        "active_scale": 0.0,
        "hardware_connected": False,
        "torque_enable": False,
    }

    OUT.mkdir(parents=True, exist_ok=True)

    result_path = OUT / "B396_8_RESULTS.json"

    result_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print()
    print("========== B396.8 SUMMARY ==========")
    print("EPISODES_COMPLETED:", len(episodes))
    print("TOTAL_STEPS:", steps)
    print("RESET_GROUPS:", groups)
    print("AUTO_RESET: PASS")
    print("REWARD_FINITE: PASS")
    print("MODEL_FILES_INTACT: True")
    print("TRAINING_STARTED: False")
    print("ACTIVE_SCALE:", os.environ["ACTIVE_SCALE"])
    print("HARDWARE_CONNECTED: False")
    print("TORQUE_ENABLE: False")
    print("B396.8 PREFLIGHT PASS")

finally:
    vec.close()
