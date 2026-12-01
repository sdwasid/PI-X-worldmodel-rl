from pathlib import Path
import csv
import numpy as np

BASE = Path("outputs/rl_shadow")

EPISODES = [
    (
        "STANDARD_SCALE002_SUCCESS_20261006",
        1.0,
    ),
    (
        "BACK4CM_SCALE002_FAIL_20261006",
        0.0,
    ),
]

GAMMA = 0.99
GAE_LAMBDA = 0.95
MACRO_FRAMES = 10


def load_episode(name, terminal_reward):
    actions_path = BASE / f"shadow_actions_{name}.csv"
    obs_path = BASE / f"shadow_obs2054_{name}.f32"
    onpolicy_path = BASE / f"shadow_onpolicy_{name}.f32"

    with actions_path.open(newline="") as f:
        rows = list(csv.DictReader(f))

    obs = np.fromfile(
        obs_path,
        dtype=np.float32,
    ).reshape(-1, 2054)

    onpolicy = np.fromfile(
        onpolicy_path,
        dtype=np.float32,
    ).reshape(-1, 8)

    raw_action = onpolicy[:, :6]
    value = onpolicy[:, 6]
    old_log_prob = onpolicy[:, 7]

    n = len(rows)

    assert obs.shape == (n, 2054)
    assert raw_action.shape == (n, 6)
    assert value.shape == (n,)
    assert old_log_prob.shape == (n,)

    rewards = np.zeros(n, dtype=np.float32)
    rewards[-1] = terminal_reward

    terminated = np.zeros(n, dtype=bool)
    terminated[-1] = True

    return {
        "obs": obs,
        "raw_action": raw_action,
        "value": value,
        "old_log_prob": old_log_prob,
        "rewards": rewards,
        "terminated": terminated,
    }


print("===== REAL PPO EPISODE CONTRACT =====")

for name, terminal_reward in EPISODES:

    ep = load_episode(
        name,
        terminal_reward,
    )

    n = len(ep["rewards"])

    print()
    print("=====", name, "=====")

    print("frames =", n)
    print("obs_shape =", ep["obs"].shape)
    print("action_shape =", ep["raw_action"].shape)
    print("value_shape =", ep["value"].shape)
    print("log_prob_shape =", ep["old_log_prob"].shape)

    print("reward_sum =", float(ep["rewards"].sum()))
    print("terminal_reward =", float(ep["rewards"][-1]))

    print(
        "terminated_count =",
        int(ep["terminated"].sum()),
    )

    print(
        "last_terminated =",
        bool(ep["terminated"][-1]),
    )

    assert ep["rewards"][:-1].sum() == 0.0
    assert ep["rewards"][-1] == terminal_reward
    assert ep["terminated"].sum() == 1
    assert ep["terminated"][-1]

    frame_signal = (
        GAMMA * GAE_LAMBDA
    ) ** (n - 1)

    macro_steps = int(
        np.ceil(n / MACRO_FRAMES)
    )

    macro_signal = (
        GAMMA * GAE_LAMBDA
    ) ** (macro_steps - 1)

    print()
    print(
        "frame_level_steps =",
        n,
    )

    print(
        "frame_level_terminal_signal =",
        f"{frame_signal:.12e}",
    )

    print(
        "macro_frames =",
        MACRO_FRAMES,
    )

    print(
        "macro_steps =",
        macro_steps,
    )

    print(
        "macro_terminal_signal =",
        f"{macro_signal:.6f}",
    )


print()
print("REAL EPISODE CONTRACT PASSED")
print()
print(
    "NOTE: historical episodes are validation data only;"
)
print(
    "do not use them as new-policy PPO training rollouts."
)
