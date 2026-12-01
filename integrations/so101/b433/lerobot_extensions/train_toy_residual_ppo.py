from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env

from toy_residual_env import ToyResidualEnv


# CPU training only. No robot connection.
torch.set_num_threads(2)

SEED = 42
TOTAL_STEPS = 16384
CHUNK_STEPS = 4096

OUT = Path("outputs/rl_training")
OUT.mkdir(parents=True, exist_ok=True)


def evaluate(model):
    results = []

    for initial_error in [-4.0, -2.0, 2.0, 4.0]:
        env = ToyResidualEnv()

        obs, info = env.reset(
            seed=SEED,
            options={"error_cm": initial_error},
        )

        total_reward = 0.0
        first_action = None

        for step in range(env.max_steps):
            action, _ = model.predict(
                obs,
                deterministic=True,
            )

            if first_action is None:
                first_action = float(action[1])

            obs, reward, terminated, truncated, info = (
                env.step(action)
            )

            total_reward += reward

            if terminated or truncated:
                break

        results.append({
            "initial": initial_error,
            "final": float(info["error_cm"]),
            "success": bool(info["success"]),
            "reward": float(total_reward),
            "first_action": first_action,
        })

        env.close()

    return results


def report(name, results):
    print()
    print("=====", name, "=====")

    for r in results:
        print(
            f"initial={r['initial']:+.1f}cm "
            f"first_action={r['first_action']:+.4f} "
            f"final={r['final']:+.2f}cm "
            f"success={r['success']} "
            f"reward={r['reward']:.3f}"
        )

    successes = sum(r["success"] for r in results)

    mean_error = np.mean([
        abs(r["final"]) for r in results
    ])

    print(f"success_count = {successes}/4")
    print(f"mean_final_abs_error = {mean_error:.4f}")

    return successes, float(mean_error)


print("===== TOY PPO TRAINING =====")
print("SIMULATION ONLY - NO ROBOT")

# Check Gymnasium environment.
check_env(ToyResidualEnv(), warn=True)
print("ENV CHECK PASSED")

env = ToyResidualEnv()

model = PPO(
    "MlpPolicy",
    env,
    learning_rate=3e-4,
    n_steps=128,
    batch_size=64,
    n_epochs=5,
    gamma=0.98,
    gae_lambda=0.95,
    seed=SEED,
    device="cpu",
    verbose=0,
)

# Evaluate before training.
before = evaluate(model)
before_success, before_error = report(
    "BEFORE TRAINING",
    before,
)

print()
print("===== TRAINING START =====")

for i in range(TOTAL_STEPS // CHUNK_STEPS):
    model.learn(
        total_timesteps=CHUNK_STEPS,
        reset_num_timesteps=(i == 0),
    )

    print(
        f"TRAINING PROGRESS: "
        f"{(i+1)*CHUNK_STEPS}/{TOTAL_STEPS}"
    )

    intermediate = evaluate(model)

    report(
        f"AFTER {(i+1)*CHUNK_STEPS} STEPS",
        intermediate,
    )

# Final evaluation.
after = evaluate(model)

after_success, after_error = report(
    "FINAL RESULT",
    after,
)

print()
print("===== COMPARISON =====")

print("before_success =", before_success)
print("after_success  =", after_success)

print("before_error =", before_error)
print("after_error  =", after_error)

improved = (
    after_success > before_success
    or after_error < before_error - 0.1
)

print("learning_improved =", improved)

# Save as toy-only checkpoint.
save_path = OUT / "toy_residual_ppo_20261006"

model.save(str(save_path))

print("saved =", str(save_path) + ".zip")

if improved:
    print("TOY PPO LEARNING IMPROVED")
else:
    print("TOY PPO LEARNING NOT YET VERIFIED")

env.close()

print("===== TRAINING FINISHED =====")
