from stable_baselines3 import PPO

from so101_residual_env_smoke import SO101ResidualEnv


env = SO101ResidualEnv()

model = PPO(
    "MlpPolicy",
    env,
    n_steps=8,
    batch_size=8,
    learning_rate=3e-4,
    verbose=1,
    device="cpu",
)

print("===== PPO TRAIN START =====")

model.learn(total_timesteps=32)

print("===== PPO TRAIN FINISHED =====")

obs, _ = env.reset()

action, _ = model.predict(
    obs,
    deterministic=True,
)

obs, reward, terminated, truncated, info = env.step(action)

print("ppo_action =", action)
print("active_residual =", info["active_residual"])
print("final_action =", info["final_action"])

assert (info["active_residual"] == 0).all()

print("PPO RESIDUAL ENV TRAIN SMOKE TEST PASSED")
