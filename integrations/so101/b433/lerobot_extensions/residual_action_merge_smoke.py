import numpy as np
from stable_baselines3 import PPO

MODEL_PATH = "outputs/residual_ppo_smoke"

RESIDUAL_SCALE = np.array(
    [0.5, 2.0, 1.0, 0.5, 0.3, 0.5],
    dtype=np.float32,
)

# 来自 final75 数据集 q01 / q99，作为第一层软件安全边界
ACTION_LOW = np.array(
    [-39.1767, -91.0228, -29.2647, 72.4392, 4.9571, 21.0822],
    dtype=np.float32,
)

ACTION_HIGH = np.array(
    [-3.9581, 34.2515, 40.5736, 98.3882, 16.8639, 54.8239],
    dtype=np.float32,
)

# 这里只用一个合理的 ACT 示例动作做软件测试，不连接机器人
act_action = np.array(
    [-19.90, -15.67, -5.65, 86.99, 11.16, 43.39],
    dtype=np.float32,
)

# PPO smoke 模型接受 [-1, 1] 的6维 observation
observation = np.zeros(6, dtype=np.float32)

model = PPO.load(MODEL_PATH)

ppo_action, _ = model.predict(
    observation,
    deterministic=True,
)

ppo_action = np.asarray(ppo_action, dtype=np.float32)
ppo_action = np.clip(ppo_action, -1.0, 1.0)

residual = ppo_action * RESIDUAL_SCALE

merged_action = act_action + residual

safe_action = np.clip(
    merged_action,
    ACTION_LOW,
    ACTION_HIGH,
)

print("===== ACT ACTION =====")
print(act_action)

print("\n===== PPO NORMALIZED ACTION =====")
print(ppo_action)

print("\n===== PPO PHYSICAL RESIDUAL =====")
print(residual)

print("\n===== MERGED ACTION =====")
print(merged_action)

print("\n===== SAFE FINAL ACTION =====")
print(safe_action)

residual_ok = np.all(
    np.abs(residual) <= RESIDUAL_SCALE + 1e-6
)

bounds_ok = np.all(
    (safe_action >= ACTION_LOW) &
    (safe_action <= ACTION_HIGH)
)

print("\n===== SAFETY CHECK =====")
print("residual_within_limits:", residual_ok)
print("final_action_within_bounds:", bounds_ok)

if not residual_ok:
    raise RuntimeError("Residual limit violated")

if not bounds_ok:
    raise RuntimeError("Final action bounds violated")

print("\nACT + PPO MERGE SMOKE TEST PASSED")
