import gymnasium as gym
import numpy as np
from gymnasium import spaces


class ToyResidualEnv(gym.Env):
    """
    Offline Residual PPO feedback environment.

    Simulation only.
    Does NOT connect to any robot.

    Joint 1 is an artificial correction control.
    It does NOT represent real robot kinematics.
    """

    def __init__(self):
        super().__init__()

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(2054,),
            dtype=np.float32,
        )

        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(6,),
            dtype=np.float32,
        )

        self.error_cm = 0.0
        self.step_count = 0
        self.max_steps = 6
        self.done = False

    def _get_obs(self):
        obs = np.zeros(2054, dtype=np.float32)

        # Artificial normalized state.
        obs[0] = self.error_cm / 4.0
        obs[1] = self.step_count / self.max_steps

        # Artificial 32x32 front-camera marker.
        front = np.zeros((32, 32), dtype=np.float32)

        x = int(np.clip(
            round(16 + self.error_cm * 3),
            1,
            30,
        ))

        front[15:18, x-1:x+2] = 1.0

        obs[6:1030] = front.reshape(-1)

        return obs

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        if options and "error_cm" in options:
            self.error_cm = float(options["error_cm"])
        else:
            self.error_cm = float(
                self.np_random.choice([-4, -2, 2, 4])
            )

        self.step_count = 0
        self.done = False

        return self._get_obs(), {
            "error_cm": self.error_cm,
            "simulation_only": True,
        }

    def step(self, action):
        if self.done:
            raise RuntimeError("Reset before next episode")

        action = np.asarray(action, dtype=np.float32)

        if action.shape != (6,):
            raise ValueError("Expected 6D action")

        if not np.isfinite(action).all():
            raise ValueError("Non-finite action")

        if not self.action_space.contains(action):
            raise ValueError("Action outside [-1, 1]")

        old_error = abs(self.error_cm)

        # Toy dynamics: joint 1 corrects the error.
        correction_cm = float(action[1])

        self.error_cm = float(np.clip(
            self.error_cm - correction_cm,
            -8.0,
            8.0,
        ))

        self.step_count += 1

        new_error = abs(self.error_cm)

        # Reward for reducing position error.
        reward = old_error - new_error

        # Small action penalty.
        reward -= 0.01 * float(np.sum(action ** 2))

        terminated = new_error <= 0.5
        truncated = (
            self.step_count >= self.max_steps
            and not terminated
        )

        if terminated:
            reward += 2.0

        self.done = terminated or truncated

        info = {
            "error_cm": self.error_cm,
            "success": bool(terminated),
            "simulation_only": True,
        }

        return (
            self._get_obs(),
            float(reward),
            bool(terminated),
            bool(truncated),
            info,
        )


def evaluate(name, correction):
    env = ToyResidualEnv()

    obs, info = env.reset(
        seed=42,
        options={"error_cm": 4.0},
    )

    total_reward = 0.0

    print()
    print("=====", name, "=====")
    print("initial_error_cm =", info["error_cm"])

    assert obs.shape == (2054,)

    for i in range(env.max_steps):
        action = np.zeros(6, dtype=np.float32)
        action[1] = correction

        obs, reward, terminated, truncated, info = (
            env.step(action)
        )

        total_reward += reward

        print(
            f"step={i+1} "
            f"error_cm={info['error_cm']:.2f} "
            f"reward={reward:.4f} "
            f"success={info['success']}"
        )

        assert obs.shape == (2054,)
        assert np.isfinite(obs).all()

        if terminated or truncated:
            break

    print("total_reward =", round(total_reward, 4))
    print("final_success =", info["success"])

    success = info["success"]
    env.close()

    return success, total_reward


if __name__ == "__main__":

    print("===== OFFLINE PPO FEEDBACK TEST =====")

    baseline_success, baseline_reward = evaluate(
        "NO CORRECTION",
        0.0,
    )

    corrected_success, corrected_reward = evaluate(
        "CORRECT DIRECTION",
        1.0,
    )

    assert not baseline_success
    assert corrected_success
    assert corrected_reward > baseline_reward

    print()
    print("TOY FEEDBACK TEST PASSED")
