import gymnasium as gym
import numpy as np


class MixedTrainingEnv(gym.Wrapper):
    """
    B396 mixed-position training wrapper.

    Original distribution:
        X,Y = [-5,5] mm

    Hard distribution:
        X = [10,15] mm
        Y = 0 mm

    Alternating reset groups:
        original / hard / original / hard ...
    """

    def __init__(self, env):
        super().__init__(env)

        self.rng = np.random.default_rng()
        self.reset_count = 0
        self.history = []

    def reset(self, *, seed=None, options=None):

        if seed is not None:
            self.rng = np.random.default_rng(seed)

        group = (
            "original"
            if self.reset_count % 2 == 0
            else "hard"
        )

        self.reset_count += 1

        if group == "original":
            x_range = (-5.0, 5.0)
            y_range = (-5.0, 5.0)
        else:
            x_range = (10.0, 15.0)
            y_range = (0.0, 0.0)

        last_error = None

        for attempt in range(100):

            x = float(self.rng.uniform(*x_range))
            y = float(self.rng.uniform(*y_range))

            try:
                obs, info = self.env.reset(
                    seed=seed if attempt == 0 else None,
                    options={"xy_mm": [x, y]},
                )
                break

            except RuntimeError as exc:

                if "NO_SAFE_INITIAL_POSITION" not in str(exc):
                    raise

                last_error = exc

        else:
            raise RuntimeError(
                f"MIXED_RESET_FAILED: {group}"
            ) from last_error

        dx = float(info["dx_mm"])
        dy = float(info["dy_mm"])

        assert x_range[0] <= dx <= x_range[1]
        assert y_range[0] <= dy <= y_range[1]

        info = dict(info)
        info["sampling_group"] = group

        self.history.append({
            "reset": self.reset_count,
            "group": group,
            "dx_mm": dx,
            "dy_mm": dy,
            "attempts": attempt + 1,
        })

        return obs, info
