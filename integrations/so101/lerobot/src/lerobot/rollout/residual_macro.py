import numpy as np


class ResidualMacroHold:
    """Hold one normalized PPO action for a fixed number of frames."""

    def __init__(self, hold_frames=10):
        if isinstance(hold_frames, bool) or not isinstance(
            hold_frames, int
        ) or hold_frames <= 0:
            raise ValueError("INVALID_HOLD_FRAMES")

        self.hold_frames = hold_frames
        self._remaining = 0
        self._action = None
        self.decision_count = 0

    @property
    def needs_sample(self):
        return self._remaining == 0

    def set_new_action(self, action):
        if not self.needs_sample:
            raise RuntimeError("PREVIOUS_MACRO_NOT_FINISHED")

        action = np.asarray(action, dtype=np.float32)

        if action.shape != (6,):
            raise ValueError("INVALID_MACRO_ACTION_SHAPE")

        if not np.isfinite(action).all():
            raise ValueError("MACRO_ACTION_NONFINITE")

        if np.any(action < -1.0) or np.any(action > 1.0):
            raise ValueError("MACRO_ACTION_OUT_OF_RANGE")

        self._action = action.copy()
        self._remaining = self.hold_frames
        self.decision_count += 1

    def next_frame(self):
        if self.needs_sample:
            raise RuntimeError("MACRO_ACTION_NOT_AVAILABLE")

        action = self._action.copy()
        self._remaining -= 1

        return action
