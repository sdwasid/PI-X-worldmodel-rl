import os
import sys
from pathlib import Path

import mujoco
import numpy as np

assert os.environ.get("ACTIVE_SCALE") == "0.0"

ROOT = Path.cwd()

sys.path.insert(
    0,
    str(ROOT / "outputs/b394_mujoco/b394_2_rl_env"),
)

from mujoco_residual_env import SO101MuJoCoResidualEnv


class RandomizedSO101Env(SO101MuJoCoResidualEnv):

    def __init__(
        self,
        x_range_mm=(-5.0, 5.0),
        y_range_mm=(-5.0, 5.0),
    ):
        super().__init__()

        self.x_range_mm = tuple(x_range_mm)
        self.y_range_mm = tuple(y_range_mm)

        assert len(self.x_range_mm) == 2
        assert len(self.y_range_mm) == 2

        assert self.x_range_mm[0] <= self.x_range_mm[1]
        assert self.y_range_mm[0] <= self.y_range_mm[1]

        self.object_joint = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_JOINT,
            "b386_object_freejoint",
        )

        assert self.object_joint >= 0

        self.object_qpos_adr = int(
            self.model.jnt_qposadr[self.object_joint]
        )

        self.last_reset_info = {}


    def reset(self, *, seed=None, options=None):

        super().reset(
            seed=seed,
            options=options,
        )

        options = options or {}

        adr = self.object_qpos_adr

        original_qpos = self.data.qpos.copy()

        max_attempts = 100

        fixed_position = "xy_mm" in options

        if fixed_position:
            xy = np.asarray(
                options["xy_mm"],
                dtype=np.float64,
            )

            if xy.shape != (2,) or not np.isfinite(xy).all():
                raise ValueError("INVALID_FIXED_POSITION")

        accepted = False
        rejected_positions = []

        for attempt in range(max_attempts):

            self.data.qpos[:] = original_qpos

            if fixed_position:
                dx_mm = float(xy[0])
                dy_mm = float(xy[1])
            else:
                dx_mm = float(
                    self.np_random.uniform(
                        *self.x_range_mm
                    )
                )

                dy_mm = float(
                    self.np_random.uniform(
                        *self.y_range_mm
                    )
                )

            self.data.qpos[adr] += dx_mm / 1000.0
            self.data.qpos[adr + 1] += dy_mm / 1000.0

            mujoco.mj_forward(
                self.model,
                self.data,
            )

            clearance = self._clearance_mm()

            fixed, moving, table, unexpected = (
                self._contact_state()
            )

            safe = (
                clearance >= -0.5
                and fixed == 0
                and moving == 0
                and unexpected == 0
            )

            if safe:
                accepted = True
                break

            rejected_positions.append([
                dx_mm,
                dy_mm,
            ])

            if fixed_position:
                break

        if not accepted:
            raise RuntimeError(
                "NO_SAFE_INITIAL_POSITION: "
                f"{rejected_positions}"
            )

        self.step_index = 0

        self.initial_object_z = float(
            self.data.xpos[
                self.object_body, 2
            ]
        )

        obs = self._get_obs()

        assert obs.shape == (18,)
        assert np.isfinite(obs).all()

        self.last_reset_info = {
            "dx_mm": dx_mm,
            "dy_mm": dy_mm,
            "clearance_mm": clearance,
            "fixed_contact": fixed,
            "moving_contact": moving,
            "table_contact": table,
            "unexpected_contact": unexpected,
            "attempts": attempt + 1,
            "rejected_positions": rejected_positions,
        }

        return obs, self.last_reset_info.copy()
