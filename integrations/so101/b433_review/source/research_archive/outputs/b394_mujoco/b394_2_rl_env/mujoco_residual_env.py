import os
from pathlib import Path

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np


JOINTS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

# Simulation-only limits, in degrees.
RESIDUAL_LIMITS_DEG = np.array(
    [0.5, 2.0, 1.0, 0.5, 0.3, 0.5],
    dtype=np.float64,
)


class SO101MuJoCoResidualEnv(gym.Env):

    metadata = {"render_modes": []}

    def __init__(self):
        super().__init__()

        assert os.environ.get("ACTIVE_SCALE") == "0.0"

        root = Path.cwd()

        scene = (
            root
            / "outputs/b386_mujoco/b386_9_84"
            / "scene_v15_shifted_wall"
            / "scene_b388_1_gap50.xml"
        )

        trajectory = (
            root
            / "outputs/b394_mujoco/b394_2_rl_env"
            / "B394_2_3_BASELINE.npz"
        )

        assert scene.exists()
        assert trajectory.exists()

        self.model = mujoco.MjModel.from_xml_path(
            str(scene)
        )

        self.data = mujoco.MjData(self.model)

        baseline = np.load(trajectory)

        self.controls = baseline["controls"].copy()
        self.initial_qpos = baseline["initial_qpos"].copy()
        self.initial_qvel = baseline["initial_qvel"].copy()
        self.initial_ctrl = baseline["initial_ctrl"].copy()
        self.initial_time = float(
            baseline["initial_time"]
        )

        assert self.controls.shape == (1400, 6)

        self.qids = []

        for name in JOINTS:
            jid = mujoco.mj_name2id(
                self.model,
                mujoco.mjtObj.mjOBJ_JOINT,
                name,
            )

            assert jid >= 0

            self.qids.append(
                int(self.model.jnt_qposadr[jid])
            )

        self.object_body = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_BODY,
            "b386_object",
        )

        self.gripper_body = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_BODY,
            "gripper",
        )

        self.object_geom = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_GEOM,
            "b386_object_geom",
        )

        self.table_geom = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_GEOM,
            "b386_table",
        )

        assert min(
            self.object_body,
            self.gripper_body,
            self.object_geom,
            self.table_geom,
        ) >= 0

        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(6,),
            dtype=np.float32,
        )

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(18,),
            dtype=np.float32,
        )

        self.step_index = 0
        self.initial_object_z = 0.0

    def _clearance_mm(self):
        m = self.model
        d = self.data

        def box_corners(gid):
            center = d.geom_xpos[gid]
            R = d.geom_xmat[gid].reshape(3, 3)
            half = m.geom_size[gid]

            local = np.array([
                [sx * half[0],
                 sy * half[1],
                 sz * half[2]]
                for sx in (-1, 1)
                for sy in (-1, 1)
                for sz in (-1, 1)
            ])

            return center + local @ R.T

        object_min_z = np.min(
            box_corners(self.object_geom)[:, 2]
        )

        table_max_z = np.max(
            box_corners(self.table_geom)[:, 2]
        )

        return float(
            (object_min_z - table_max_z) * 1000.0
        )

    def _contact_state(self):
        d = self.data
        m = self.model

        fixed = 0
        moving = 0
        table = 0
        unexpected = 0

        for contact in d.contact[:d.ncon]:
            if contact.dist > 0:
                continue

            a = int(contact.geom1)
            b = int(contact.geom2)

            if self.object_geom not in (a, b):
                unexpected += 1
                continue

            other = (
                b if a == self.object_geom else a
            )

            if other == self.table_geom:
                table += 1
                continue

            name = (
                mujoco.mj_id2name(
                    m,
                    mujoco.mjtObj.mjOBJ_GEOM,
                    other,
                ) or ""
            )

            if name.startswith("fixed_jaw"):
                fixed += 1

            if name.startswith("moving_jaw"):
                moving += 1

        return fixed, moving, table, unexpected

    def _get_obs(self):
        d = self.data

        qpos = d.qpos[self.qids].copy()

        qvel = []

        for name in JOINTS:
            jid = mujoco.mj_name2id(
                self.model,
                mujoco.mjtObj.mjOBJ_JOINT,
                name,
            )

            adr = int(
                self.model.jnt_dofadr[jid]
            )

            qvel.append(d.qvel[adr])

        qvel = np.asarray(qvel)

        relative = (
            d.xpos[self.object_body]
            - d.xpos[self.gripper_body]
        )

        object_dz_mm = (
            d.xpos[self.object_body, 2]
            - self.initial_object_z
        ) * 1000.0

        clearance_mm = self._clearance_mm()

        progress = (
            self.step_index
            / len(self.controls)
        )

        obs = np.concatenate([
            qpos,
            qvel,
            relative,
            np.array([
                object_dz_mm / 100.0,
                clearance_mm / 100.0,
                progress,
            ]),
        ]).astype(np.float32)

        assert obs.shape == (18,)
        assert np.isfinite(obs).all()

        return obs

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        mujoco.mj_resetData(
            self.model,
            self.data,
        )

        self.data.qpos[:] = self.initial_qpos
        self.data.qvel[:] = self.initial_qvel
        self.data.ctrl[:] = self.initial_ctrl
        self.data.time = self.initial_time

        mujoco.mj_forward(
            self.model,
            self.data,
        )

        self.step_index = 0

        self.initial_object_z = float(
            self.data.xpos[self.object_body, 2]
        )

        return self._get_obs(), {}

    def step(self, action):
        action = np.asarray(
            action,
            dtype=np.float64,
        )

        if action.shape != (6,):
            raise ValueError(
                f"Invalid action shape: {action.shape}"
            )

        if not np.isfinite(action).all():
            raise ValueError(
                "Action contains NaN or Inf"
            )

        action = np.clip(action, -1.0, 1.0)

        base = self.controls[self.step_index]

        residual_deg = (
            action * RESIDUAL_LIMITS_DEG
        )

        residual_rad = np.deg2rad(
            residual_deg
        )

        target = base + residual_rad

        # Clip to actuator control ranges where available.
        for i in range(self.model.nu):
            if self.model.actuator_ctrllimited[i]:
                lo, hi = self.model.actuator_ctrlrange[i]
                target[i] = np.clip(
                    target[i], lo, hi
                )

        self.data.ctrl[:] = target

        mujoco.mj_step(
            self.model,
            self.data,
        )

        self.step_index += 1

        obs = self._get_obs()

        fixed, moving, table, unexpected = (
            self._contact_state()
        )

        object_dz_mm = float(
            (
                self.data.xpos[self.object_body, 2]
                - self.initial_object_z
            ) * 1000.0
        )

        clearance_mm = self._clearance_mm()

        dual = fixed > 0 and moving > 0
        table_free = table == 0

        # Initial experimental reward, not yet validated.
        reward = 0.0

        if dual:
            reward += 0.2

        if object_dz_mm > 5.0:
            reward += 0.3

        if (
            clearance_mm > 5.0
            and table_free
        ):
            reward += 0.5

        if unexpected > 0:
            reward -= 1.0

        reward -= 0.001 * float(
            np.sum(action ** 2)
        )

        terminated = False

        truncated = (
            self.step_index
            >= len(self.controls)
        )

        info = {
            "object_dz_mm": object_dz_mm,
            "clearance_mm": clearance_mm,
            "dual_contact": dual,
            "table_free": table_free,
            "unexpected_contacts": unexpected,
            "step_index": self.step_index,
        }

        return (
            obs,
            float(reward),
            terminated,
            truncated,
            info,
        )

    def close(self):
        pass
