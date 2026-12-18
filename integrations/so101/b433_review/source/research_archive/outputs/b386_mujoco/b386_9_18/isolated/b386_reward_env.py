"""B386: MuJoCo-only physical reward environment.

No LeRobot robot imports, serial access, or real hardware control.
This is an intermediate physics-state environment, not the final
2054-dimensional camera observation interface.
"""

import os
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces


SCENE = (
    Path.home()
    / "mujoco_menagerie/robotstudio_so101/scene_b386_pick_place.xml"
)

JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)


class B386RewardEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, max_steps=120, sim_residual_scale=0.015):
        super().__init__()

        if os.environ.get("ACTIVE_SCALE") != "0.0":
            raise RuntimeError("HARDWARE_ACTIVE_SCALE_MUST_BE_ZERO")

        if not SCENE.is_file():
            raise FileNotFoundError(SCENE)

        self.model = mujoco.MjModel.from_xml_path(str(SCENE))
        self.data = mujoco.MjData(self.model)

        if self.model.nu != 6:
            raise RuntimeError("EXPECTED_SIX_ACTUATORS")

        self.object_id = self._id(
            mujoco.mjtObj.mjOBJ_BODY, "b386_object"
        )
        self.object_geom = self._id(
            mujoco.mjtObj.mjOBJ_GEOM, "b386_object_geom"
        )
        self.gripper_id = self._id(
            mujoco.mjtObj.mjOBJ_SITE, "gripperframe"
        )
        self.target_id = self._id(
            mujoco.mjtObj.mjOBJ_SITE, "b386_target"
        )

        self.joint_qpos = []
        self.actuator_ids = []

        for name in JOINTS:
            jid = self._id(mujoco.mjtObj.mjOBJ_JOINT, name)
            aid = self._id(mujoco.mjtObj.mjOBJ_ACTUATOR, name)

            self.joint_qpos.append(int(self.model.jnt_qposadr[jid]))
            self.actuator_ids.append(aid)

        self.fixed_geoms = self._geom_ids("fixed_jaw_")
        self.moving_geoms = self._geom_ids("moving_jaw_")

        if not self.fixed_geoms or not self.moving_geoms:
            raise RuntimeError("GRIPPER_COLLISION_GEOMS_MISSING")

        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(6,), dtype=np.float32
        )

        # 物理状态观测；尚未接入双摄像头 2054 维观测。
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(22,),
            dtype=np.float32,
        )

        self.max_steps = int(max_steps)
        self.sim_residual_scale = float(sim_residual_scale)

        if not (0.0 < self.sim_residual_scale <= 0.02):
            raise ValueError("INVALID_SIM_RESIDUAL_SCALE")

        self.step_count = 0
        self.ever_lifted = False
        self.stable_count = 0

    def _id(self, kind, name):
        result = mujoco.mj_name2id(self.model, kind, name)
        if result < 0:
            raise RuntimeError(f"MODEL_NAME_MISSING: {name}")
        return int(result)

    def _geom_ids(self, prefix):
        result = set()

        for i in range(self.model.ngeom):
            name = mujoco.mj_id2name(
                self.model, mujoco.mjtObj.mjOBJ_GEOM, i
            )
            if name and name.startswith(prefix):
                result.add(i)

        return result

    def _contacts(self):
        fixed = False
        moving = False

        for i in range(self.data.ncon):
            c = self.data.contact[i]
            pair = {int(c.geom1), int(c.geom2)}

            if self.object_geom not in pair:
                continue

            other = next(x for x in pair if x != self.object_geom)

            if other in self.fixed_geoms:
                fixed = True
            if other in self.moving_geoms:
                moving = True

        return fixed, moving

    def _state(self):
        obj = self.data.xpos[self.object_id].copy()
        grip = self.data.site_xpos[self.gripper_id].copy()
        target = self.data.site_xpos[self.target_id].copy()
        fixed, moving = self._contacts()

        return obj, grip, target, fixed, moving

    def _obs(self):
        obj, grip, target, fixed, moving = self._state()

        result = np.concatenate([
            self.data.qpos[self.joint_qpos],
            obj,
            grip,
            target,
            obj - grip,
            np.array([
                float(self.ever_lifted),
                float(fixed),
                float(moving),
                self.step_count / self.max_steps,
            ]),
        ]).astype(np.float32)

        assert result.shape == (22,)
        assert np.isfinite(result).all()

        return result

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

        self.step_count = 0
        self.ever_lifted = False
        self.stable_count = 0

        # 以当前关节位置初始化位置控制器。
        q = self.data.qpos[self.joint_qpos].copy()

        for i, aid in enumerate(self.actuator_ids):
            low, high = self.model.actuator_ctrlrange[aid]
            self.data.ctrl[aid] = np.clip(q[i], low, high)

        # 让物体先稳定落到桌面。
        for _ in range(100):
            mujoco.mj_step(self.model, self.data)

        if not np.isfinite(self.data.qpos).all():
            raise RuntimeError("NONFINITE_RESET_STATE")

        return self._obs(), {"simulation_only": True}

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)

        if action.shape != (6,) or not np.isfinite(action).all():
            raise ValueError("INVALID_RESIDUAL_ACTION")

        if not self.action_space.contains(action):
            raise ValueError("RESIDUAL_OUT_OF_RANGE")

        old_obj, old_grip, _, _, _ = self._state()
        old_distance = float(np.linalg.norm(old_obj - old_grip))
        old_height = float(old_obj[2])

        # 仅在 MuJoCo 内执行增量位置控制。
        # 不调用原有真实机械臂控制函数。
        for i, aid in enumerate(self.actuator_ids):
            low, high = self.model.actuator_ctrlrange[aid]

            target = (
                float(self.data.ctrl[aid])
                + float(action[i]) * self.sim_residual_scale
            )

            self.data.ctrl[aid] = np.clip(target, low, high)

        for _ in range((7, 7, 6)[self.step_count % 3]):
            mujoco.mj_step(self.model, self.data)

        if (
            not np.isfinite(self.data.qpos).all()
            or not np.isfinite(self.data.qvel).all()
        ):
            raise RuntimeError("NONFINITE_SIMULATION_STATE")

        self.step_count += 1

        obj, grip, target, fixed, moving = self._state()

        distance = float(np.linalg.norm(obj - grip))
        target_xy = float(np.linalg.norm(obj[:2] - target[:2]))

        # 接近奖励：按距离改善计算。
        approach_reward = 2.0 * (old_distance - distance)

        # 夹持接触：必须同时接触固定夹爪与活动夹爪。
        dual_contact = fixed and moving
        contact_reward = 0.02 if dual_contact else 0.0

        # 抬升奖励：物体真实高度发生变化。
        height_gain = float(obj[2] - old_height)
        lift_reward = 3.0 * max(0.0, height_gain)

        # 抬升阈值相对桌面上的初始物体高度。
        if float(obj[2]) > 0.16 and dual_contact:
            self.ever_lifted = True

        # 只有曾被抬升，才提供放置方向的密集奖励。
        place_reward = (
            -0.05 * target_xy if self.ever_lifted else 0.0
        )

        # 物体到达目标区域并稳定停留、夹爪已脱离。
        placed = (
            self.ever_lifted
            and target_xy < 0.035
            and abs(float(obj[2]) - 0.12) < 0.015
            and not fixed
            and not moving
        )

        self.stable_count = (
            self.stable_count + 1 if placed else 0
        )

        success = self.stable_count >= 10

        success_reward = 5.0 if success else 0.0
        action_penalty = 0.001 * float(np.sum(action ** 2))

        reward = (
            approach_reward
            + contact_reward
            + lift_reward
            + place_reward
            + success_reward
            - action_penalty
        )

        terminated = bool(success)
        truncated = bool(
            self.step_count >= self.max_steps and not terminated
        )

        info = {
            "success": bool(success),
            "dual_contact": bool(dual_contact),
            "ever_lifted": bool(self.ever_lifted),
            "object_height": float(obj[2]),
            "gripper_distance": distance,
            "target_xy_distance": target_xy,
            "approach_reward": float(approach_reward),
            "contact_reward": float(contact_reward),
            "lift_reward": float(lift_reward),
            "place_reward": float(place_reward),
            "success_reward": float(success_reward),
            "action_penalty": float(action_penalty),
            "simulation_only": True,
        }

        return (
            self._obs(),
            float(reward),
            terminated,
            truncated,
            info,
        )


if __name__ == "__main__":
    print("========== B386.5.1 REWARD ENV SMOKE ==========")

    env = B386RewardEnv(max_steps=20)

    for name, action in (
        ("ZERO_RESIDUAL", np.zeros(6, dtype=np.float32)),
        ("SMALL_SIM_RESIDUAL", np.array(
            [0.2, 0, 0, 0, 0, 0], dtype=np.float32
        )),
    ):
        obs, info = env.reset(seed=42)
        total_reward = 0.0

        for _ in range(20):
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward

            if terminated or truncated:
                break

        print(
            name,
            "reward=", round(total_reward, 6),
            "height=", round(info["object_height"], 6),
            "distance=", round(info["gripper_distance"], 6),
            "success=", info["success"],
        )

        assert obs.shape == (22,)
        assert np.isfinite(total_reward)

    env.close()

    print("ACTIVE_SCALE:", os.environ["ACTIVE_SCALE"])
    print("B386_5_1_REWARD_ENV_SMOKE_PASS")
