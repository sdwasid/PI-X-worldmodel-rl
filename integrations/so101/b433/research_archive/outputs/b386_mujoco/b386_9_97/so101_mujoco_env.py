import os
from pathlib import Path

import mujoco
import numpy as np


JOINT_NAMES = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
)


class SO101MuJoCoEnv:
    """
    Pure MuJoCo diagnostic environment.

    Action:
        5D normalized arm joint-position increments.

    Observation:
        5 arm joint positions + 3 object coordinates.

    This is NOT the final ACT / Residual PPO environment.
    """

    def __init__(
        self,
        scene,
        frame_skip=7,
        max_steps=359,
    ):
        if os.environ.get("ACTIVE_SCALE") != "0.0":
            raise RuntimeError("ACTIVE_SCALE_MUST_BE_ZERO")

        approval_vars = (
            "SO101_HARDWARE_CONNECT_APPROVED",
            "SO101_HARDWARE_SETUP_APPROVED",
            "SO101_HARDWARE_TORQUE_APPROVED",
            "SO101_HARDWARE_APPROVED",
        )

        if any(os.environ.get(k) for k in approval_vars):
            raise RuntimeError("HARDWARE_APPROVAL_MUST_BE_UNSET")

        self.scene = Path(scene).resolve()

        if not self.scene.is_file():
            raise FileNotFoundError(self.scene)

        self.model = mujoco.MjModel.from_xml_path(
            str(self.scene)
        )
        self.data = mujoco.MjData(self.model)

        self.frame_skip = int(frame_skip)
        self.max_steps = int(max_steps)

        if self.frame_skip <= 0 or self.max_steps <= 0:
            raise ValueError("Invalid environment configuration")

        self.joint_ids = []
        self.qpos_ids = []
        self.actuator_ids = []

        for name in JOINT_NAMES:
            jid = mujoco.mj_name2id(
                self.model,
                mujoco.mjtObj.mjOBJ_JOINT,
                name,
            )
            if jid < 0:
                raise RuntimeError(f"MISSING_JOINT: {name}")

            aid = mujoco.mj_name2id(
                self.model,
                mujoco.mjtObj.mjOBJ_ACTUATOR,
                name,
            )
            if aid < 0:
                raise RuntimeError(f"MISSING_ACTUATOR: {name}")

            if self.model.jnt_type[jid] != (
                mujoco.mjtJoint.mjJNT_HINGE
            ):
                raise RuntimeError(f"NOT_HINGE: {name}")

            # 确认关节与控制器存在直接关联。
            if int(self.model.actuator_trnid[aid, 0]) != jid:
                raise RuntimeError(
                    f"ACTUATOR_JOINT_MISMATCH: {name}"
                )

            self.joint_ids.append(jid)
            self.qpos_ids.append(
                int(self.model.jnt_qposadr[jid])
            )
            self.actuator_ids.append(aid)

        self.qpos_ids = np.asarray(
            self.qpos_ids, dtype=int
        )
        self.actuator_ids = np.asarray(
            self.actuator_ids, dtype=int
        )

        self.joint_limits = self.model.jnt_range[
            self.joint_ids
        ].copy()

        self.ctrl_limits = self.model.actuator_ctrlrange[
            self.actuator_ids
        ].copy()

        self.obj_gid = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_GEOM,
            "b386_object_geom",
        )

        if self.obj_gid < 0:
            raise RuntimeError("MISSING_OBJECT_GEOM")

        self.target_xy = np.array([0.32, 0.0])

        # 每次决策最多允许约0.5度的关节目标增量。
        # 仅作为离线原型限幅，不是实际机器人安全限幅。
        self.max_delta_rad = np.deg2rad(0.5)

        self.reset()

    def _geom_name(self, gid):
        return (
            mujoco.mj_id2name(
                self.model,
                mujoco.mjtObj.mjOBJ_GEOM,
                int(gid),
            )
            or f"geom_{int(gid)}"
        )

    def _body_name(self, gid):
        bid = int(self.model.geom_bodyid[int(gid)])

        return (
            mujoco.mj_id2name(
                self.model,
                mujoco.mjtObj.mjOBJ_BODY,
                bid,
            )
            or f"body_{bid}"
        )

    def _object_xyz(self):
        return self.data.geom_xpos[
            self.obj_gid
        ].copy()

    def _observation(self):
        q = self.data.qpos[self.qpos_ids].copy()
        xyz = self._object_xyz()

        obs = np.concatenate((q, xyz))

        if obs.shape != (8,):
            raise RuntimeError("INVALID_OBSERVATION_SHAPE")

        if not np.isfinite(obs).all():
            raise RuntimeError("NONFINITE_OBSERVATION")

        return obs.astype(np.float32)

    def _contacts(self):
        categories = set()
        object_jaws = set()
        max_penetration = {
            "SUPPORT": 0.0,
            "OBJECT_WALL": 0.0,
            "ROBOT_BIN": 0.0,
        }

        for i in range(self.data.ncon):
            contact = self.data.contact[i]

            if not np.isfinite(contact.dist):
                raise RuntimeError("NONFINITE_CONTACT")

            if contact.dist > 0:
                continue

            g1 = int(contact.geom1)
            g2 = int(contact.geom2)

            n1 = self._geom_name(g1)
            n2 = self._geom_name(g2)

            # 仅根据真实接触识别物体两侧夹爪。
            if self.obj_gid in (g1, g2):
                other = g2 if g1 == self.obj_gid else g1
                object_jaws.add(self._body_name(other))

            bins = [
                n for n in (n1, n2)
                if n.startswith("b386_visual_bin")
            ]

            if len(bins) != 1:
                continue

            bin_name = bins[0]
            other_name = (
                n2 if n1 == bin_name else n1
            )

            if other_name == "b386_object_geom":
                category = (
                    "SUPPORT"
                    if bin_name.endswith("_floor")
                    else "OBJECT_WALL"
                )
            else:
                category = "ROBOT_BIN"

            categories.add(category)

            penetration = max(
                0.0,
                -float(contact.dist) * 1000.0,
            )

            max_penetration[category] = max(
                max_penetration[category],
                penetration,
            )

        dual = (
            "gripper" in object_jaws
            and "moving_jaw_so101_v1" in object_jaws
        )

        return categories, dual, max_penetration

    def reset(self):
        mujoco.mj_resetData(
            self.model,
            self.data,
        )

        # 为关节位置伺服设定当前位置作为初始目标。
        # 其他执行器保持在其控制范围内的默认值。
        self.data.ctrl[:] = np.clip(
            self.data.ctrl,
            self.model.actuator_ctrlrange[:, 0],
            self.model.actuator_ctrlrange[:, 1],
        )

        initial_q = self.data.qpos[
            self.qpos_ids
        ].copy()

        initial_ctrl = np.clip(
            initial_q,
            self.ctrl_limits[:, 0],
            self.ctrl_limits[:, 1],
        )

        self.data.ctrl[
            self.actuator_ids
        ] = initial_ctrl

        mujoco.mj_forward(
            self.model,
            self.data,
        )

        self.steps = 0
        self.had_grasp = False
        self.had_lift = False
        self.best_progress = 0.0

        self.initial_xyz = self._object_xyz()

        self.initial_distance = max(
            float(np.linalg.norm(
                self.initial_xyz[:2]
                - self.target_xy
            )),
            1e-6,
        )

        return self._observation(), {
            "reset": True,
            "scene": str(self.scene),
            "physical_success_verified": False,
        }

    def step(self, action):
        if self.steps >= self.max_steps:
            raise RuntimeError(
                "EPISODE_FINISHED_RESET_REQUIRED"
            )

        action = np.asarray(action, dtype=float)

        if (
            action.shape != (5,)
            or not np.isfinite(action).all()
        ):
            raise ValueError("INVALID_ACTION")

        if np.any(np.abs(action) > 1.0):
            raise ValueError("ACTION_OUT_OF_RANGE")

        current_target = self.data.ctrl[
            self.actuator_ids
        ].copy()

        new_target = np.clip(
            current_target
            + action * self.max_delta_rad,
            self.ctrl_limits[:, 0],
            self.ctrl_limits[:, 1],
        )

        new_target = np.clip(
            new_target,
            self.joint_limits[:, 0],
            self.joint_limits[:, 1],
        )

        self.data.ctrl[
            self.actuator_ids
        ] = new_target

        category_steps = {
            "SUPPORT": 0,
            "OBJECT_WALL": 0,
            "ROBOT_BIN": 0,
        }

        max_penetration = {
            "SUPPORT": 0.0,
            "OBJECT_WALL": 0.0,
            "ROBOT_BIN": 0.0,
        }

        dual_any = False

        for _ in range(self.frame_skip):
            mujoco.mj_step(
                self.model,
                self.data,
            )

            categories, dual, penetration = (
                self._contacts()
            )

            dual_any |= dual

            for category in category_steps:
                if category in categories:
                    category_steps[category] += 1

                max_penetration[category] = max(
                    max_penetration[category],
                    penetration[category],
                )

        self.steps += 1

        obs = self._observation()
        xyz = self._object_xyz()

        grasp_reward = 0.0
        lift_reward = 0.0
        transport_reward = 0.0

        if dual_any and not self.had_grasp:
            self.had_grasp = True
            grasp_reward = 0.2

        lift = max(
            0.0,
            float(xyz[2] - self.initial_xyz[2]),
        )

        if (
            dual_any
            and lift >= 0.02
            and not self.had_lift
        ):
            self.had_lift = True
            lift_reward = 0.5

        target_distance = float(
            np.linalg.norm(
                xyz[:2] - self.target_xy
            )
        )

        progress = float(np.clip(
            (
                self.initial_distance
                - target_distance
            ) / self.initial_distance,
            0.0,
            1.0,
        ))

        if (
            dual_any
            and self.had_lift
            and lift >= 0.02
        ):
            improvement = max(
                0.0,
                progress - self.best_progress,
            )

            transport_reward = 0.3 * improvement

            self.best_progress = max(
                self.best_progress,
                progress,
            )

        # 按一次决策包含的物理步数聚合碰撞惩罚。
        object_wall_penalty = (
            -0.4
            * category_steps["OBJECT_WALL"]
            / self.frame_skip
            / self.max_steps
        )

        robot_bin_penalty = (
            -0.8
            * category_steps["ROBOT_BIN"]
            / self.frame_skip
            / self.max_steps
        )

        reward = float(
            grasp_reward
            + lift_reward
            + transport_reward
            + object_wall_penalty
            + robot_bin_penalty
        )

        if not np.isfinite(reward):
            raise RuntimeError("NONFINITE_REWARD")

        # 当前没有可靠的物理成功检测器，
        # 不提供 success=True 或成功终止奖励。
        terminated = False

        truncated = self.steps >= self.max_steps

        info = {
            "decision_step": self.steps,
            "physics_time_s": float(self.data.time),
            "dual_contact": bool(dual_any),
            "lift_mm": float(lift * 1000),
            "target_progress": progress,
            "collision_steps": category_steps,
            "max_penetration_mm": max_penetration,
            "reward_components": {
                "grasp": grasp_reward,
                "lift": lift_reward,
                "transport": transport_reward,
                "object_wall": object_wall_penalty,
                "robot_bin": robot_bin_penalty,
            },
            "physical_success_verified": False,
        }

        return obs, reward, terminated, truncated, info
