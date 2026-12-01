import os
import sys
from pathlib import Path

import mujoco
import numpy as np

ENV_DIR = Path(__file__).resolve().parents[1] / "b386_9_97"
sys.path.insert(0, str(ENV_DIR))

from so101_mujoco_env import SO101MuJoCoEnv


def validate_action(action, name):
    arr = np.asarray(action, dtype=float)

    if arr.shape != (6,):
        raise ValueError(f"{name}: INVALID_SHAPE")

    if not np.isfinite(arr).all():
        raise ValueError(f"{name}: NONFINITE")

    if np.any(np.abs(arr) > 1.0):
        raise ValueError(f"{name}: OUT_OF_RANGE")

    return arr


class SO101SixDimAdapter:
    """
    Offline 6D MuJoCo action adapter.

    Input:
      base_action:     6D normalized test/base action
      residual_action: 6D normalized candidate residual

    Current fusion:
      final_action = base_action + 0.0 * residual_action

    The interface is NOT connected to ACT inference.
    """

    def __init__(self, scene, frame_skip=7, max_steps=30):
        if os.environ.get("ACTIVE_SCALE") != "0.0":
            raise RuntimeError("ACTIVE_SCALE_MUST_BE_ZERO")

        self.env = SO101MuJoCoEnv(
            scene=scene,
            frame_skip=frame_skip,
            max_steps=max_steps,
        )

        model = self.env.model
        arm_ids = set(self.env.actuator_ids.tolist())

        # 自动识别第六个关节执行器。
        # 不猜测 actuator 名称或下发目标。
        remaining = [
            i for i in range(model.nu)
            if i not in arm_ids
        ]

        joint_actuators = []

        for aid in remaining:
            joint_id = int(model.actuator_trnid[aid, 0])

            if not 0 <= joint_id < model.njnt:
                continue

            if model.jnt_type[joint_id] not in (
                mujoco.mjtJoint.mjJNT_HINGE,
                mujoco.mjtJoint.mjJNT_SLIDE,
            ):
                continue

            joint_actuators.append(aid)

        if len(joint_actuators) != 1:
            raise RuntimeError(
                "GRIPPER_ACTUATOR_NOT_UNAMBIGUOUS: "
                f"remaining={remaining}, "
                f"joint_actuators={joint_actuators}"
            )

        self.gripper_aid = joint_actuators[0]

        self.gripper_joint_id = int(
            model.actuator_trnid[self.gripper_aid, 0]
        )

        self.gripper_name = (
            mujoco.mj_id2name(
                model,
                mujoco.mjtObj.mjOBJ_ACTUATOR,
                self.gripper_aid,
            )
            or f"actuator_{self.gripper_aid}"
        )

        if not bool(model.actuator_ctrllimited[self.gripper_aid]):
            raise RuntimeError(
                "GRIPPER_CONTROL_RANGE_REQUIRED"
            )

        self.gripper_limits = model.actuator_ctrlrange[
            self.gripper_aid
        ].copy()

        if not (
            np.isfinite(self.gripper_limits).all()
            and self.gripper_limits[1] > self.gripper_limits[0]
        ):
            raise RuntimeError("INVALID_GRIPPER_CTRL_RANGE")

        # 本轮仅使用控制范围1%的增量。
        # 不推断该执行器的实际开合方向。
        self.gripper_delta = float(
            0.01 * (
                self.gripper_limits[1]
                - self.gripper_limits[0]
            )
        )

        self.action_dim = 6
        self.observation_dim = 8

    def reset(self):
        return self.env.reset()

    def step(self, base_action, residual_action):
        base = validate_action(
            base_action, "BASE_ACTION"
        )

        residual = validate_action(
            residual_action, "RESIDUAL_ACTION"
        )

        # 当前仍是零激活安全阶段。
        active_scale = 0.0

        final = np.clip(
            base + active_scale * residual,
            -1.0,
            1.0,
        )

        # 先检查episode状态，避免结束后修改控制量。
        if self.env.steps >= self.env.max_steps:
            raise RuntimeError(
                "EPISODE_FINISHED_RESET_REQUIRED"
            )

        current_gripper = float(
            self.env.data.ctrl[self.gripper_aid]
        )

        gripper_target = float(np.clip(
            current_gripper
            + final[5] * self.gripper_delta,
            self.gripper_limits[0],
            self.gripper_limits[1],
        ))

        # 第六维控制夹爪，其余五维复用已验证环境。
        self.env.data.ctrl[
            self.gripper_aid
        ] = gripper_target

        obs, reward, terminated, truncated, info = (
            self.env.step(final[:5])
        )

        info["action_adapter"] = {
            "base_action": base.tolist(),
            "candidate_residual": residual.tolist(),
            "final_action": final.tolist(),
            "active_scale": active_scale,
            "gripper_actuator": self.gripper_name,
            "gripper_target": gripper_target,
            "act_model_inference_used": False,
            "observation_contract_2054_ready": False,
        }

        return obs, reward, terminated, truncated, info
