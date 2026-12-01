import os
import numpy as np
import mujoco


NAMES = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)


class SO101ACTActionConverter:
    """
    离线 SO101 示教/ACT 动作目标转换器。

    输入:
        [5个关节角度(度), gripper(0~100)]

    输出:
        MuJoCo 六个位置执行器的绝对控制目标。

    注意:
        Gripper 使用线性候选映射，尚未完成物理标定。
        默认严格拒绝越界动作，不自动裁剪。
    """

    def __init__(self, model):
        if os.environ.get("ACTIVE_SCALE") != "0.0":
            raise RuntimeError("ACTIVE_SCALE_MUST_BE_ZERO")

        self.model = model
        self.actuator_ids = []
        self.ctrl_ranges = []

        for name in NAMES:
            jid = mujoco.mj_name2id(
                model,
                mujoco.mjtObj.mjOBJ_JOINT,
                name,
            )

            aid = mujoco.mj_name2id(
                model,
                mujoco.mjtObj.mjOBJ_ACTUATOR,
                name,
            )

            if jid < 0 or aid < 0:
                raise RuntimeError(
                    f"MISSING_JOINT_OR_ACTUATOR: {name}"
                )

            if int(model.actuator_trnid[aid, 0]) != jid:
                raise RuntimeError(
                    f"ACTUATOR_MAPPING_ERROR: {name}"
                )

            if not bool(model.actuator_ctrllimited[aid]):
                raise RuntimeError(
                    f"ACTUATOR_NOT_LIMITED: {name}"
                )

            self.actuator_ids.append(aid)
            self.ctrl_ranges.append(
                model.actuator_ctrlrange[aid].copy()
            )

        self.actuator_ids = np.asarray(
            self.actuator_ids, dtype=int
        )

        self.ctrl_ranges = np.asarray(
            self.ctrl_ranges, dtype=float
        )

        if not np.isfinite(self.ctrl_ranges).all():
            raise RuntimeError("INVALID_CONTROL_RANGES")

        if np.any(
            self.ctrl_ranges[:, 1]
            <= self.ctrl_ranges[:, 0]
        ):
            raise RuntimeError("INVALID_CONTROL_INTERVAL")

    @staticmethod
    def validate_input(action):
        a = np.asarray(action, dtype=float)

        if a.shape != (6,):
            raise ValueError("ACT_ACTION_SHAPE_MUST_BE_6")

        if not np.isfinite(a).all():
            raise ValueError("NONFINITE_ACT_ACTION")

        if not 0 <= a[5] <= 100:
            raise ValueError("GRIPPER_NOT_IN_0_100")

        return a

    def raw_convert(self, action):
        a = self.validate_input(action)

        result = np.empty(6, dtype=float)

        # 五个关节：角度绝对目标 -> 弧度绝对目标
        result[:5] = np.deg2rad(a[:5])

        # 夹爪：0~100 -> 当前MuJoCo控制区间
        # 此处方向未经物理标定。
        lo, hi = self.ctrl_ranges[5]

        result[5] = lo + (a[5] / 100.0) * (hi - lo)

        return result

    def check_limits(self, controls, tolerance=1e-6):
        controls = np.asarray(controls, dtype=float)

        if controls.shape != (6,):
            raise ValueError("CONTROL_SHAPE_MUST_BE_6")

        if not np.isfinite(controls).all():
            raise ValueError("NONFINITE_CONTROL")

        return (
            (controls >= self.ctrl_ranges[:, 0] - tolerance)
            &
            (controls <= self.ctrl_ranges[:, 1] + tolerance)
        )

    def convert_strict(self, action):
        result = self.raw_convert(action)
        valid = self.check_limits(result)

        if not valid.all():
            bad = [
                NAMES[i]
                for i, ok in enumerate(valid)
                if not ok
            ]

            raise ValueError(
                "MUJOCO_ACTUATOR_OUT_OF_RANGE: "
                + ", ".join(bad)
            )

        return result

    def fuse_zero_active(self, base_action, residual):
        """
        本轮仅验证零激活语义。

        base_action:
            LeRobot绝对目标表示。

        residual:
            六维候选值，仅检查形状和有限性。
            尚未转换成项目正式Residual PPO动作单位。
        """

        base = self.validate_input(base_action)

        residual = np.asarray(
            residual, dtype=float
        )

        if residual.shape != (6,):
            raise ValueError("RESIDUAL_SHAPE_MUST_BE_6")

        if not np.isfinite(residual).all():
            raise ValueError("NONFINITE_RESIDUAL")

        if os.environ.get("ACTIVE_SCALE") != "0.0":
            raise RuntimeError("ACTIVE_SCALE_MUST_BE_ZERO")

        # 零激活时直接返回基础动作，
        # 避免无意义的残差单位混合。
        return base.copy()
