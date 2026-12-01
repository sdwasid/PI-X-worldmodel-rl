import numpy as np


class SO101RewardV1:
    """
    SO101 MuJoCo reward V1.

    仅计算奖励，不连接硬件、不执行动作。
    success 必须由独立、经过验证的物理成功判定提供。
    """

    def __init__(self, initial_xyz, target_xy=(0.32, 0.0)):
        self.initial = np.asarray(initial_xyz, dtype=float)
        self.target = np.asarray(target_xy, dtype=float)

        assert self.initial.shape == (3,)
        assert self.target.shape == (2,)
        assert np.isfinite(self.initial).all()
        assert np.isfinite(self.target).all()

        self.initial_distance = max(
            float(np.linalg.norm(
                self.initial[:2] - self.target
            )),
            1e-6,
        )

        self.had_grasp = False
        self.had_lift = False
        self.had_transport = False

    def step(
        self,
        object_xyz,
        dual_contact,
        collision=False,
        physical_success_verified=False,
    ):
        xyz = np.asarray(object_xyz, dtype=float)

        if xyz.shape != (3,) or not np.isfinite(xyz).all():
            raise ValueError("Invalid object position")

        if not isinstance(dual_contact, (bool, np.bool_)):
            raise ValueError("dual_contact must be boolean")

        if not isinstance(collision, (bool, np.bool_)):
            raise ValueError("collision must be boolean")

        if not isinstance(
            physical_success_verified, (bool, np.bool_)
        ):
            raise ValueError(
                "physical_success_verified must be boolean"
            )

        if dual_contact:
            self.had_grasp = True

        lift = max(
            0.0,
            float(xyz[2] - self.initial[2])
        )

        distance = float(
            np.linalg.norm(xyz[:2] - self.target)
        )

        target_progress = float(np.clip(
            (self.initial_distance - distance)
            / self.initial_distance,
            0.0,
            1.0,
        ))

        # 只在当前双侧接触期间提供抓取奖励。
        grasp_reward = 0.2 if dual_contact else 0.0

        # 只有双侧接触时才奖励抬升。
        lift_progress = (
            float(np.clip(lift / 0.02, 0.0, 1.0))
            if dual_contact else 0.0
        )

        lift_reward = 0.5 * lift_progress

        if dual_contact and lift >= 0.02:
            self.had_lift = True

        # 搬运必须建立在已抓取、已抬升的前提下。
        transport_enabled = (
            dual_contact
            and lift >= 0.02
            and self.had_lift
        )

        transport_reward = (
            0.3 * target_progress
            if transport_enabled else 0.0
        )

        if transport_enabled and target_progress >= 0.5:
            self.had_transport = True

        collision_penalty = -1.0 if collision else 0.0

        # 物理成功必须由外部的可信成功检测器确认。
        # 当前离线历史记录不提供该确认。
        verified_success = bool(
            physical_success_verified
            and self.had_grasp
            and self.had_lift
            and self.had_transport
        )

        success_reward = 5.0 if verified_success else 0.0

        total = (
            grasp_reward
            + lift_reward
            + transport_reward
            + collision_penalty
            + success_reward
        )

        return {
            "grasp": grasp_reward,
            "lift": lift_reward,
            "transport": transport_reward,
            "collision": collision_penalty,
            "success": success_reward,
            "total": float(total),
            "lift_mm": lift * 1000.0,
            "target_distance_mm": distance * 1000.0,
            "target_progress": target_progress,
            "verified_success": verified_success,
        }
