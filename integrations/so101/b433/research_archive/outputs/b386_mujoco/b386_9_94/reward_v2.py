import numpy as np


class SO101RewardV2:
    """
    Event-based offline reward evaluator.

    Collision:
        True  = collision detected
        False = collision detector explicitly reported no collision
        None  = collision observation unavailable

    Physical success is intentionally disabled in this version.
    """

    def __init__(self, initial_xyz, target_xy=(0.32, 0.0)):
        self.initial = np.asarray(initial_xyz, dtype=float)
        self.target = np.asarray(target_xy, dtype=float)

        if (
            self.initial.shape != (3,)
            or self.target.shape != (2,)
            or not np.isfinite(self.initial).all()
            or not np.isfinite(self.target).all()
        ):
            raise ValueError("Invalid reward initialization")

        self.initial_distance = max(
            float(np.linalg.norm(
                self.initial[:2] - self.target
            )),
            1e-6,
        )

        self.had_grasp = False
        self.had_lift = False
        self.best_transport_progress = 0.0

    def step(self, object_xyz, dual_contact, collision=None):
        xyz = np.asarray(object_xyz, dtype=float)

        if xyz.shape != (3,) or not np.isfinite(xyz).all():
            raise ValueError("Invalid object_xyz")

        if not isinstance(dual_contact, (bool, np.bool_)):
            raise ValueError("dual_contact must be boolean")

        if collision is not None and not isinstance(
            collision, (bool, np.bool_)
        ):
            raise ValueError("collision must be boolean or None")

        lift_m = max(
            0.0,
            float(xyz[2] - self.initial[2])
        )

        distance = float(
            np.linalg.norm(xyz[:2] - self.target)
        )

        progress = float(np.clip(
            (self.initial_distance - distance)
            / self.initial_distance,
            0.0,
            1.0,
        ))

        grasp_reward = 0.0
        lift_reward = 0.0
        transport_reward = 0.0

        # 首次观察到双侧接触，只奖励一次。
        if dual_contact and not self.had_grasp:
            self.had_grasp = True
            grasp_reward = 0.2

        # 必须在当前夹持状态下越过抬升阈值。
        if (
            dual_contact
            and self.had_grasp
            and lift_m >= 0.02
            and not self.had_lift
        ):
            self.had_lift = True
            lift_reward = 0.5

        # 仅奖励当前夹持且已抬升条件下的新增最佳进度。
        if dual_contact and self.had_lift and lift_m >= 0.02:
            delta = max(
                0.0,
                progress - self.best_transport_progress
            )

            transport_reward = 0.3 * delta

            self.best_transport_progress = max(
                self.best_transport_progress,
                progress,
            )

        if collision is None:
            collision_penalty = None
        else:
            collision_penalty = -1.0 if collision else 0.0

        # 已知奖励分量之和。
        # 当 collision=None 时，这不是完整环境奖励。
        known_reward = (
            grasp_reward
            + lift_reward
            + transport_reward
        )

        if collision_penalty is not None:
            known_reward += collision_penalty

        return {
            "grasp": grasp_reward,
            "lift": lift_reward,
            "transport": transport_reward,
            "collision": collision_penalty,
            "known_reward": float(known_reward),
            "complete_reward_available": collision is not None,
            "physical_success_reward": 0.0,
            "lift_mm": lift_m * 1000,
            "target_distance_mm": distance * 1000,
            "target_progress": progress,
            "best_transport_progress":
                self.best_transport_progress,
        }
