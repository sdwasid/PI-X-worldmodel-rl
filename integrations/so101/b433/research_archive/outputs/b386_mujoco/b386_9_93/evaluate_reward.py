import csv
import json
from pathlib import Path

import numpy as np

from reward_v1 import SO101RewardV1

ROOT = Path("outputs/b386_mujoco")
OUT = ROOT / "b386_9_93"

FILES = {
    "V12": ROOT / "b386_9_72/joint_tracking_report.json",
    "V13": ROOT / "b386_9_81/joint_tracking_report.json",
    "V15": ROOT / "b386_9_84/joint_tracking_report.json",
}


def has_dual_contact(record):
    names = {
        c.get("body")
        for c in record.get("object_contacts", [])
        if isinstance(c, dict)
    }

    return (
        "gripper" in names
        and "moving_jaw_so101_v1" in names
    )


def evaluate(name, path):
    records = json.loads(
        path.read_text(encoding="utf-8")
    )["records"]

    assert len(records) == 359, name

    initial = records[0]["object_xyz"]
    evaluator = SO101RewardV1(initial)

    rows = []

    for frame, record in enumerate(records):
        xyz = record["object_xyz"]
        dual = has_dual_contact(record)

        # 旧日志没有逐步容器碰撞数据。
        # 不允许把“未记录”错误解释为“无碰撞”。
        #
        # 此处 collision=False 仅用于评估不含碰撞项的
        # 已知奖励分量，不能作为完整总奖励的物理评测。
        result = evaluator.step(
            object_xyz=xyz,
            dual_contact=dual,
            collision=False,
            physical_success_verified=False,
        )

        rows.append({
            "frame": frame,
            "dual_contact": int(dual),
            **result,
        })

    csv_path = OUT / f"{name.lower()}_reward_trace.csv"

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=rows[0].keys(),
        )
        writer.writeheader()
        writer.writerows(rows)

    totals = np.asarray(
        [r["total"] for r in rows],
        dtype=float,
    )

    assert np.isfinite(totals).all()

    summary = {
        "frames": len(rows),
        "dual_contact_frames": sum(
            r["dual_contact"] for r in rows
        ),
        "grasp_reward_sum": sum(
            r["grasp"] for r in rows
        ),
        "lift_reward_sum": sum(
            r["lift"] for r in rows
        ),
        "transport_reward_sum": sum(
            r["transport"] for r in rows
        ),
        "diagnostic_reward_sum_without_collision":
            float(totals.sum()),
        "max_step_reward": float(totals.max()),
        "verified_success_frames": sum(
            r["verified_success"] for r in rows
        ),
        "collision_penalty_evaluated": False,
        "physical_success_verified": False,
        "csv": str(csv_path),
    }

    return summary


def run_tests():
    origin = [0.2728, 0.1656, 0.0525]

    # 测试1：没有抓取，仅移动到目标，不应获得搬运奖励。
    reward = SO101RewardV1(origin)
    r = reward.step(
        [0.32, 0.0, 0.0525],
        dual_contact=False,
    )
    assert r["grasp"] == 0
    assert r["lift"] == 0
    assert r["transport"] == 0
    assert not r["verified_success"]

    # 测试2：正常抓取和抬升能够获得奖励。
    reward = SO101RewardV1(origin)
    r = reward.step(origin, dual_contact=True)
    assert r["grasp"] > 0
    assert r["lift"] == 0

    r = reward.step(
        [0.2728, 0.1656, 0.0825],
        dual_contact=True,
    )
    assert r["lift"] > 0

    # 测试3：向目标搬运能够获得正向奖励。
    r = reward.step(
        [0.32, 0.02, 0.0825],
        dual_contact=True,
    )
    assert r["transport"] > 0

    # 测试4：碰撞必须产生负奖励。
    r_collision = reward.step(
        [0.32, 0.02, 0.0825],
        dual_contact=True,
        collision=True,
    )

    r_no_collision = reward.step(
        [0.32, 0.02, 0.0825],
        dual_contact=True,
        collision=False,
    )

    assert np.isclose(
        r_collision["total"] - r_no_collision["total"],
        -1.0,
    )

    # 测试5：到达目标但未验证物理成功，不能给成功奖励。
    r = reward.step(
        [0.32, 0.0, 0.0525],
        dual_contact=False,
        physical_success_verified=False,
    )

    assert r["success"] == 0
    assert not r["verified_success"]

    # 测试6：非法观测必须拒绝。
    try:
        reward.step([float("nan"), 0, 0], True)
        raise AssertionError("NaN was accepted")
    except ValueError:
        pass

    print("REWARD_UNIT_TESTS: 6/6 PASS")


if __name__ == "__main__":
    run_tests()

    print("\n========== B386.9.93 REWARD EVALUATION ==========")

    results = {}

    for name, path in FILES.items():
        assert path.is_file(), path

        result = evaluate(name, path)
        results[name] = result

        print(f"\n===== {name} =====")

        for key, value in result.items():
            if key != "csv":
                print(key.upper(), ":", round(value, 6)
                      if isinstance(value, float) else value)

    report = {
        "stage": "B386.9.93",
        "reward_version": "V1",
        "results": results,
        "reward_is_training_ready": False,
        "reason": (
            "Historical traces lack per-step collision observations "
            "and independently validated physical placement success."
        ),
        "physical_success_verified": False,
        "ppo_training": False,
        "real_robot_connection": False,
        "active_scale": 0.0,
    }

    path = OUT / "reward_v1_comparison.json"

    path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\n========== FINAL VERDICT ==========")
    print("REWARD_FUNCTION_IMPLEMENTED: YES")
    print("REWARD_UNIT_TESTS: PASS")
    print("OFFLINE_REWARD_EVALUATION: COMPLETE")
    print("COLLISION_REWARD_HISTORICALLY_VERIFIED: NO")
    print("PHYSICAL_SUCCESS_REWARD_VERIFIED: NO")
    print("REWARD_TRAINING_READY: NO")
    print("PPO_TRAINING: NO")
    print("REAL_ROBOT_CONNECTION: NO")
    print("TORQUE_ENABLE: NO")
    print("ACTIVE_SCALE: 0.0")
    print("REPORT:", path)
    print("B386_9_93_COMPLETE")
