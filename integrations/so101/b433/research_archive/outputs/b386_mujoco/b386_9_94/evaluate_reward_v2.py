import csv
import json
from pathlib import Path

import numpy as np

from reward_v2 import SO101RewardV2

ROOT = Path("outputs/b386_mujoco")
OUT = ROOT / "b386_9_94"

PATHS = {
    "V12": ROOT / "b386_9_72/joint_tracking_report.json",
    "V13": ROOT / "b386_9_81/joint_tracking_report.json",
    "V15": ROOT / "b386_9_84/joint_tracking_report.json",
}


def dual_contact(record):
    names = {
        c.get("body")
        for c in record.get("object_contacts", [])
        if isinstance(c, dict)
    }

    return (
        "gripper" in names
        and "moving_jaw_so101_v1" in names
    )


def run_tests():
    initial = [0.2728, 0.1656, 0.0525]

    # 1. 没有抓取，不能得到抓取/搬运奖励。
    reward = SO101RewardV2(initial)
    r = reward.step([0.32, 0.0, 0.0525], False)

    assert r["grasp"] == 0
    assert r["lift"] == 0
    assert r["transport"] == 0

    # 2. 首次接触给一次抓取奖励。
    reward = SO101RewardV2(initial)
    r = reward.step(initial, True)

    assert r["grasp"] == 0.2

    # 3. 重复接触100帧，不能重复刷抓取奖励。
    for _ in range(100):
        r = reward.step(initial, True)
        assert r["grasp"] == 0
        assert r["lift"] == 0
        assert r["transport"] == 0

    # 4. 抬升超过20mm，只奖励一次。
    raised = [0.2728, 0.1656, 0.0825]

    r = reward.step(raised, True)
    assert r["lift"] == 0.5

    for _ in range(100):
        r = reward.step(raised, True)
        assert r["lift"] == 0

    # 5. 向目标取得新进度，奖励为正。
    toward_target = [0.30, 0.06, 0.0825]

    r = reward.step(toward_target, True)
    assert r["transport"] > 0

    # 6. 保持同一位置，不能重复刷搬运奖励。
    for _ in range(100):
        r = reward.step(toward_target, True)
        assert r["transport"] == 0

    # 7. 后退再回到原进度，不能重复刷奖励。
    reward.step(raised, True)
    r = reward.step(toward_target, True)

    assert r["transport"] == 0

    # 8. 失去夹持之后，不能继续赚取搬运奖励。
    r = reward.step([0.32, 0.0, 0.0825], False)

    assert r["transport"] == 0

    # 9. 缺少碰撞数据时，不能伪装为无碰撞。
    r = reward.step(initial, False, collision=None)

    assert r["collision"] is None
    assert not r["complete_reward_available"]

    # 10. 已知碰撞必须产生惩罚。
    r = reward.step(initial, False, collision=True)

    assert r["collision"] == -1.0
    assert r["complete_reward_available"]

    # 11. 不允许无效观测进入奖励计算。
    try:
        reward.step([float("nan"), 0, 0], True)
        raise AssertionError("NaN accepted")
    except ValueError:
        pass

    # 12. 离线历史轨迹不能自行产生成功奖励。
    assert r["physical_success_reward"] == 0

    print("REWARD_V2_UNIT_TESTS: 12/12 PASS")


def evaluate(name, path):
    records = json.loads(
        path.read_text(encoding="utf-8")
    )["records"]

    assert len(records) == 359

    reward = SO101RewardV2(records[0]["object_xyz"])

    rows = []

    for frame, record in enumerate(records):
        r = reward.step(
            object_xyz=record["object_xyz"],
            dual_contact=dual_contact(record),
            collision=None,
        )

        rows.append({
            "frame": frame,
            "dual_contact": int(dual_contact(record)),
            **r,
        })

    csv_path = OUT / f"{name.lower()}_reward_v2.csv"

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)

    def total(key):
        return float(sum(row[key] for row in rows))

    summary = {
        "frames": len(rows),
        "dual_contact_frames": sum(
            row["dual_contact"] for row in rows
        ),
        "grasp_reward": total("grasp"),
        "lift_reward": total("lift"),
        "transport_reward": total("transport"),
        "known_reward_sum_without_collision":
            total("known_reward"),
        "physical_success_reward":
            total("physical_success_reward"),
        "collision_observations_available": False,
        "complete_environment_reward_available": False,
        "best_transport_progress":
            reward.best_transport_progress,
        "trace": str(csv_path),
    }

    return summary


if __name__ == "__main__":
    run_tests()

    print("\n========== B386.9.94 REWARD V2 ==========")

    results = {}

    for name, path in PATHS.items():
        assert path.is_file(), path

        results[name] = evaluate(name, path)

        print(f"\n===== {name} =====")
        for key, value in results[name].items():
            if key != "trace":
                print(key.upper(), ":", value)

    report = {
        "stage": "B386.9.94",
        "version": "event_based_reward_v2",
        "results": results,
        "repeated_grasp_reward_disabled": True,
        "repeated_lift_reward_disabled": True,
        "repeated_transport_reward_disabled": True,
        "collision_data_available": False,
        "physical_success_verified": False,
        "training_ready": False,
        "ppo_training": False,
        "real_robot_connection": False,
        "active_scale": 0.0,
    }

    output = OUT / "reward_v2_comparison.json"

    output.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\n========== FINAL VERDICT ==========")
    print("REWARD_V2_IMPLEMENTED: YES")
    print("REWARD_V2_UNIT_TESTS: PASS")
    print("REPEATED_REWARD_PROTECTION: PASS")
    print("OFFLINE_COMPARISON: COMPLETE")
    print("PHYSICAL_SUCCESS_VERIFIED: NO")
    print("FULL_COLLISION_REWARD_AVAILABLE: NO")
    print("PPO_TRAINING_READY: NO")
    print("PPO_TRAINING: NO")
    print("REAL_ROBOT_CONNECTION: NO")
    print("TORQUE_ENABLE: NO")
    print("ACTIVE_SCALE: 0.0")
    print("REPORT:", output)
    print("B386_9_94_COMPLETE")
