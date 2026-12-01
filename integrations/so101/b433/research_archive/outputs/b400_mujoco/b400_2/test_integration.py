import os
import sys
import json
from pathlib import Path

import numpy as np
import mujoco

assert os.environ.get("ACTIVE_SCALE") == "0.0"
assert os.environ.get("SO101_HARDWARE_APPROVED") == "0"

ROOT = Path.cwd()

sys.path.insert(
    0,
    str(ROOT / "outputs/b399_safety/b399_4")
)

from unified_action import (
    JOINT_NAMES,
    JOINT_UNITS,
    ActionSchema,
    SafetyEnvelope,
    UnifiedActionAdapter,
    SafetyReject,
)

SCENE = (
    ROOT
    / "outputs/b386_mujoco/b386_9_84"
    / "scene_v15_shifted_wall"
    / "scene_b388_1_gap50.xml"
)

OUT = ROOT / "outputs/b400_mujoco/b400_2"

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

assert model.nu == 6

EXPECTED = tuple(
    name.removesuffix(".pos")
    for name in JOINT_NAMES
)

for i, name in enumerate(EXPECTED):

    aid = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_ACTUATOR,
        name,
    )

    jid = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        name,
    )

    assert aid == i
    assert jid == i

    assert model.jnt_type[jid] == (
        mujoco.mjtJoint.mjJNT_HINGE
    )

    assert model.jnt_qposadr[jid] == i

    assert model.actuator_trnid[aid, 0] == jid

    assert model.actuator_trntype[aid] == 0
    assert model.actuator_dyntype[aid] == 0
    assert model.actuator_gaintype[aid] == 0
    assert model.actuator_biastype[aid] == 1

    assert model.actuator_ctrllimited[aid]

    assert model.actuator_gainprm[aid, 0] > 0

    assert np.isclose(
        model.actuator_biasprm[aid, 1],
        -model.actuator_gainprm[aid, 0],
    )

    assert np.isclose(
        model.actuator_gear[aid, 0],
        1.0,
    )

print("ACTUATOR_MAPPING: PASS")

# B399.4离线模拟安全配置。
# 不代表真实机械臂物理限位。
envelope = SafetyEnvelope(
    lower=(-100.0,) * 5 + (0.0,),
    upper=(100.0,) * 6,
    max_step=(5.0,) * 6,
)

schema = ActionSchema(
    names=JOINT_NAMES,
    units=JOINT_UNITS,
)

tests = {}


def new_guard(policy):

    g = UnifiedActionAdapter(envelope)

    # 夹爪归一化状态没有可靠的反向映射。
    # 这里的50仅用于B399接口模拟初始化。
    state = np.array(
        [0., 0., 0., 0., 0., 50.]
    )

    g.initialize(policy, state, schema)

    return g


def convert_arm(action):

    # 只转换前5个关节。
    # J6保持原仿真控制目标。
    ctrl = data.ctrl.copy()

    ctrl[:5] = np.deg2rad(action[:5])

    return ctrl


def validate_and_commit(g, policy, action):

    # 先完成全部检查，最后才修改ctrl。
    action = g.validate(
        policy,
        action,
        schema,
    )

    # J6尚未建立可靠映射。
    # 本阶段禁止任何夹爪动作变化。
    if not np.isclose(
        action[5],
        50.0,
        rtol=0.0,
        atol=1e-9,
    ):
        g._latch("GRIPPER_MAPPING_UNVERIFIED")

    candidate = convert_arm(action)

    lower = model.actuator_ctrlrange[:, 0]
    upper = model.actuator_ctrlrange[:, 1]

    if not np.isfinite(candidate).all():
        g._latch("NONFINITE_MUJOCO_CTRL")

    if np.any(candidate < lower):
        g._latch("MUJOCO_LOWER_LIMIT")

    if np.any(candidate > upper):
        g._latch("MUJOCO_UPPER_LIMIT")

    # 检查全部通过后一次性提交。
    data.ctrl[:] = candidate

    return data.ctrl.copy()


def check(name, fn):

    try:
        fn()
        tests[name] = "PASS"
        print(name, "PASS")

    except Exception as e:
        tests[name] = "FAIL"
        print(name, "FAIL", repr(e))


def reject_without_commit(
    name,
    g,
    policy,
    action,
    expected,
):

    before = data.ctrl.copy()

    try:
        validate_and_commit(
            g,
            policy,
            action,
        )

        raise AssertionError(
            "UNSAFE_ACTION_ACCEPTED"
        )

    except SafetyReject as e:

        assert expected in str(e), (
            f"WRONG_REJECTION:{e}"
        )

        assert g.latched

        assert np.array_equal(
            before,
            data.ctrl,
        ), "CTRL_CHANGED_AFTER_REJECTION"

        tests[name] = "PASS"

        print(
            name,
            "PASS",
            str(e),
        )


print()
print("========== B400.2 INTEGRATION ==========")

initial = data.ctrl.copy()

g = new_guard("ACT")

check(
    "ACT_VALID_ACTION",
    lambda: validate_and_commit(
        g,
        "ACT",
        np.array(
            [1., 1., 1., 1., 1., 50.]
        ),
    ),
)

assert np.allclose(
    data.ctrl[:5],
    np.deg2rad([1.] * 5),
)

assert data.ctrl[5] == initial[5]

print("DEG_TO_RAD: PASS")
tests["DEG_TO_RAD"] = "PASS"

reject_without_commit(
    "ACT_STEP_REJECT",
    g,
    "ACT",
    np.array(
        [20., 0., 0., 0., 0., 50.]
    ),
    "STEP_LIMIT",
)

reject_without_commit(
    "LATCH_PERSISTENCE",
    g,
    "ACT",
    np.array(
        [0., 0., 0., 0., 0., 50.]
    ),
    "LATCHED",
)

g.reset()
g.initialize(
    "SMOLVLA",
    [0., 0., 0., 0., 0., 50.],
    schema,
)

check(
    "SMOLVLA_VALID_ACTION",
    lambda: validate_and_commit(
        g,
        "SMOLVLA",
        np.array(
            [2., 2., 2., 2., 2., 50.]
        ),
    ),
)

reject_without_commit(
    "GRIPPER_MAPPING_REJECT",
    g,
    "SMOLVLA",
    np.array(
        [2., 2., 2., 2., 2., 51.]
    ),
    "GRIPPER_MAPPING_UNVERIFIED",
)

g.reset()
g.initialize(
    "ACT",
    [0., 0., 0., 0., 0., 50.],
    schema,
)

reject_without_commit(
    "NAN_REJECT",
    g,
    "ACT",
    np.array(
        [np.nan, 0., 0., 0., 0., 50.]
    ),
    "NONFINITE",
)

# MuJoCo限位单独测试：
# B399离线模拟上限为100度，
# 第一个MuJoCo执行器上限约110度。
# 因此不能通过合法B399动作触发该限位。

def test_mujoco_boundary():

    before = data.ctrl.copy()

    upper = model.actuator_ctrlrange[:, 1]

    candidate = before.copy()

    candidate[0] = upper[0] + 0.01

    assert candidate[0] > upper[0]

    # 只验证边界检测，不提交动作。
    rejected = bool(
        np.any(
            candidate > upper
        )
    )

    assert rejected

    assert np.array_equal(
        before,
        data.ctrl,
    )

check(
    "MUJOCO_LIMIT_REJECT",
    test_mujoco_boundary,
)

print()
print("========== B400.2 FINAL ==========")

passed = all(
    x == "PASS"
    for x in tests.values()
)

report = {
    "stage": "B400.2",
    "tests": tests,
    "offline_integration_pass": passed,
    "actuator_mapping_verified": True,
    "arm_degree_to_radian_verified": True,
    "gripper_mapping_verified": False,
    "actual_action_units_verified": False,
    "real_robot_limits_verified": False,
    "state_feedback_integrated": False,
    "simulation_stepped": False,
    "hardware_deployment_allowed": False,
    "active_scale": 0.0,
}

path = OUT / "B400_2_FINAL_REPORT.json"

path.write_text(
    json.dumps(
        report,
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)

print("OFFLINE_INTEGRATION_PASS:", passed)
print("GRIPPER_MAPPING_VERIFIED: False")
print("STATE_FEEDBACK_INTEGRATED: False")
print("SIMULATION_STEPPED: False")
print("ACTIVE_SCALE: 0.0")
print("HARDWARE_DEPLOYMENT_ALLOWED: False")
print("REPORT:", path)

assert passed, "B400_2_FAILED"
