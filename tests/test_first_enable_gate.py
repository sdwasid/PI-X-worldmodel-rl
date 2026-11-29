import pytest

import so101_residual.first_enable_gate as gate_module

from so101_residual.first_enable_gate import FirstEnableGate, State


JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)

# Synthetic limits for offline testing only.
# These are NOT real robot safety limits.
LIMITS = {joint: (-100.0, 100.0) for joint in JOINTS}


def make_gate():
    return FirstEnableGate(
        expected_joints=JOINTS,
        joint_limits=LIMITS,
        max_feedback_age_s=0.2,
    )


def positions():
    return {
        joint: float(i)
        for i, joint in enumerate(JOINTS)
    }


def _validate(gate, positions):
    gate.validate_positions(
        positions,
        observed_at=gate_module.monotonic(),
    )


def _verify(gate, feedback):
    gate.verify_sync(
        feedback,
        observed_at=gate_module.monotonic(),
    )


def test_default_blocked():
    assert make_gate().state == State.BLOCKED


def test_valid_sequence():
    g = make_gate()
    p = positions()

    _validate(g, p)
    g.sync_target(p)
    _verify(g, p)

    assert g.ready_for_review()


def test_wrong_joint_set_rejected():
    g = make_gate()

    with pytest.raises(ValueError):
        _validate(g, {"shoulder_pan": 0.0})

    assert g.state == State.BLOCKED


@pytest.mark.parametrize("bad", [
    float("nan"),
    float("inf"),
    float("-inf"),
    True,
    "invalid",
])
def test_invalid_position_rejected(bad):
    g = make_gate()
    p = positions()
    p["gripper"] = bad

    with pytest.raises(ValueError):
        _validate(g, p)

    assert g.state == State.BLOCKED


def test_joint_outside_limits_rejected():
    g = make_gate()
    p = positions()
    p["elbow_flex"] = 150.0

    with pytest.raises(ValueError):
        _validate(g, p)

    assert g.state == State.BLOCKED


def test_target_jump_rejected():
    g = make_gate()
    p = positions()

    _validate(g, p)

    target = dict(p)
    target["wrist_roll"] += 10.0

    with pytest.raises(RuntimeError):
        g.sync_target(target)

    assert g.state == State.BLOCKED


def test_sync_feedback_mismatch_rejected():
    g = make_gate()
    p = positions()

    _validate(g, p)
    g.sync_target(p)

    bad = dict(p)
    bad["gripper"] += 1.0

    with pytest.raises(RuntimeError):
        _verify(g, bad)

    assert g.state == State.BLOCKED


def test_reset_blocks():
    g = make_gate()
    p = positions()

    _validate(g, p)
    g.sync_target(p)
    _verify(g, p)

    g.reset()

    assert not g.ready_for_review()
    assert g.state == State.BLOCKED


def test_stale_feedback_rejected(monkeypatch):
    import so101_residual.first_enable_gate as module

    clock = [100.0]
    monkeypatch.setattr(
        module,
        "monotonic",
        lambda: clock[0],
    )

    g = make_gate()
    p = positions()

    _validate(g, p)

    clock[0] += 1.0

    with pytest.raises(
        RuntimeError,
        match="Stale position feedback",
    ):
        g.sync_target(p)

    assert g.state == State.BLOCKED


def test_verify_sync_refreshes_feedback_timestamp(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(
        gate_module,
        "monotonic",
        lambda: clock[0],
    )

    g = make_gate()
    p = positions()

    _validate(g, p)
    g.sync_target(p)

    clock[0] = 100.1
    _verify(g, p)

    clock[0] = 100.25

    assert g.ready_for_review()

    clock[0] = 100.31

    assert not g.ready_for_review()
    assert g.state == State.BLOCKED


def test_stale_verification_sample_rejected(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(
        gate_module,
        "monotonic",
        lambda: clock[0],
    )

    g = make_gate()
    p = positions()

    _validate(g, p)
    g.sync_target(p)

    clock[0] = 100.1

    with pytest.raises(RuntimeError, match="Stale position feedback"):
        g.verify_sync(p, observed_at=99.0)

    assert g.state == State.BLOCKED


def test_future_verification_timestamp_rejected(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(
        gate_module,
        "monotonic",
        lambda: clock[0],
    )

    g = make_gate()
    p = positions()

    _validate(g, p)
    g.sync_target(p)

    with pytest.raises(ValueError, match="future"):
        g.verify_sync(p, observed_at=101.0)

    assert g.state == State.BLOCKED


def test_stale_ready_for_review_rejected(monkeypatch):
    import so101_residual.first_enable_gate as module

    clock = [100.0]
    monkeypatch.setattr(
        module,
        "monotonic",
        lambda: clock[0],
    )

    g = make_gate()
    p = positions()

    _validate(g, p)
    g.sync_target(p)
    _verify(g, p)

    assert g.ready_for_review()

    clock[0] += 1.0

    assert not g.ready_for_review()
    assert g.state == State.BLOCKED
