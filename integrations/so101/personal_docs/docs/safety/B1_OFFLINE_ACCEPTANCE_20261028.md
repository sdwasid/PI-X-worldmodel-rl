# SO-ARM101 B1 Offline Safety Acceptance

Date: 2026-10-28

## 1. Completed checks

- Hardware dispatch authorization: offline tests passed.
- Command fault latch: offline tests passed.
- Robot wrapper safety regression: 48/48 passed.
- Configuration torque safety: 3/3 passed.
- First-enable state machine boundary tests: 14/14 passed.
- Calibration joint names: six joints matched.
- Motor IDs: 1–6.
- Motor model configured: sts3215.
- Gripper normalization: RANGE_0_100.
- Automatic torque re-enable during configure: removed.

## 2. Remaining safety risks

- Physical joint limits have not been independently validated.
- Position normalization and encoder mapping require final verification.
- max_relative_target defaults to None.
- First-enable target synchronization is not integrated with the real motor bus.
- Hardware fault recovery and physical emergency-stop behavior require validation.
- Real motor power-on behavior has not been verified.
- The software state machine is offline only.

## 3. Acceptance decision

B1 OFFLINE PREPARATION: PARTIALLY COMPLETE

REAL MOTOR ENABLE: BLOCKED

This document does not authorize real robot operation.

## 4. Required before first motor enable

1. Validate physical joint limits.
2. Verify encoder and normalized position mapping.
3. Implement safe goal-position synchronization.
4. Verify synchronization with independent feedback.
5. Validate fault handling and emergency power-off.
6. Complete supervised physical safety acceptance.

## 5. Safety state

SO101_HARDWARE_APPROVED = UNSET

ACTIVE_SCALE = 0.0

Follower power = OFF

Motor enable = BLOCKED
