# B1 First Torque Enable Safety Review

Date: 2026-10-28T12:37:20

## Physical prerequisites

- [x] Follower fixed to desk (user confirmed)
- [x] Original 12V power adapter (user confirmed)
- [x] Independent power switch exists (user confirmed)
- [x] Arm remains stable when unpowered (user confirmed)
- [x] Workspace clear (user confirmed)

## Authorization

- SO101_HARDWARE_APPROVED: UNSET
- ACTIVE_SCALE: 0.0

## Source review

### Hardware gate
File: `$HOME/Downloads/lerobot061-src/src/lerobot/rollout/hardware_gate.py`

Syntax: PASS
- L6: `def send_action_checked_with_approval(robot_wrapper, action):`
- L13: `dispatch = getattr(robot_wrapper, "send_action_checked", None)`
- L15: `# The real SOFollower exposes send_action(), not`
- L16: `# send_action_checked(). Approval must be checked before either path.`
- L18: `dispatch = getattr(robot_wrapper, "send_action", None)`

### Robot wrapper
File: `$HOME/Downloads/lerobot061-src/src/lerobot/rollout/robot_wrapper.py`

Syntax: PASS
- L32: `This wrapper serialises ``get_observation`` and ``send_action`` calls.`
- L41: `self._position_hold_enabled = False`
- L45: `self._hardware_failure: str | None = None`
- L49: `def get_observation(self) -> dict[str, Any]:`
- L52: `observation = self._robot.get_observation()`
- L68: `def _validate_joint_limits_locked(self, action):`
- L72: `from lerobot.rollout.joint_limit_guard import JointLimitGuard`
- L122: `def send_action(self, action: dict[str, Any] | Any) -> Any:`
- L125: `applied_action = self._robot.send_action(action)`
- L126: `if self._position_hold_enabled:`
- L130: `self._record_hardware_failure("send_action", exc)`
- L133: `def _record_hardware_failure(self, operation: str, error: Exception) -> None:`
- L135: `if self._hardware_failure is None:`
- L136: `self._hardware_failure = f"{operation}: {type(error).__name__}: {error}"`
- L139: `def hardware_failure(self) -> str | None:`
- L140: `"""First command/hold failure; never cleared by inference reset."""`
- L142: `return self._hardware_failure`
- L146: `raise RuntimeError("Position hold requires the applied position target for every actuator")`
- L149: `raise RuntimeError("Position hold requires finite position targets for every actuator")`
- L152: `def configure_position_hold(self) -> None:`
- L153: `"""Enable the explicit, robot-supported position hold; reject mixed control modes."""`
- L155: `not self._robot.supports_position_hold`
- L159: `raise ValueError(f"{self.robot_type} has no supported local position-hold contract")`
- L160: `self._position_hold_enabled = True`
- L163: `def supports_hold(self) -> bool:`
- L164: `return self._position_hold_enabled`
- L167: `def supports_position_hold(self) -> bool:`
- L169: `return self._robot.supports_position_hold`
- L171: `def hold(self) -> None:`
- L182: `if self._hardware_failure is not None:`
- L183: `raise RuntimeError(f"Hardware failure latched: {self._hardware_failure}")`
- L184: `if not self._position_hold_enabled:`
- L185: `raise RuntimeError("Local hold was not configured for this robot")`
- L190: `self._validate_joint_limits_locked(target)`
- L191: `applied_action = self._robot.send_action(target.copy())`
- L194: `self._record_hardware_failure("hold", exc)`
- L197: `def send_action_checked(self, action):`
- L198: `"""Optional SO-ARM101 gripper feedback guard.`
- L200: `This method is not enabled by ordinary send_action().`
- L202: `from lerobot.rollout.gripper_safety import (`
- L203: `GripperStatus,`
- L204: `GripperSafetyGuard,`
- L205: `GripperSafetyError,`
- L219: `if not hasattr(self, "_gripper_safety_guard"):`
- L220: `self._gripper_safety_guard = GripperSafetyGuard()`
- L222: `guard = self._gripper_safety_guard`
- L224: `if self._hardware_failure is not None:`
- L225: `raise RuntimeError(f"Hardware failure latched: {self._hardware_failure}")`
- L227: `raise GripperSafetyError("GRIPPER LOCKED")`
- L230: `status = GripperStatus(`
- L232: `"Present_Load", "gripper", normalize=False`
- L235: `"Present_Current", "gripper", normalize=False`
- L238: `"Present_Temperature", "gripper", normalize=False`
- L241: `"Present_Voltage", "gripper", normalize=False`
- L246: `f"Gripper feedback read failure: {exc!r}"`
- L252: `# JointLimitError does not represent a gripper hardware fault.`
- L253: `self._validate_joint_limits_locked(action)`
- L256: `applied_action = robot.send_action(action)`
- L257: `if self._position_hold_enabled:`
- L294: `"""Access the underlying robot (e.g. for connect/disconnect)."""`

### Rollout core
File: `$HOME/Downloads/lerobot061-src/src/lerobot/rollout/strategies/core.py`

Syntax: PASS
- L26: `from lerobot.rollout.hardware_gate import send_action_checked_with_approval`
- L80: `ticks spent holding or interpolating; see its dispatch contract below.`
- L161: `def hold_control_state(self, hw: HardwareContext) -> None:`
- L162: `"""Apply a segment-end hold on the control thread after background dispatch is revoked."""`
- L166: `if hw.robot_wrapper.supports_hold and hw.robot_wrapper.hardware_failure is None:`
- L167: `hw.robot_wrapper.hold()`
- L168: `self._require_engine().acknowledge_hold()`
- L177: `supply their current permission to resume. Save/hold failures propagate and`
- L186: `self.hold_control_state(ctx.hardware)`
- L203: `Callers are responsible for calling ``robot.get_observation()`` every loop`
- L239: `# Let send_next_action apply the robot hold and acknowledge it; do`
- L255: `"""End policy execution, perform configured local shutdown movement, and disconnect.`
- L260: `Disconnect torque behavior belongs to the robot driver, not the hold.`
- L269: `if self._engine.failed and wrapper.supports_hold and wrapper.hardware_failure is None:`
- L271: `wrapper.hold()`
- L273: `logger.exception("Fault hold failed; skipping further shutdown movement")`
- L280: `if wrapper.hardware_failure is not None:`
- L283: `wrapper.hardware_failure,`
- L294: `getattr(robot, "config", None), "disable_torque_on_disconnect", "unspecified"`
- L297: `"Disconnecting robot: disable_torque_on_disconnect=%s; "`
- L298: `"a prior hold command does not guarantee pose retention after disconnect",`
- L301: `robot.disconnect()`
- L305: `logger.info("Disconnecting teleoperator...")`
- L306: `teleop.disconnect()`
- L317: `if robot.hardware_failure is not None:`
- L319: `"Cannot return to initial position after robot I/O failure: %s", robot.hardware_failure`
- L327: `current_obs = robot.get_observation()`
- L337: `send_action_checked_with_approval(robot, interp)`
- L391: `"""Cleanup: finalize dataset, stop threads, disconnect hardware."""`
- L492: `denial, performs a supported local hold, acknowledges it, and notifies the`
- L502: `while waiting or faulted. A supported hold command may still have been sent.`
- L511: `def hold() -> None:`
- L512: `if wrapper.supports_hold:`
- L513: `wrapper.hold()`
- L515: `# The gate/hold/acknowledge order is shared with other control loops through`
- L521: `hold=hold,`
- L532: `if not commit_action(engine, interpolator, lambda: send_action_checked_with_approval(wrapper, processed), hold=hold):`

### SO101 follower
File: `$HOME/Downloads/lerobot061-src/src/lerobot/robots/so_follower/so_follower.py`

Syntax: PASS
- L62: `supports_position_hold = True`
- L77: `"gripper": Motor(6, "sts3215", MotorNormMode.RANGE_0_100),`
- L93: `# Same predicate as get_observation(), so the two key sets always agree.`
- L154: `if motor == "gripper":`
- L163: `def get_observation(self) -> RobotObservation:`
- L188: `def send_action(self, action: RobotAction) -> RobotAction:`
- L216: `def disconnect(self):`
- L217: `self.bus.disconnect(self.config.disable_torque_on_disconnect)`
- L219: `cam.disconnect()`
- L221: `logger.info(f"{self} disconnected.")`

## Pending safety decisions

- [ ] Review actual torque-enable call sequence
- [ ] Verify no unintended first-motion command
- [ ] Verify driver-side joint limit enforcement
- [ ] Verify gripper safety protection
- [ ] Verify fault latch and dispatch blocking
- [ ] Verify emergency power-off procedure
- [ ] Verify post-disconnect torque behavior

## Decision

**NOT APPROVED FOR MOTOR ENABLE**

This report is a source inventory, not a safety certification.
