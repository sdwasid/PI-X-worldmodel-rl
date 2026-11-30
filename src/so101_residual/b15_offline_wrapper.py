"""B1.5 offline-only safety boundary.

This adapter deliberately has no hardware enable path.
It is not approved for real-robot operation.
"""

class B15OfflineWrapper:
    def __init__(self, robot, first_enable_gate):
        self._robot = robot
        self._first_enable_gate = first_enable_gate

    def connect(self, *args, **kwargs):
        raise PermissionError(
            "B1.5_BLOCKED: hardware connection not authorized"
        )

    def enable_torque(self, *args, **kwargs):
        raise PermissionError(
            "B1.5_BLOCKED: torque enable not authorized"
        )

    def configure(self, *args, **kwargs):
        raise PermissionError(
            "B1.5_BLOCKED: hardware configuration not authorized"
        )

    def setup_motors(self, *args, **kwargs):
        raise PermissionError(
            "B1.5_BLOCKED: motor setup not authorized"
        )

    def send_action(self, action):
        raise PermissionError(
            "B1.5_BLOCKED: action dispatch not authorized"
        )

    def send_action_checked(self, action):
        return self.send_action(action)


    def ready_for_review(self):
        """Offline review only; never grants hardware authorization."""
        gate = self._first_enable_gate
        return bool(gate.ready_for_review())

    def get_observation(self, *args, **kwargs):
        raise PermissionError(
            "B1.5_BLOCKED: hardware observation not authorized"
        )

    @property
    def inner(self):
        raise PermissionError(
            "B1.5_BLOCKED: raw robot access not authorized"
        )
