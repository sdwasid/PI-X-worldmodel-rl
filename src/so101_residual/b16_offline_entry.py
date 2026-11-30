"""B1.6 offline-only entry. Never connects or controls hardware."""


class B16OfflineEntry:
    __slots__ = ("_first_enable_gate",)

    def __init__(self, robot, first_enable_gate):
        # Deliberately do not retain the underlying robot.
        # This entry is exclusively for offline safety review.
        self._first_enable_gate = first_enable_gate

    @staticmethod
    def _blocked(operation):
        raise PermissionError(
            f"B16_OFFLINE_BLOCKED: {operation}"
        )

    def connect(self, *args, **kwargs):
        self._blocked("connect")

    def configure(self, *args, **kwargs):
        self._blocked("configure")

    def setup_motors(self, *args, **kwargs):
        self._blocked("setup_motors")

    def enable_torque(self, *args, **kwargs):
        self._blocked("enable_torque")

    def get_observation(self, *args, **kwargs):
        self._blocked("get_observation")

    def send_action(self, *args, **kwargs):
        self._blocked("send_action")

    def send_action_checked(self, *args, **kwargs):
        self._blocked("send_action_checked")

    def disconnect(self, *args, **kwargs):
        self._blocked("disconnect")

    @property
    def inner(self):
        self._blocked("raw_robot_access")

    @property
    def bus(self):
        self._blocked("raw_bus_access")

    def ready_for_review(self):
        # Review is NOT permission to enable torque.
        return bool(self._first_enable_gate.ready_for_review())
