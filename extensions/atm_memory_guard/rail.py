from jiuwen_atm.monitoring.event_log import FileEventLog
import os
from jiuwen_atm.rails.memory_guard_rail import MemoryGuardRail as _Base


class MemoryGuardRail(_Base):
    """Redacts high-privacy-level memory spans before every model call."""
    priority: int = 70

    def __init__(self):
        log_path = os.environ.get("ATM_LOG_PATH", "./atm_events.jsonl")
        super().__init__(trust_level="cloud_public", event_log=FileEventLog(log_path))