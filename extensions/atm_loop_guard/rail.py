# ATM loop / no-progress detection rail (detection-only, no LLM, never
# force-finishes -- complements the host's own circuit breaker).
from openjiuwen.harness.rails.base import DeepAgentRail  # noqa: F401 (validator marker)
from jiuwen_atm.rails.loop_guard_rail import LoopGuardRail as _Base
from jiuwen_atm.monitoring.event_log import FileEventLog
import os


class LoopGuardRail(_Base):
    """Flags repeated/no-progress tool-call sequences. Telemetry only."""
    priority: int = 45

    def __init__(self):
        log_path = os.environ.get("ATM_LOG_PATH", "./atm_events.jsonl")
        super().__init__(event_log=FileEventLog(log_path))
