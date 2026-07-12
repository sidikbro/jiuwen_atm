# ATM outcome-plausibility rail (detection-only, no LLM, never mutates a
# tool result -- flags statistically-implausible "successful" outcomes).
from openjiuwen.harness.rails.base import DeepAgentRail  # noqa: F401 (validator marker)
from jiuwen_atm.rails.outcome_guard_rail import OutcomeGuardRail as _Base
from jiuwen_atm.monitoring.event_log import FileEventLog
import os


class OutcomeGuardRail(_Base):
    """Flags statistically-anomalous successful tool results. Telemetry only."""
    priority: int = 30

    def __init__(self):
        log_path = os.environ.get("ATM_LOG_PATH", "./atm_events.jsonl")
        super().__init__(event_log=FileEventLog(log_path))
