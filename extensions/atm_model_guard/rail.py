# ATM context/token-overflow guard rail (deterministic, no LLM).
from openjiuwen.harness.rails.base import DeepAgentRail  # noqa: F401 (validator marker)
from jiuwen_atm.rails.model_call_guard_rail import ModelCallGuardRail as _Base
from jiuwen_atm.monitoring.event_log import FileEventLog
import os


class ModelCallGuardRail(_Base):
    """Bounded compaction retry on context/token-overflow model-call failures."""
    priority: int = 65

    def __init__(self):
        log_path = os.environ.get("ATM_LOG_PATH", "./atm_events.jsonl")
        super().__init__(event_log=FileEventLog(log_path))
