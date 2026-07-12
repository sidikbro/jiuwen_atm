# ATM tool-call diagnostic repair rail (LLM-backed via the runtime bridge).
from openjiuwen.harness.rails.base import DeepAgentRail  # noqa: F401 (validator marker)
from jiuwen_atm.rails.tool_repair_rail import ToolRepairRail as _Base
from jiuwen_atm.integration.runtime import get_llm_client
from jiuwen_atm.monitoring.event_log import FileEventLog
import os


class ToolRepairRail(_Base):
    """Intercepts hard tool failures and repairs args in isolation."""
    priority: int = 60

    def __init__(self):
        llm = get_llm_client()
        if llm is None:
            # No model registered yet — construct disabled; repair no-ops safely.
            from jiuwen_atm.llm_client import LLMClient

            class _NullLLM(LLMClient):
                def complete_structured(self, *a, **k):
                    from jiuwen_atm.llm_client import LLMClientError
                    raise LLMClientError("no model registered")
                def complete_text(self, *a, **k):
                    from jiuwen_atm.llm_client import LLMClientError
                    raise LLMClientError("no model registered")
            llm = _NullLLM()
        log_path = os.environ.get("ATM_LOG_PATH", "./atm_events.jsonl")
        super().__init__(llm_client=llm, event_log=FileEventLog(log_path))
