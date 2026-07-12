# ATM reference-repair rail (grounded substitution for registry-miss /
# permission-denied failures; LLM-backed via the runtime bridge for
# substitution, but permission-denied is always diagnostic-only).
from openjiuwen.harness.rails.base import DeepAgentRail  # noqa: F401 (validator marker)
from jiuwen_atm.rails.reference_repair_rail import ReferenceRepairRail as _Base
from jiuwen_atm.integration.runtime import get_llm_client
from jiuwen_atm.monitoring.event_log import FileEventLog
from jiuwen_atm.monitoring.repair_knowledge_store import RepairKnowledgeStore
import os


class ReferenceRepairRail(_Base):
    """Grounded substitution + diagnostic escalation for registry-miss /
    permission-denied tool-call failures."""
    priority: int = 60

    def __init__(self):
        llm = get_llm_client()
        if llm is None:
            # No model registered yet -- construct disabled; substitution
            # no-ops safely and every failure falls straight to diagnostic
            # escalation (still useful with zero LLM calls).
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
        store_path = os.environ.get("ATM_KNOWLEDGE_STORE_PATH")
        store = RepairKnowledgeStore(path=store_path) if store_path else RepairKnowledgeStore()
        super().__init__(llm_client=llm, event_log=FileEventLog(log_path), knowledge_store=store)
