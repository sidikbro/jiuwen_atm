# ATM memory-privacy rail (regex PL classifier — no LLM dependency).
from openjiuwen.harness.rails.base import DeepAgentRail  # noqa: F401 (validator marker)
from jiuwen_atm.rails.memory_guard_rail import MemoryGuardRail as _Base


class MemoryGuardRail(_Base):
    """Redacts high-privacy-level memory spans before every model call."""
    priority: int = 70

    def __init__(self):
        super().__init__(trust_level="cloud_public")
