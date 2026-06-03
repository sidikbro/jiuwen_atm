# ATM monitor rail: per-step Bottleneck Index + Monte Carlo mutation trigger.
from openjiuwen.harness.rails.base import DeepAgentRail  # noqa: F401 (validator marker)
from jiuwen_atm.integration.atm_monitor_rail import ATMMonitorRail as _Base


class ATMMonitorRail(_Base):
    """Computes B_i each step; on sustained overload proposes a topology split."""
    priority: int = 40

    def __init__(self):
        super().__init__()
