from jiuwen_atm.monitoring.event_log import FileEventLog
import os
from jiuwen_atm.integration.atm_monitor_rail import ATMMonitorRail as _Base


class ATMMonitorRail(_Base):
    """Computes B_i each step; on sustained overload proposes a topology split."""
    priority: int = 40

    def __init__(self):
        log_path = os.environ.get("ATM_LOG_PATH", "./atm_events.jsonl")
        super().__init__(event_log=FileEventLog(log_path))