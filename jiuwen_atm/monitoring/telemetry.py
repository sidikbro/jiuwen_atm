"""Agent telemetry — collects raw signals for the Bottleneck Index.

Integrates by calling record_* methods from JiuwenSwarm's tool execution
path and A2A message handler. Returns AgentMetrics snapshots consumed
by BottleneckIndex.
"""
from __future__ import annotations
import math, threading, time
from collections import defaultdict, deque
from jiuwen_atm import config
from dataclasses import dataclass, field
from typing import Deque
from jiuwen_atm.models import AgentMetrics

_ACTION_CATEGORIES = {
    "search":"io_fetch","scrape":"io_fetch","browse":"io_fetch","fetch":"io_fetch",
    "summarise":"compute","summarize":"compute","analyse":"compute","analyze":"compute",
    "embed":"compute","reason":"reasoning","plan":"reasoning","reflect":"reasoning",
    "read_file":"file_op","write_file":"file_op","list_files":"file_op",
    "run_code":"code_exec","run_tests":"code_exec","lint":"code_exec",
}

@dataclass
class _Window:
    queue_depths:   Deque[float] = field(default_factory=lambda: deque(maxlen=config.TELEMETRY_WINDOW_SIZE))
    context_events: Deque[str]   = field(default_factory=lambda: deque(maxlen=config.TELEMETRY_WINDOW_SIZE))
    tool_outcomes:  Deque[bool]  = field(default_factory=lambda: deque(maxlen=config.TELEMETRY_WINDOW_SIZE))
    action_types:   Deque[str]   = field(default_factory=lambda: deque(maxlen=config.TELEMETRY_WINDOW_SIZE))
    retry_flags:    Deque[bool]  = field(default_factory=lambda: deque(maxlen=config.TELEMETRY_WINDOW_SIZE))
    wait_times:     Deque[float] = field(default_factory=lambda: deque(maxlen=config.TELEMETRY_WINDOW_SIZE))
    # Split out of tool_outcomes so a registry-miss / permission-denial can be
    # scored separately from a generic failure (see AgentMetrics, BottleneckIndex).
    registry_miss_flags:     Deque[bool] = field(default_factory=lambda: deque(maxlen=config.TELEMETRY_WINDOW_SIZE))
    permission_denied_flags: Deque[bool] = field(default_factory=lambda: deque(maxlen=config.TELEMETRY_WINDOW_SIZE))



# Role-entropy strategy: callable mapping a sequence of action labels to a
# scalar "role diversity" score. Default = Shannon entropy over action types.
# Injectable so deployments can use a different notion of "role" (semantic
# role, API role, cost-tier role) without forking the telemetry.
from typing import Callable, Sequence
RoleEntropyStrategy = Callable[[Sequence[str]], float]


def shannon_role_entropy(actions: Sequence[str]) -> float:
    if not actions:
        return 0.0
    counts: dict[str, int] = {}
    for a in actions:
        counts[a] = counts.get(a, 0) + 1
    n = len(actions)
    return -sum((c / n) * math.log2(c / n) for c in counts.values() if c > 0)

class AgentTelemetry:
    """Central signal collector. One instance per JiuwenSwarm runtime."""

    _MAX_Q = 20.0; _MAX_W = 10.0
    _MAX_H = math.log2(len({"io_fetch","compute","reasoning","file_op","code_exec","other"}))

    def __init__(self, entropy_fn: RoleEntropyStrategy | None = None):
        self._windows: dict[str, _Window] = defaultdict(_Window)
        self._lock = threading.Lock()
        self._entropy_fn = entropy_fn or shannon_role_entropy

    def record_tool_call(self, agent_id: str, tool_name: str,
                         success: bool, is_retry: bool = False,
                         is_registry_miss: bool = False,
                         is_permission_denied: bool = False) -> None:
        w = self._w(agent_id)
        w.tool_outcomes.append(success)
        w.action_types.append(_ACTION_CATEGORIES.get(tool_name.lower(), "other"))
        w.retry_flags.append(is_retry)
        w.registry_miss_flags.append(is_registry_miss)
        w.permission_denied_flags.append(is_permission_denied)

    def record_context_event(self, agent_id: str, event: str) -> None:
        self._w(agent_id).context_events.append(event)

    def record_queue_depth(self, agent_id: str, depth: int) -> None:
        self._w(agent_id).queue_depths.append(float(depth))

    def record_wait_time(self, blocked_agent_id: str, seconds: float) -> None:
        self._w(blocked_agent_id).wait_times.append(seconds)

    def snapshot(self, agent_id: str, tick: int = 0) -> AgentMetrics:
        w = self._w(agent_id)
        return AgentMetrics(
            agent_id=agent_id,
            queue_depth=self._mean(w.queue_depths),
            context_thrash=len(w.context_events)/100.0,
            tool_error_rate=self._err_rate(w.tool_outcomes),
            role_entropy=self._entropy_fn(list(w.action_types)),
            retry_loop_rate=sum(w.retry_flags)/len(w.retry_flags) if w.retry_flags else 0.0,
            cross_agent_wait=self._mean(w.wait_times),
            registry_miss_rate=(sum(w.registry_miss_flags)/len(w.registry_miss_flags)
                                if w.registry_miss_flags else 0.0),
            permission_denied_rate=(sum(w.permission_denied_flags)/len(w.permission_denied_flags)
                                    if w.permission_denied_flags else 0.0),
            tick=tick,
        )

    def all_agent_ids(self) -> list[str]:
        with self._lock: return list(self._windows.keys())

    def _w(self, a: str) -> _Window:
        with self._lock: return self._windows[a]

    @staticmethod
    def _mean(d: Deque[float]) -> float:
        return sum(d)/len(d) if d else 0.0

    @staticmethod
    def _err_rate(d: Deque[bool]) -> float:
        return sum(1 for x in d if not x)/len(d) if d else 0.0

    @staticmethod
    def _entropy(d: Deque[str]) -> float:
        if not d: return 0.0
        counts: dict[str,int] = {}
        for a in d: counts[a] = counts.get(a,0)+1
        n = len(d)
        return -sum((c/n)*math.log2(c/n) for c in counts.values() if c>0)
