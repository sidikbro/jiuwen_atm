"""Loop / no-progress detection rail.

Detection-only, deliberately: this rail never calls request_force_finish or
otherwise changes agent behavior. jiuwenswarm already has its own circuit
breaker for that (execution_guard.circuit_breaker in config.yaml) -- forcing
a turn to end is a behavior-changing actuation, and duplicating or racing
that host mechanism from an optional extension is a bigger risk than the
loop itself. What's missing today is a *signal*: this rail records
`loop_detected` events (and could feed a future registry_miss-style
BottleneckIndex term) so a repeated/no-progress sequence is visible in
telemetry even when it doesn't cross the host's own threshold.

Integration point: after_tool_call (builds the recent-call history) +
before_task_iteration (checks it once per outer-loop iteration).
"""
from __future__ import annotations
import logging
from collections import defaultdict, deque
from typing import Deque

from jiuwen_atm import config
from jiuwen_atm.rails.base_compat import (
    DeepAgentRail, agent_id, tool_name, tool_args, iteration_index,
)
from jiuwen_atm.monitoring.event_log import EventLog, InMemoryEventLog

logger = logging.getLogger(__name__)


def _signature(tname: str, args: dict) -> str:
    try:
        items = tuple(sorted((k, repr(v)) for k, v in (args or {}).items() if k != "_schema"))
    except Exception:
        items = ()
    return f"{tname}({items})"


class LoopGuardRail(DeepAgentRail):
    """Feature: flags repeated/no-progress tool-call sequences. Never
    force-finishes -- complements the host's own circuit breaker, doesn't
    replace or race it."""

    priority = 45

    def __init__(self, event_log: EventLog | None = None,
                 window_size: int = config.LOOP_GUARD_WINDOW_SIZE,
                 repeat_threshold: int = config.LOOP_GUARD_REPEAT_THRESHOLD):
        super().__init__()
        self._log = event_log or InMemoryEventLog()
        self._window = window_size
        self._threshold = repeat_threshold
        self._history: dict[str, Deque[str]] = defaultdict(
            lambda: deque(maxlen=self._window))
        self._already_reported: dict[str, str] = {}

    async def after_tool_call(self, ctx) -> None:
        aid = agent_id(ctx)
        sig = _signature(tool_name(ctx), tool_args(ctx))
        self._history[aid].append(sig)

    async def before_task_iteration(self, ctx) -> None:
        aid = agent_id(ctx)
        hist = self._history[aid]
        if len(hist) < self._threshold:
            return

        counts: dict[str, int] = {}
        for s in hist:
            counts[s] = counts.get(s, 0) + 1
        dominant_sig, dominant_count = max(counts.items(), key=lambda kv: kv[1])

        if dominant_count < self._threshold:
            self._already_reported.pop(aid, None)
            return

        if self._already_reported.get(aid) == dominant_sig:
            return  # already flagged this exact ongoing loop -- don't spam the log

        self._already_reported[aid] = dominant_sig
        self._log.record("loop_detected", agent_id=aid,
                         signature=dominant_sig, count=dominant_count,
                         window=len(hist), iteration=iteration_index(ctx))
        logger.info("[ATM] loop detected for %s: '%s' repeated %d/%d recent calls",
                   aid, dominant_sig, dominant_count, len(hist))
