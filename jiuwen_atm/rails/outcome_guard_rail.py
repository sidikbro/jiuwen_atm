"""Outcome-plausibility rail -- the one detector in this package that isn't
triggered by an exception.

Every other rail (ToolRepairRail, ReferenceRepairRail, ModelCallGuardRail)
only ever sees calls that raised. A tool call that returns normally but with
an implausible result -- an empty list where this exact (agent, tool) pair
almost always returns something, a result far smaller than its own history --
raises nothing, so none of them ever see it. That's a structural blind spot,
not a missing case: this rail is the fix, and it is detection-only by
design. It never mutates the result and never requests a retry -- flagging a
"successful" call as suspicious is a judgment call arguable in itself, and a
false positive here must never change what the caller receives.

Integration point: after_tool_call, unconditionally (success and failure both
pass through so the per-(agent,tool) baseline stays representative).
"""
from __future__ import annotations
import logging
import math
from collections import defaultdict, deque
from typing import Deque

from jiuwen_atm import config
from jiuwen_atm.rails.base_compat import (
    DeepAgentRail, agent_id, tool_name, exception_type, tool_result,
)
from jiuwen_atm.monitoring.event_log import EventLog, InMemoryEventLog

logger = logging.getLogger(__name__)


def _result_size(result) -> int:
    """A rough, type-agnostic notion of 'how much came back'."""
    if result is None:
        return 0
    if isinstance(result, (list, tuple, dict, set)):
        return len(result)
    if isinstance(result, str):
        return len(result.strip())
    return 1  # any other non-empty scalar counts as "something"


class OutcomeGuardRail(DeepAgentRail):
    """Feature: flags statistically-implausible successful tool results.
    Detection-only -- logs an event, never touches the result or the
    control flow."""

    priority = 30  # observational; runs after functional rails

    def __init__(self, event_log: EventLog | None = None,
                 min_baseline_samples: int = config.OUTCOME_GUARD_MIN_BASELINE_SAMPLES,
                 empty_rate_baseline_max: float = config.OUTCOME_GUARD_EMPTY_RATE_BASELINE_MAX,
                 zscore_threshold: float = config.OUTCOME_GUARD_ANOMALY_ZSCORE_THRESHOLD,
                 window: int = config.TELEMETRY_WINDOW_SIZE):
        super().__init__()
        self._log = event_log or InMemoryEventLog()
        self._min_samples = min_baseline_samples
        self._empty_rate_max = empty_rate_baseline_max
        self._z_threshold = zscore_threshold
        self._sizes: dict[tuple, Deque[int]] = defaultdict(lambda: deque(maxlen=window))

    async def after_tool_call(self, ctx) -> None:
        if exception_type(ctx):
            return  # failures are ToolRepairRail's / ReferenceRepairRail's concern

        aid = agent_id(ctx)
        tname = tool_name(ctx)
        key = (aid, tname)
        history = self._sizes[key]

        size = _result_size(tool_result(ctx))

        if len(history) >= self._min_samples:
            anomaly = self._check_anomaly(history, size)
            if anomaly:
                self._log.record("outcome_anomaly_flagged", agent_id=aid, tool=tname,
                                 result_size=size, **anomaly)

        history.append(size)

    def _check_anomaly(self, history: Deque[int], size: int) -> dict | None:
        n = len(history)
        empties = sum(1 for s in history if s == 0)
        empty_rate = empties / n

        if size == 0 and empty_rate <= self._empty_rate_max:
            return {"reason": "unexpected_empty_result",
                   "baseline_empty_rate": round(empty_rate, 3)}

        mean = sum(history) / n
        variance = sum((s - mean) ** 2 for s in history) / n
        std = math.sqrt(variance)
        if std > 0:
            z = (size - mean) / std
            if z <= -self._z_threshold:
                return {"reason": "unexpectedly_small_result",
                       "baseline_mean": round(mean, 2), "zscore": round(z, 2)}
        elif size < mean:
            # Zero-variance baseline (every prior call returned exactly the
            # same size) -- z-score is undefined, but any downward deviation
            # from a perfectly consistent history is itself the anomaly.
            return {"reason": "unexpectedly_small_result",
                   "baseline_mean": round(mean, 2), "zscore": None}
        return None
