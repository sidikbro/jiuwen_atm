"""Context/token-overflow repair rail.

Every rail before this one operates on tool calls; a context/token-overflow
failure happens one level up, on the *model* call itself, so it needs its own
hook (before_model_call / on_model_exception) rather than piggybacking on
ToolRepairRail. Same spirit as MemoryGuardRail's redaction -- drop content
before the call -- but triggered by size instead of privacy classification,
and applied reactively (after an overflow failure) rather than on every call.

Bounded and incremental: each pass drops only a fraction of the oldest
messages (never more than config.MODEL_GUARD_MAX_DROP_FRACTION), keeps at
least config.MODEL_GUARD_MIN_MESSAGES_KEPT, and is capped by the same kind of
per-call-site attempt budget the other repair rails use, so a call that keeps
overflowing can't compact forever.
"""
from __future__ import annotations
import logging
import re

from jiuwen_atm import config
from jiuwen_atm.rails.base_compat import (
    DeepAgentRail, agent_id,
    model_exception_type, model_exception_summary, model_exception_status_name,
    model_messages, set_model_messages, request_retry,
)
from jiuwen_atm.monitoring.event_log import EventLog, InMemoryEventLog

logger = logging.getLogger(__name__)

_OVERFLOW_TYPES = frozenset({
    "ContextWindowExceededError", "ContextLengthExceededError",
    "TokenLimitError", "MaxTokensExceededError",
})
_OVERFLOW_PATTERNS = [
    r"context length", r"context window", r"maximum context",
    r"token limit", r"too many tokens", r"exceeds.*(?:max|maximum).*tokens?",
    r"context.*exceed", r"input is too long",
]


def _is_overflow(exc_type: str, exc_summary: str, status_name: str = "") -> bool:
    if "CONTEXT" in status_name.upper() and "EXCEED" in status_name.upper():
        return True
    if exc_type in _OVERFLOW_TYPES:
        return True
    summary_l = (exc_summary or "").lower()
    return any(re.search(p, summary_l) for p in _OVERFLOW_PATTERNS)


class ModelCallGuardRail(DeepAgentRail):
    """Feature: bounded compaction retry when a model call fails due to
    context/token overflow. Detection-only for every other model-call
    failure (skips and lets the host's own handling take over)."""

    priority = 65

    def __init__(self, event_log: EventLog | None = None,
                 max_drop_fraction: float = config.MODEL_GUARD_MAX_DROP_FRACTION,
                 min_messages_kept: int = config.MODEL_GUARD_MIN_MESSAGES_KEPT):
        super().__init__()
        self._log = event_log or InMemoryEventLog()
        self._max_drop_fraction = max_drop_fraction
        self._min_kept = max(1, min_messages_kept)
        self._attempts: dict[str, int] = {}
        self._max_attempts = 3

    async def before_model_call(self, ctx) -> None:
        """Test-mode entry point (stub tests set exception fields directly
        on ctx.model_inputs to simulate a prior failure)."""
        if not model_exception_type(ctx):
            return
        await self._handle_failure(ctx)

    async def on_model_exception(self, ctx) -> None:
        """Live integration point: fires when a model call raises."""
        await self._handle_failure(ctx)

    async def after_model_call(self, ctx) -> None:
        if not model_exception_type(ctx):
            self._attempts.pop(agent_id(ctx), None)

    async def _handle_failure(self, ctx) -> None:
        exc_t = model_exception_type(ctx)
        if not exc_t:
            return

        exc_s = model_exception_summary(ctx)
        status = model_exception_status_name(ctx)
        aid = agent_id(ctx)

        if not _is_overflow(exc_t, exc_s, status):
            self._log.record("model_guard_skipped", agent_id=aid,
                             reason="not_overflow", exc=exc_t)
            return

        attempts = self._attempts.get(aid, 0) + 1
        self._attempts[aid] = attempts
        if attempts > self._max_attempts:
            self._log.record("model_guard_budget_exhausted", agent_id=aid, attempts=attempts)
            return

        messages = model_messages(ctx)
        if len(messages) <= self._min_kept:
            self._log.record("model_guard_cannot_compact", agent_id=aid,
                             message_count=len(messages), min_kept=self._min_kept)
            return

        drop_n = min(
            int(len(messages) * self._max_drop_fraction),
            len(messages) - self._min_kept,
        )
        drop_n = max(drop_n, 1)
        compacted = messages[drop_n:]

        if not set_model_messages(ctx, compacted):
            self._log.record("model_guard_cannot_compact", agent_id=aid,
                             reason="host_messages_not_mutable")
            return

        request_retry(ctx)
        self._log.record("model_guard_compacted", agent_id=aid, attempt=attempts,
                         dropped=drop_n, kept=len(compacted), original=len(messages))
