"""Tests for ModelCallGuardRail: bounded compaction retry on context/token
overflow model-call failures."""
import asyncio
import pytest

from jiuwen_atm.rails.base_compat import AgentCallbackContext
from jiuwen_atm.rails.model_call_guard_rail import ModelCallGuardRail
from jiuwen_atm.monitoring.event_log import InMemoryEventLog


def run(coro):
    return asyncio.run(coro)


def make_ctx(exc_type="", exc_summary="", messages=None):
    ctx = AgentCallbackContext(agent_id="agent_1")
    ctx.model_inputs.exception_type = exc_type
    ctx.model_inputs.exception_summary = exc_summary
    ctx.model_inputs.messages = messages if messages is not None else []
    return ctx


class TestOverflowDetectionAndCompaction:
    @pytest.fixture
    def log(self): return InMemoryEventLog()

    def test_non_overflow_exception_is_skipped(self, log):
        rail = ModelCallGuardRail(log)
        ctx = make_ctx(exc_type="RateLimitError", exc_summary="slow down",
                       messages=list(range(10)))
        run(rail.before_model_call(ctx))
        assert ctx.model_inputs.messages == list(range(10))  # untouched
        assert len(log.query(event_type="model_guard_skipped")) == 1

    def test_overflow_triggers_bounded_compaction(self, log):
        rail = ModelCallGuardRail(log, max_drop_fraction=0.5, min_messages_kept=2)
        messages = list(range(10))
        ctx = make_ctx(exc_type="ContextWindowExceededError",
                       exc_summary="context length exceeded", messages=messages)
        run(rail.before_model_call(ctx))
        assert len(ctx.model_inputs.messages) == 5  # dropped exactly half
        assert ctx.model_inputs.messages == messages[5:]  # kept the tail
        assert len(log.query(event_type="model_guard_compacted")) == 1

    def test_message_pattern_fallback_without_a_known_type(self, log):
        rail = ModelCallGuardRail(log, max_drop_fraction=0.5, min_messages_kept=2)
        ctx = make_ctx(exc_type="SomeProviderError",
                       exc_summary="input exceeds maximum context length of 128000 tokens",
                       messages=list(range(8)))
        run(rail.before_model_call(ctx))
        assert len(ctx.model_inputs.messages) < 8
        assert len(log.query(event_type="model_guard_compacted")) == 1

    def test_never_drops_below_min_messages_kept(self, log):
        rail = ModelCallGuardRail(log, max_drop_fraction=0.9, min_messages_kept=3)
        ctx = make_ctx(exc_type="ContextWindowExceededError",
                       exc_summary="context length exceeded", messages=list(range(4)))
        run(rail.before_model_call(ctx))
        assert len(ctx.model_inputs.messages) >= 3

    def test_cannot_compact_below_threshold(self, log):
        rail = ModelCallGuardRail(log, min_messages_kept=2)
        ctx = make_ctx(exc_type="ContextWindowExceededError",
                       exc_summary="context length exceeded", messages=[1, 2])
        run(rail.before_model_call(ctx))
        assert ctx.model_inputs.messages == [1, 2]
        assert len(log.query(event_type="model_guard_cannot_compact")) == 1

    def test_budget_exhausts_after_repeated_overflow(self, log):
        rail = ModelCallGuardRail(log, max_drop_fraction=0.1, min_messages_kept=2)
        rail._max_attempts = 2
        for _ in range(3):
            ctx = make_ctx(exc_type="ContextWindowExceededError",
                          exc_summary="context length exceeded", messages=list(range(20)))
            run(rail.before_model_call(ctx))
        assert len(log.query(event_type="model_guard_budget_exhausted")) == 1

    def test_success_resets_budget(self, log):
        rail = ModelCallGuardRail(log)
        ctx = make_ctx(exc_type="ContextWindowExceededError",
                      exc_summary="context length exceeded", messages=list(range(10)))
        run(rail.before_model_call(ctx))
        ok_ctx = make_ctx()  # no exception -> success
        ok_ctx.agent_id = "agent_1"
        run(rail.after_model_call(ok_ctx))
        assert rail._attempts.get("agent_1") is None
