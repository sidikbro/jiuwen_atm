"""Tests for LoopGuardRail: detection-only repeated/no-progress signal."""
import asyncio

from jiuwen_atm.rails.base_compat import AgentCallbackContext
from jiuwen_atm.rails.loop_guard_rail import LoopGuardRail
from jiuwen_atm.monitoring.event_log import InMemoryEventLog


def run(coro):
    return asyncio.run(coro)


def call_ctx(tool_name="search", args=None):
    ctx = AgentCallbackContext(agent_id="agent_1")
    ctx.tool_inputs.tool_name = tool_name
    ctx.tool_inputs.tool_args = args or {}
    return ctx


class TestLoopDetection:
    def test_never_force_finishes_even_under_a_sustained_loop(self):
        """Regression guard for the core safety property of this rail: it
        must only observe a loop, never end the turn itself -- that stays
        the host's own circuit breaker's job."""
        log = InMemoryEventLog()
        rail = LoopGuardRail(log, window_size=6, repeat_threshold=3)
        iteration_ctx = call_ctx()
        for _ in range(20):
            run(rail.after_tool_call(call_ctx("search", {"q": "x"})))
            run(rail.before_task_iteration(iteration_ctx))
        assert log.query(event_type="loop_detected")  # it did notice
        assert not iteration_ctx.should_force_finish  # but never acted on it

    def test_repeated_identical_calls_are_flagged(self):
        log = InMemoryEventLog()
        rail = LoopGuardRail(log, window_size=6, repeat_threshold=3)
        for _ in range(4):
            run(rail.after_tool_call(call_ctx("search", {"q": "x"})))
        run(rail.before_task_iteration(call_ctx()))
        events = log.query(event_type="loop_detected")
        assert len(events) == 1
        assert events[0].data["count"] >= 3

    def test_diverse_calls_are_not_flagged(self):
        log = InMemoryEventLog()
        rail = LoopGuardRail(log, window_size=6, repeat_threshold=3)
        for i, tool in enumerate(["search", "scrape", "write_file", "run_code"]):
            run(rail.after_tool_call(call_ctx(tool, {"n": i})))
        run(rail.before_task_iteration(call_ctx()))
        assert log.count == 0

    def test_same_loop_not_reported_twice_in_a_row(self):
        log = InMemoryEventLog()
        rail = LoopGuardRail(log, window_size=6, repeat_threshold=3)
        for _ in range(4):
            run(rail.after_tool_call(call_ctx("search", {"q": "x"})))
        run(rail.before_task_iteration(call_ctx()))
        run(rail.before_task_iteration(call_ctx()))  # still the same ongoing loop
        assert len(log.query(event_type="loop_detected")) == 1

    def test_breaking_the_loop_allows_a_fresh_report_later(self):
        log = InMemoryEventLog()
        rail = LoopGuardRail(log, window_size=6, repeat_threshold=3)
        for _ in range(4):
            run(rail.after_tool_call(call_ctx("search", {"q": "x"})))
        run(rail.before_task_iteration(call_ctx()))
        # break it with enough diverse calls to push the old signature out
        for i in range(6):
            run(rail.after_tool_call(call_ctx(f"tool_{i}", {})))
        run(rail.before_task_iteration(call_ctx()))
        # loop again
        for _ in range(4):
            run(rail.after_tool_call(call_ctx("search", {"q": "y"})))
        run(rail.before_task_iteration(call_ctx()))
        assert len(log.query(event_type="loop_detected")) == 2
