"""Tests for OutcomeGuardRail: detection-only outcome-plausibility flagging
for tool calls that raised no exception but returned an implausible result.
"""
import asyncio

from jiuwen_atm.rails.base_compat import AgentCallbackContext
from jiuwen_atm.rails.outcome_guard_rail import OutcomeGuardRail
from jiuwen_atm.monitoring.event_log import InMemoryEventLog


def run(coro):
    return asyncio.run(coro)


def success_ctx(tool_name="search", result=None):
    ctx = AgentCallbackContext(agent_id="agent_1")
    ctx.tool_inputs.tool_name = tool_name
    ctx.tool_inputs.exception_type = ""
    ctx.tool_inputs.tool_result = result
    return ctx


def failure_ctx(tool_name="search"):
    ctx = AgentCallbackContext(agent_id="agent_1")
    ctx.tool_inputs.tool_name = tool_name
    ctx.tool_inputs.exception_type = "TimeoutError"
    ctx.tool_inputs.tool_result = None
    return ctx


class TestOutcomePlausibility:
    def test_never_mutates_the_result(self):
        rail = OutcomeGuardRail(InMemoryEventLog(), min_baseline_samples=2)
        for _ in range(3):
            run(rail.after_tool_call(success_ctx(result=["a", "b", "c"])))
        ctx = success_ctx(result=[])
        run(rail.after_tool_call(ctx))
        assert ctx.tool_inputs.tool_result == []  # untouched regardless of flagging

    def test_exceptions_are_ignored_not_double_counted(self):
        log = InMemoryEventLog()
        rail = OutcomeGuardRail(log, min_baseline_samples=2)
        for _ in range(5):
            run(rail.after_tool_call(failure_ctx()))
        assert log.count == 0  # failures are ToolRepairRail's concern, not ours

    def test_unexpected_empty_result_is_flagged(self):
        log = InMemoryEventLog()
        rail = OutcomeGuardRail(log, min_baseline_samples=3, empty_rate_baseline_max=0.2)
        for _ in range(5):
            run(rail.after_tool_call(success_ctx(result=["item1", "item2"])))
        run(rail.after_tool_call(success_ctx(result=[])))
        events = log.query(event_type="outcome_anomaly_flagged")
        assert len(events) == 1
        assert events[0].data["reason"] == "unexpected_empty_result"

    def test_empty_result_not_flagged_when_baseline_is_often_empty(self):
        log = InMemoryEventLog()
        rail = OutcomeGuardRail(log, min_baseline_samples=3, empty_rate_baseline_max=0.5)
        for _ in range(4):
            run(rail.after_tool_call(success_ctx(result=[])))
        run(rail.after_tool_call(success_ctx(result=[])))
        assert log.count == 0  # empty is normal for this (agent, tool) pair

    def test_no_flag_before_enough_baseline_samples(self):
        log = InMemoryEventLog()
        rail = OutcomeGuardRail(log, min_baseline_samples=10)
        for _ in range(3):
            run(rail.after_tool_call(success_ctx(result=["a", "b", "c"])))
        run(rail.after_tool_call(success_ctx(result=[])))
        assert log.count == 0

    def test_unexpectedly_small_result_is_flagged_by_zscore(self):
        log = InMemoryEventLog()
        rail = OutcomeGuardRail(log, min_baseline_samples=5,
                                empty_rate_baseline_max=0.0, zscore_threshold=1.5)
        for _ in range(10):
            run(rail.after_tool_call(success_ctx(result=list(range(50)))))
        run(rail.after_tool_call(success_ctx(result=list(range(1)))))
        events = log.query(event_type="outcome_anomaly_flagged")
        assert len(events) == 1
        assert events[0].data["reason"] == "unexpectedly_small_result"

    def test_different_tools_have_independent_baselines(self):
        log = InMemoryEventLog()
        rail = OutcomeGuardRail(log, min_baseline_samples=3, empty_rate_baseline_max=0.5)
        for _ in range(4):
            run(rail.after_tool_call(success_ctx("search", result=["x"])))
        for _ in range(4):
            run(rail.after_tool_call(success_ctx("scrape", result=[])))
        # "scrape" is normally empty for this agent -- must not affect "search"'s baseline
        run(rail.after_tool_call(success_ctx("search", result=[])))
        events = log.query(event_type="outcome_anomaly_flagged")
        assert len(events) == 1
