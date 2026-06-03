"""Tests for the jiuwenswarm integration layer (no openjiuwen required —
DeepAgentRail is shimmed by base_compat, the Model is mocked)."""
import asyncio
import pytest

from jiuwen_atm.integration import register_model, get_llm_client, is_ready
from jiuwen_atm.integration.llm_adapter import OpenJiuwenModelLLMClient


class _MockModel:
    async def invoke(self, messages):
        return type("R", (), {"content": '{"ok": true}'})()


class _FakeTI:
    def __init__(self, n, e=""):
        self.tool_name = n; self.exception_type = e
        self.exception_summary = e; self.tool_args = {}

class _FakeCtx:
    def __init__(self, n, e=""):
        self.agent_id = "agent_1"; self.tool_inputs = _FakeTI(n, e)


def test_adapter_sync_over_async():
    cli = OpenJiuwenModelLLMClient(_MockModel(), "mock")
    assert cli.complete_text("s", "u") == '{"ok": true}'

def test_adapter_works_inside_running_loop():
    cli = OpenJiuwenModelLLMClient(_MockModel(), "mock")
    async def inside():
        return cli.complete_text("s", "u")   # must not deadlock
    assert asyncio.run(inside()) == '{"ok": true}'

def test_runtime_bridge():
    register_model(_MockModel(), "mock")
    assert is_ready()
    assert get_llm_client() is not None

def test_monitor_rail_triggers_on_sustained_overload():
    from jiuwen_atm.integration.atm_monitor_rail import ATMMonitorRail
    register_model(_MockModel(), "mock")
    decisions = []
    rail = ATMMonitorRail(on_decision=lambda d: decisions.append(d))
    rail._bi.warmup_tasks = 8
    cyc = ["search", "scrape", "summarise", "run_code", "write_file", "analyse"]
    async def drive():
        for _ in range(8):
            await rail.after_tool_call(_FakeCtx("search"))
        for i in range(12):
            await rail.after_tool_call(_FakeCtx(cyc[i % 6], "ValueError: x" if i % 2 == 0 else ""))
    asyncio.run(drive())
    assert len(decisions) == 1
    assert "split" in decisions[0]
    assert decisions[0]["split"]  # non-empty topology

def test_monitor_rail_does_not_double_trigger():
    """Once an agent is split, the rail must not re-propose for it."""
    from jiuwen_atm.integration.atm_monitor_rail import ATMMonitorRail
    register_model(_MockModel(), "mock")
    decisions = []
    rail = ATMMonitorRail(on_decision=lambda d: decisions.append(d))
    rail._bi.warmup_tasks = 5
    async def drive():
        for _ in range(5):
            await rail.after_tool_call(_FakeCtx("search"))
        for i in range(30):
            await rail.after_tool_call(_FakeCtx(["search","run_code","write_file"][i%3], "ValueError: x"))
    asyncio.run(drive())
    assert len(decisions) == 1  # exactly one, not many
