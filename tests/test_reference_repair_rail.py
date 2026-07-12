"""Tests for ReferenceRepairRail: grounded substitution + diagnostic
escalation for registry-miss / permission-denied failures."""
import asyncio
import pytest

from jiuwen_atm.rails.base_compat import AgentCallbackContext
from jiuwen_atm.rails.reference_repair_rail import ReferenceRepairRail, _ReferenceMatchResponse
from jiuwen_atm.llm_client import MockLLMClient
from jiuwen_atm.monitoring.event_log import InMemoryEventLog
from jiuwen_atm.monitoring.repair_knowledge_store import RepairKnowledgeStore


def run(coro):
    return asyncio.run(coro)


def make_ctx(tool_name="Task", exc_type="", exc_status="", exc_summary="",
            tool_args=None, subagent_names=None, tool_names=None):
    ctx = AgentCallbackContext(agent_id="leader_1")
    ctx.tool_inputs.tool_name = tool_name
    ctx.tool_inputs.exception_type = exc_type
    ctx.tool_inputs.exception_status = exc_status
    ctx.tool_inputs.exception_summary = exc_summary
    ctx.tool_inputs.tool_args = tool_args or {}
    ctx.agent_ref.subagent_names = subagent_names or []
    ctx.agent_ref.tool_names = tool_names or []
    return ctx


def registry_miss_ctx(requested="general-purpose", available=None):
    return make_ctx(
        exc_type="BaseError",
        exc_status="DEEPAGENT_CREATE_SUBAGENT_NOT_FOUND",
        exc_summary=f"Subagent spec not found: {requested}",
        tool_args={"subagent_type": requested, "prompt": "go look into X"},
        subagent_names=available or [],
    )


class TestRegistryMissSubstitution:
    @pytest.fixture
    def log(self): return InMemoryEventLog()

    @pytest.fixture
    def store(self, tmp_path): return RepairKnowledgeStore(path=tmp_path / "rks.json")

    def test_substitutes_from_closed_candidate_list(self, log, store):
        llm = MockLLMClient()
        llm.register("_ReferenceMatchResponse", _ReferenceMatchResponse(
            chosen="property-researcher", confidence=0.9, explanation="closest fit"))
        rail = ReferenceRepairRail(llm, log, store)
        ctx = registry_miss_ctx(available=["explore_agent", "property-researcher"])
        run(rail.before_tool_call(ctx))
        assert ctx.tool_inputs.repair_applied
        assert ctx.tool_inputs.corrected_args["subagent_type"] == "property-researcher"
        assert len(log.query(event_type="reference_repair_success")) == 1

    def test_llm_choosing_none_escalates_without_substitution(self, log, store):
        llm = MockLLMClient()
        llm.register("_ReferenceMatchResponse", _ReferenceMatchResponse(
            chosen="NONE", confidence=0.9, explanation="nothing fits"))
        rail = ReferenceRepairRail(llm, log, store)
        ctx = registry_miss_ctx(available=["explore_agent"])
        run(rail.before_tool_call(ctx))
        assert not ctx.tool_inputs.repair_applied
        assert len(log.query(event_type="reference_repair_escalate")) == 1

    def test_llm_choosing_a_name_outside_the_candidate_list_is_rejected(self, log, store):
        """The LLM is never trusted blindly: an answer outside the closed
        candidate set must be treated exactly like NONE."""
        llm = MockLLMClient()
        llm.register("_ReferenceMatchResponse", _ReferenceMatchResponse(
            chosen="totally-made-up-agent", confidence=0.95, explanation="..."))
        rail = ReferenceRepairRail(llm, log, store)
        ctx = registry_miss_ctx(available=["explore_agent"])
        run(rail.before_tool_call(ctx))
        assert not ctx.tool_inputs.repair_applied
        assert len(log.query(event_type="reference_repair_escalate")) == 1

    def test_low_confidence_does_not_apply(self, log, store):
        llm = MockLLMClient()
        llm.register("_ReferenceMatchResponse", _ReferenceMatchResponse(
            chosen="explore_agent", confidence=0.3, explanation="not sure"))
        rail = ReferenceRepairRail(llm, log, store)
        ctx = registry_miss_ctx(available=["explore_agent"])
        run(rail.before_tool_call(ctx))
        assert not ctx.tool_inputs.repair_applied

    def test_no_candidates_escalates_without_calling_llm(self, log, store):
        llm = MockLLMClient()
        rail = ReferenceRepairRail(llm, log, store)
        ctx = registry_miss_ctx(available=[])
        run(rail.before_tool_call(ctx))
        assert not ctx.tool_inputs.repair_applied
        assert llm.call_count == 0
        assert len(log.query(event_type="reference_repair_escalate")) == 1

    def test_recalled_fix_is_applied_without_an_llm_call(self, log, store):
        store.remember("Task|registry_miss|general-purpose",
                       {"chosen": "property-researcher"}, 0.9)
        llm = MockLLMClient()  # no response registered -- would raise if called
        rail = ReferenceRepairRail(llm, log, store)
        ctx = registry_miss_ctx(available=["explore_agent", "property-researcher"])
        run(rail.before_tool_call(ctx))
        assert ctx.tool_inputs.corrected_args["subagent_type"] == "property-researcher"
        assert llm.call_count == 0

    def test_stale_recalled_fix_not_in_current_candidates_falls_back_to_llm(self, log, store):
        store.remember("Task|registry_miss|general-purpose",
                       {"chosen": "no-longer-registered"}, 0.9)
        llm = MockLLMClient()
        llm.register("_ReferenceMatchResponse", _ReferenceMatchResponse(
            chosen="explore_agent", confidence=0.85, explanation="fresh pick"))
        rail = ReferenceRepairRail(llm, log, store)
        ctx = registry_miss_ctx(available=["explore_agent"])
        run(rail.before_tool_call(ctx))
        assert ctx.tool_inputs.corrected_args["subagent_type"] == "explore_agent"
        assert llm.call_count == 1


class TestPermissionDenied:
    @pytest.fixture
    def log(self): return InMemoryEventLog()

    def test_never_substitutes_even_with_candidates_available(self, log):
        llm = MockLLMClient()
        rail = ReferenceRepairRail(llm, log, RepairKnowledgeStore(path="/tmp/does-not-matter.json"))
        ctx = make_ctx(exc_type="PermissionDeniedError",
                      exc_summary="operation not permitted",
                      tool_args={"path": "/etc/passwd"},
                      subagent_names=["explore_agent"])
        run(rail.before_tool_call(ctx))
        assert not ctx.tool_inputs.repair_applied
        assert llm.call_count == 0  # never even attempts a substitution call
        events = log.query(event_type="reference_repair_permission_diagnostic")
        assert len(events) == 1


class TestBudgetAndDeferral:
    @pytest.fixture
    def log(self): return InMemoryEventLog()

    def test_non_handled_tier_is_ignored(self, log):
        llm = MockLLMClient()
        rail = ReferenceRepairRail(llm, log, RepairKnowledgeStore(path="/tmp/does-not-matter2.json"))
        ctx = make_ctx(exc_type="ValidationError", exc_summary="expected str got int")
        run(rail.before_tool_call(ctx))
        assert not ctx.tool_inputs.repair_applied
        assert log.count == 0  # left entirely to ToolRepairRail

    def test_budget_exhausts_after_max_attempts(self, log, tmp_path):
        llm = MockLLMClient()
        llm.register("_ReferenceMatchResponse", _ReferenceMatchResponse(
            chosen="NONE", confidence=0.9, explanation="never fits"))
        store = RepairKnowledgeStore(path=tmp_path / "rks.json")
        rail = ReferenceRepairRail(llm, log, store)
        rail._max_attempts = 2
        for _ in range(3):
            ctx = registry_miss_ctx(available=["explore_agent"])
            run(rail.before_tool_call(ctx))
        assert len(log.query(event_type="reference_repair_budget_exhausted")) == 1

    def test_success_resets_budget(self, log, tmp_path):
        llm = MockLLMClient()
        llm.register("_ReferenceMatchResponse", _ReferenceMatchResponse(
            chosen="explore_agent", confidence=0.9, explanation="fits"))
        store = RepairKnowledgeStore(path=tmp_path / "rks.json")
        rail = ReferenceRepairRail(llm, log, store)
        ctx = registry_miss_ctx(available=["explore_agent"])
        run(rail.before_tool_call(ctx))
        ok_ctx = make_ctx(tool_name="Task", tool_args={})  # no exception -> success
        run(rail.after_tool_call(ok_ctx))
        assert rail._attempts.get(("leader_1", "Task")) is None
