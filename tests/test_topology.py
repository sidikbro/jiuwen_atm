"""Tests for Feature C topology modules."""
import pytest
from jiuwen_atm.models import Agent, ShadowMode
from jiuwen_atm.safety.capability_policy import CapabilityPolicy, PolicyConfig
from jiuwen_atm.safety.mutation_contract import MutationContract, ChildSpec
from jiuwen_atm.topology.factorizer import Factorizer, FactorizationPlanSchema, ChildRoleSchema
from jiuwen_atm.topology.state_atoms import decompose_context, AtomType
from jiuwen_atm.topology.state_distiller import StateDistiller, DistillationResult
from jiuwen_atm.topology.coordinator_wrapper import (
    apply_coordinator_wrapper, rollback_coordinator_wrapper)
from jiuwen_atm.topology.team_manager_adapter import StandaloneAdapter, LiveTeamManagerAdapter
from jiuwen_atm.topology.verifier import Verifier, TaskMetrics, W_VALIDATION
from jiuwen_atm.monitoring.event_log import InMemoryEventLog
from jiuwen_atm.llm_client import MockLLMClient
from jiuwen_atm.models import BottleneckReport


@pytest.fixture
def agent():
    return Agent(
        agent_id="Research_Agent",
        system_prompt="You search, scrape, summarise, cite, and format research results.",
        tools=["search","scrape","summarise"],
        memory_scope=["urls","queries","raw_pages","task_contract","output_schema"],
    )

@pytest.fixture
def policy():
    p = CapabilityPolicy()
    p.register(PolicyConfig(
        agent_id="Research_Agent",
        allowed_tools={"search","scrape","summarise"},
        memory_scope={"urls","queries","raw_pages","task_contract","output_schema"},
    ))
    return p

@pytest.fixture
def log(): return InMemoryEventLog()

def valid_plan():
    return FactorizationPlanSchema(
        children=[
            ChildRoleSchema(id="Research_Scraper", system_prompt="Scrape URLs",
                            tools=["search","scrape"],
                            memory_scope=["urls","queries","raw_pages"], routing_order=0),
            ChildRoleSchema(id="Research_Synthesiser", system_prompt="Synthesise",
                            tools=["summarise"],
                            memory_scope=["raw_pages","task_contract","output_schema"],
                            routing_order=1),
        ],
        routing_policy="sequential_pipeline",
        rationale="Split I/O and compute to reduce role entropy",
    )

def valid_contract(parent_id="Research_Agent"):
    return MutationContract(
        parent_agent=parent_id,
        mutation_reason=["high_role_entropy"],
        children=[
            ChildSpec("Research_Scraper", ["search","scrape"], ["urls","queries","raw_pages"]),
            ChildSpec("Research_Synthesiser", ["summarise"], ["raw_pages","task_contract","output_schema"]),
        ],
        shadow_completed=True,
    )


# ── Capability invariant ──────────────────────────────────────────────────────

class TestCapabilityInvariant:
    def test_valid_subset_passes(self, policy):
        children = [
            {"id":"A","tools":["search"],"memory_scope":["urls"]},
            {"id":"B","tools":["summarise"],"memory_scope":["task_contract"]},
        ]
        ok, _ = policy.check_mutation_invariant(children, "Research_Agent")
        assert ok

    def test_new_tool_violates_invariant(self, policy):
        children = [{"id":"A","tools":["search","shell"],"memory_scope":[]}]
        ok, reason = policy.check_mutation_invariant(children, "Research_Agent")
        assert not ok
        assert "shell" in reason

    def test_new_memory_scope_violates_invariant(self, policy):
        children = [{"id":"A","tools":[],"memory_scope":["private_files"]}]
        ok, reason = policy.check_mutation_invariant(children, "Research_Agent")
        assert not ok


# ── Factorizer ────────────────────────────────────────────────────────────────

class TestFactorizer:
    def test_valid_plan_returns_contract(self, policy, log, agent):
        llm = MockLLMClient()
        llm.register("FactorizationPlanSchema", valid_plan())
        f = Factorizer(llm, policy, log)
        report = BottleneckReport("Research_Agent", 0.84, 0.5,
                                  ["high_role_entropy"], 3, True)
        contract = f.factorize(agent.agent_id, agent.system_prompt,
                               agent.tools, agent.memory_scope, report)
        assert contract is not None
        assert len(contract.children) == 2
        assert contract.invariant_check_passed

    def test_invariant_violation_returns_none(self, policy, log):
        llm = MockLLMClient()
        bad_plan = FactorizationPlanSchema(
            children=[
                ChildRoleSchema(id="Bad", system_prompt="x",
                                tools=["search","shell"], memory_scope=[], routing_order=0),
                ChildRoleSchema(id="Good", system_prompt="y",
                                tools=["summarise"], memory_scope=[], routing_order=1),
            ],
            routing_policy="sequential_pipeline", rationale="test",
        )
        llm.register("FactorizationPlanSchema", bad_plan)
        f = Factorizer(llm, policy, log)
        report = BottleneckReport("Research_Agent", 0.9, 0.5, [], 3, True)
        result = f.factorize("Research_Agent", "x", ["search","summarise"], [], report)
        assert result is None


# ── State distillation ────────────────────────────────────────────────────────

class TestStateDistiller:
    def test_i2_completeness(self, policy):
        ctx = ("I want to research AI safety.\n\nhttps://arxiv.org/abs/2301\n\n"
               "The paper discusses alignment.\n\nOutput: JSON with title, summary.")
        atoms = decompose_context(ctx)
        distiller = StateDistiller(policy)
        children = [
            {"id":"Research_Scraper","tools":["search","scrape"],"memory_scope":["urls","queries","raw_pages"]},
            {"id":"Research_Synthesiser","tools":["summarise"],"memory_scope":["raw_pages","task_contract","output_schema"]},
        ]
        result = distiller.distill(atoms, children)
        assert result.verify_completeness(atoms), \
            f"I2 violated: {result.summary()}"

    def test_credentials_go_to_quarantine(self, policy):
        ctx = "API key: sk-supersecret123\n\nSearch for AI papers."
        atoms = decompose_context(ctx)
        distiller = StateDistiller(policy)
        children = [{"id":"A","tools":["search"],"memory_scope":["urls"]}]
        result = distiller.distill(atoms, children)
        child_content = " ".join(a.content for a in result.per_role.get("A",[]))
        assert "sk-supersecret123" not in child_content

    def test_user_goal_goes_to_shared(self, policy):
        ctx = "I need to find recent AI papers.\n\nhttps://arxiv.org"
        atoms = decompose_context(ctx)
        distiller = StateDistiller(policy)
        children = [
            {"id":"S","tools":["search"],"memory_scope":["urls"]},
            {"id":"Y","tools":[],"memory_scope":["raw_pages"]},
        ]
        result = distiller.distill(atoms, children)
        assert any(a.type == AtomType.USER_GOAL for a in result.shared)


# ── Coordinator wrapper ───────────────────────────────────────────────────────

class TestCoordinatorWrapper:
    def test_parent_keeps_same_id(self, agent):

        distillation = DistillationResult(
            per_role={"Research_Scraper":[],"Research_Synthesiser":[]})
        contract = valid_contract()
        updated, handles = apply_coordinator_wrapper(agent, contract, distillation)
        assert updated.agent_id == "Research_Agent"
        assert updated.agent_type == "coordinator_node"
        assert len(updated.tools) == 0
        assert len(handles) == 2

    def test_shadow_not_completed_raises(self, agent):

        contract = MutationContract(
            parent_agent="Research_Agent",
            children=[ChildSpec("A",[],[])],
            shadow_completed=False,
        )
        with pytest.raises(AssertionError, match="shadow_completed"):
            apply_coordinator_wrapper(agent, contract,
                                      DistillationResult(per_role={"A":[]}))

    def test_rollback_tears_down_children(self, agent):

        adapter = StandaloneAdapter()
        contract = valid_contract()
        distillation = DistillationResult(
            per_role={"Research_Scraper":[],"Research_Synthesiser":[]})
        updated, handles = apply_coordinator_wrapper(agent, contract, distillation, adapter)
        restored = rollback_coordinator_wrapper(agent, handles, adapter)
        assert restored.agent_type == "worker"
        assert "Research_Scraper" not in adapter._children


# ── TeamManager adapter ───────────────────────────────────────────────────────

class TestTeamManagerAdapter:
    def test_standalone_creates_agent(self):
        adapter = StandaloneAdapter()
        spec = ChildSpec("Research_Scraper", ["search","scrape"], ["urls"])
        h = adapter.create_child(spec, "context", "standard")
        assert h.agent_id == "Research_Scraper"
        assert not adapter.is_live()

    def test_standalone_teardown(self):
        adapter = StandaloneAdapter()
        spec = ChildSpec("child_1", [], [])
        adapter.create_child(spec, "", "standard")
        adapter.teardown_child("child_1")
        assert "child_1" not in adapter._children

    def test_live_adapter_raises_without_team_manager(self):
        with pytest.raises(RuntimeError, match="TeamManager"):
            LiveTeamManagerAdapter(team_manager=None)


# ── Verifier / anti-oscillation ──────────────────────────────────────────────

class TestVerifier:
    def test_rollback_triggers_cooldown(self):
        v = Verifier()
        v.record_pre_task("a", TaskMetrics(success=True))
        for _ in range(3):
            v.record_post_task("a", TaskMetrics(success=False))
        assert v.should_rollback("a")
        assert v.in_cooldown("a")

    def test_cooldown_is_exponential(self):
        v = Verifier()
        v.record_pre_task("a", TaskMetrics(success=True))
        for _ in range(2): v.record_post_task("a", TaskMetrics(success=False))
        v.should_rollback("a")
        c1 = v._cooldown.get("a", 0)
        v.reset_window("a")
        v.record_pre_task("a", TaskMetrics(success=True))
        for _ in range(2): v.record_post_task("a", TaskMetrics(success=False))
        v.should_rollback("a")
        c2 = v._cooldown.get("a", 0)
        assert c2 > c1

    def test_commit_requires_w_validation_tasks(self):
        v = Verifier()
        v.record_pre_task("a", TaskMetrics(success=True))
        for _ in range(W_VALIDATION - 1):
            v.record_post_task("a", TaskMetrics(success=True))
        assert not v.should_commit("a")
        v.record_post_task("a", TaskMetrics(success=True))
        assert v.should_commit("a")
