"""ATM Pipeline — full Feature C orchestrator.

Wires: telemetry → bottleneck_index → factorizer → state_distiller
       → coordinator_wrapper → verifier → topology_store

PRODUCTION INTEGRATION NOTES
  1. Replace StandaloneAdapter with LiveTeamManagerAdapter.
     See topology/team_manager_adapter.py.
  2. Call on_tick() from AgentServer's message handler every N interactions.
  3. Call on_task_complete() from the session completion callback.
  4. enable_live_mutate() requires explicit operator/config approval.
"""
from __future__ import annotations
import warnings
from dataclasses import dataclass
from jiuwen_atm import config
from jiuwen_atm.models import Agent, ShadowMode
from jiuwen_atm.monitoring.telemetry import AgentTelemetry
from jiuwen_atm.monitoring.bottleneck_index import BottleneckIndex
from jiuwen_atm.monitoring.event_log import EventLog, InMemoryEventLog
from jiuwen_atm.safety.capability_policy import CapabilityPolicy
from jiuwen_atm.topology.factorizer import Factorizer
from jiuwen_atm.topology.state_atoms import decompose_context
from jiuwen_atm.topology.state_distiller import StateDistiller
from jiuwen_atm.topology.coordinator_wrapper import (
    apply_coordinator_wrapper, rollback_coordinator_wrapper)
from jiuwen_atm.topology.team_manager_adapter import (
    TeamManagerAdapter, StandaloneAdapter, ChildAgentHandle)
from jiuwen_atm.topology.verifier import Verifier, TaskMetrics
from jiuwen_atm.topology.topology_store import TopologyStore, TopologyProfile
from jiuwen_atm.llm_client import LLMClient


@dataclass
class MutationResult:
    triggered: bool = False
    shadow_passed: bool = False
    went_live: bool = False
    committed: bool = False
    rolled_back: bool = False
    profile_id: str = ""
    reason: str = ""


class ATMPipeline:
    """End-to-end ATM pipeline. Call on_tick() every N agent interactions."""

    def __init__(
        self,
        llm_client: LLMClient,
        telemetry: AgentTelemetry,
        policy: CapabilityPolicy,
        event_log: EventLog | None = None,
        store: TopologyStore | None = None,
        adapter: TeamManagerAdapter | None = None,
        bi_warmup: int = config.BI_WARMUP_TICKS,
        bi_trigger_k: int = config.BI_TRIGGER_K,
    ):
        self._telemetry = telemetry
        self._policy = policy
        self._log = event_log or InMemoryEventLog()
        self._store = store or TopologyStore()
        self._adapter = adapter or StandaloneAdapter()
        self._bi = BottleneckIndex(warmup_tasks=bi_warmup, trigger_k=bi_trigger_k)
        self._factorizer = Factorizer(llm_client, policy, self._log)
        self._distiller = StateDistiller(policy)
        self._verifier = Verifier(self._log)
        self._active_agents: dict[str, Agent] = {}
        self._active_children: dict[str, list[ChildAgentHandle]] = {}
        self._active_profiles: dict[str, str] = {}

        if not self._adapter.is_live():
            warnings.warn(
                "ATMPipeline using StandaloneAdapter. Child agents will NOT be "
                "registered in JiuwenSwarm's agent registry. "
                "Pass adapter=LiveTeamManagerAdapter(...) for production.",
                RuntimeWarning, stacklevel=2)

    def on_tick(self, agent: Agent, agent_context: str = "", tick: int = 0) -> MutationResult:
        """Call every N agent interactions. Returns what (if anything) happened."""
        aid = agent.agent_id
        self._active_agents[aid] = agent

        self._verifier.tick_cooldown(aid)
        if self._verifier.in_cooldown(aid):
            return MutationResult(reason="in_cooldown")

        metrics = self._telemetry.snapshot(aid, tick=tick)
        b = self._bi.compute(metrics)
        self._bi.record(aid, b)

        if not self._bi.warmup_done(aid):
            return MutationResult(reason="warmup_in_progress")

        tau = self._bi.tau(aid)
        report = self._bi.report(aid, b, tau, metrics)

        if not report.should_mutate:
            if b <= tau:
                reason = f"B_i={b:.3f} <= tau={tau:.3f}"
            else:
                reason = (f"B_i={b:.3f} > tau={tau:.3f}, sustaining "
                          f"{report.consecutive_ticks_above_tau}/{self._bi.trigger_k}")
            return MutationResult(reason=reason)

        self._log.record("bottleneck_detected", agent_id=aid,
                         b_i=b, tau=tau, signals=report.dominant_signals)
        self._bi.reset_consecutive(aid)
        result = MutationResult(triggered=True)

        # Phase 2: factorisation (LLM call + I1 check)
        contract = self._factorizer.factorize(
            aid, agent.system_prompt, agent.tools, agent.memory_scope, report)
        if contract is None:
            result.reason = "factorisation_failed_or_I1_violated"
            return result

        # Phase 3: state distillation (I2 enforced by assertion)
        atoms = decompose_context(agent_context)
        children_dicts = [{"id":c.id,"tools":c.tools,"memory_scope":c.memory_scope}
                          for c in contract.children]
        distillation = self._distiller.distill(atoms, children_dicts)

        # Phase 4: shadow pass (I3 gate)
        if not self._verifier.run_shadow_pass(aid, contract, agent_context[:500]):
            result.reason = "shadow_pass_failed"
            return result
        result.shadow_passed = True

        if self._verifier.get_mode(aid) != ShadowMode.LIVE_MUTATE:
            result.reason = f"mode={self._verifier.get_mode(aid).value}: shadow passed, live not enabled"
            return result

        # Phase 5: coordinator wrapper hot-swap
        updated, handles = apply_coordinator_wrapper(
            agent, contract, distillation, self._adapter)
        self._active_agents[aid] = updated
        self._active_children[aid] = handles
        for h in handles:
            self._active_agents[h.agent_id] = h.agent

        profile = TopologyProfile(
            profile_id=contract.contract_id,
            parent_agent_id=aid,
            contract=contract,
            diff_log=contract.diff_log(agent.tools),
        )
        self._store.save(profile)
        self._active_profiles[aid] = contract.contract_id
        result.went_live = True
        result.profile_id = contract.contract_id
        self._log.record("mutation_live", agent_id=aid,
                         contract_id=contract.contract_id,
                         children=[h.agent_id for h in handles])
        return result

    def on_task_complete(self, agent_id: str, success: bool,
                         exposure_events: int = 0) -> None:
        profile_id = self._active_profiles.get(agent_id, "")
        m = TaskMetrics(success=success, memory_exposure_events=exposure_events)
        mode = self._verifier.get_mode(agent_id)

        if mode == ShadowMode.OBSERVE_ONLY:
            self._verifier.record_pre_task(agent_id, m)
        else:
            self._verifier.record_post_task(agent_id, m)
            if self._verifier.should_commit(agent_id) and profile_id:
                self._store.commit(profile_id)
                self._log.record("mutation_committed", agent_id=agent_id,
                                 profile_id=profile_id)
            elif self._verifier.should_rollback(agent_id):
                if profile_id: self._store.rollback(profile_id)
                children = self._active_children.pop(agent_id, [])
                for h in children:
                    self._adapter.teardown_child(h.agent_id)
                    self._active_agents.pop(h.agent_id, None)

    def get_agent(self, agent_id: str) -> Agent | None:
        return self._active_agents.get(agent_id)

    def enable_live_mutate(self, agent_id: str) -> None:
        """Promote to live_mutate. Requires explicit operator approval."""
        self._verifier.set_mode(agent_id, ShadowMode.LIVE_MUTATE)
