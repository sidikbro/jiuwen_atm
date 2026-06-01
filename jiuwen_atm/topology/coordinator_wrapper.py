"""Coordinator Wrapper — hot-swap that preserves the parent's A2A identity.

Invariant I3: contract.shadow_completed must be True before calling this.
The parent keeps its agent_id and A2A address; only its role changes.
"""
from __future__ import annotations
from jiuwen_atm.models import Agent
from jiuwen_atm.safety.mutation_contract import MutationContract
from jiuwen_atm.topology.state_distiller import DistillationResult
from jiuwen_atm.topology.team_manager_adapter import (
    TeamManagerAdapter, StandaloneAdapter, ChildAgentHandle
)

_PROMPT = """You are a coordinator node for the {parent_id} role.
Route all requests to your sub-agents in order:
{child_list}
Policy: {routing_policy}
For sequential_pipeline: delegate to sub-agent 1, pass output to 2, return final result.
Do NOT fulfil requests yourself."""


def apply_coordinator_wrapper(
    parent: Agent,
    contract: MutationContract,
    distillation: DistillationResult,
    adapter: TeamManagerAdapter | None = None,
) -> tuple[Agent, list[ChildAgentHandle]]:
    """Demote parent to coordinator and instantiate children.

    Args:
        adapter: defaults to StandaloneAdapter (tests only).
                 Pass LiveTeamManagerAdapter in production.
    """
    assert contract.shadow_completed, (
        "Invariant I3 violated: shadow_completed must be True. "
        "Call verifier.run_shadow_pass() first.")

    adapter = adapter or StandaloneAdapter()
    handles: list[ChildAgentHandle] = []
    for spec in contract.children:
        ctx = distillation.context_for_role(spec.id)
        h = adapter.create_child(spec, ctx, parent.trust_level)
        handles.append(h)

    child_list = "\n".join(
        f"  {i+1}. {h.agent_id} (tools: {', '.join(s.tools) or 'none'})"
        for i, (h, s) in enumerate(zip(handles, contract.children)))
    prompt = _PROMPT.format(parent_id=parent.agent_id,
                            child_list=child_list,
                            routing_policy=contract.routing_policy)

    updated = Agent(
        agent_id=parent.agent_id,       # SAME ID — backward-compatible
        system_prompt=prompt,
        tools=[],                        # coordinator routes, never calls tools
        memory_scope=parent.memory_scope,
        trust_level=parent.trust_level,
        agent_type="coordinator_node",
        sub_agents=[h.agent_id for h in handles],
        routing_policy=contract.routing_policy,
    )
    return updated, handles


def rollback_coordinator_wrapper(
    original_parent: Agent,
    handles: list[ChildAgentHandle],
    adapter: TeamManagerAdapter,
) -> Agent:
    for h in handles:
        adapter.teardown_child(h.agent_id)
    return original_parent
