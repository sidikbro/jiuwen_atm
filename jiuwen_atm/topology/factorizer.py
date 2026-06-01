"""Factorizer — simplified CRE.

One structured LLM call → FactorizationPlan.
Python code enforces Invariant I1 after every LLM response.
If the plan violates I1, it is rejected — no retry, no correction.
The Bottleneck Index will re-trigger on the next tick.
"""
from __future__ import annotations
from pydantic import BaseModel, Field
from jiuwen_atm.llm_client import LLMClient
from jiuwen_atm.models import BottleneckReport
from jiuwen_atm.safety.capability_policy import CapabilityPolicy
from jiuwen_atm.safety.mutation_contract import MutationContract, ChildSpec
from jiuwen_atm.monitoring.event_log import EventLog, InMemoryEventLog


class ChildRoleSchema(BaseModel):
    id: str = Field(description="snake_case identifier, e.g. 'research_scraper'")
    system_prompt: str = Field(description="Focused single-responsibility prompt")
    tools: list[str] = Field(description="Strict subset of parent's tool list")
    memory_scope: list[str] = Field(description="Atom types this role may access")
    routing_order: int = Field(default=0)


class FactorizationPlanSchema(BaseModel):
    children: list[ChildRoleSchema] = Field(min_length=2, max_length=4)
    routing_policy: str = Field(default="sequential_pipeline")
    rationale: str = Field(description="One sentence explaining the split")


_SYS = """You are an AI architect specialising in multi-agent system design.
Split the overloaded agent into 2-4 specialised, mutually exclusive sub-roles.
Rules:
- Each sub-role must have a SINGLE focused responsibility.
- Children's tools must be a STRICT SUBSET of the parent's tools.
- No child may claim a tool the parent does not have.
- routing_order: 0 = first to run in sequential pipeline."""

_USER = """Parent agent:
  id: {agent_id}
  system_prompt: {prompt}
  tools: {tools}
  memory_scope: {scope}

Bottleneck: {summary}

Produce the factorisation plan."""


class Factorizer:
    def __init__(self, llm_client: LLMClient, policy: CapabilityPolicy,
                 event_log: EventLog | None = None):
        self._llm = llm_client
        self._policy = policy
        self._log = event_log or InMemoryEventLog()

    def factorize(self, agent_id: str, system_prompt: str,
                  tools: list[str], memory_scope: list[str],
                  report: BottleneckReport) -> MutationContract | None:
        user = _USER.format(agent_id=agent_id, prompt=system_prompt[:600],
                            tools=tools, scope=memory_scope, summary=report.summary())
        try:
            plan: FactorizationPlanSchema = self._llm.complete_structured(
                _SYS, user, FactorizationPlanSchema, max_tokens=1024)
        except Exception as e:
            self._log.record("mutation_proposed", agent_id=agent_id,
                             status="llm_error", error=str(e))
            return None

        children = [
            ChildSpec(id=c.id, tools=c.tools, memory_scope=c.memory_scope,
                      forbidden_tools=[t for t in tools if t not in c.tools])
            for c in sorted(plan.children, key=lambda x: x.routing_order)
        ]
        contract = MutationContract(
            parent_agent=agent_id,
            mutation_reason=report.dominant_signals,
            children=children,
            routing_policy=plan.routing_policy,
        )
        ok, reason = contract.verify_invariants(self._policy)
        if not ok:
            self._log.record("mutation_proposed", agent_id=agent_id,
                             status="I1_violated", reason=reason)
            return None

        self._log.record("mutation_proposed", agent_id=agent_id,
                         status="accepted", children=[c.id for c in children])
        return contract
