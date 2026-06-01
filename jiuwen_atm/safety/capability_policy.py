"""Capability policy — enforces Invariant I1 (Capability Monotonicity).

Reads from JiuwenSwarm's existing allow/ask/deny permission config.
We never write to it. A mutation plan that expands capabilities is rejected.
"""
from __future__ import annotations
from dataclasses import dataclass, field


@dataclass
class PolicyConfig:
    agent_id: str
    allowed_tools: set[str] = field(default_factory=set)
    denied_tools: set[str] = field(default_factory=set)
    memory_scope: set[str] = field(default_factory=set)
    trust_level: str = "standard"


class CapabilityPolicy:
    def __init__(self):
        self._configs: dict[str, PolicyConfig] = {}

    def register(self, config: PolicyConfig) -> None:
        self._configs[config.agent_id] = config

    def allowed_tools(self, agent_id: str) -> set[str]:
        c = self._configs.get(agent_id)
        return c.allowed_tools if c else set()

    def allowed_memory_scope(self, agent_id: str) -> set[str]:
        c = self._configs.get(agent_id)
        return c.memory_scope if c else set()

    def trust_level(self, agent_id: str) -> str:
        c = self._configs.get(agent_id)
        return c.trust_level if c else "standard"

    def check_mutation_invariant(self, children: list[dict],
                                  parent_id: str) -> tuple[bool, str]:
        """I1: ∪children.tools ⊆ parent.tools AND child.memory ⊆ parent.memory."""
        parent_tools = self.allowed_tools(parent_id)
        parent_scope = self.allowed_memory_scope(parent_id)
        all_child_tools: set[str] = set()
        for c in children:
            all_child_tools |= set(c.get("tools", []))
            child_scope = set(c.get("memory_scope", []))
            if parent_scope and not child_scope.issubset(parent_scope):
                extra = child_scope - parent_scope
                return False, (f"Child '{c.get('id')}' memory_scope {extra} "
                               f"not in parent '{parent_id}' scope. I1 violated.")
        if parent_tools and not all_child_tools.issubset(parent_tools):
            extra = all_child_tools - parent_tools
            return False, (f"Children claim tools {extra} not held by parent "
                           f"'{parent_id}'. I1 violated — LLM attempted capability expansion.")
        return True, ""


class CapabilityViolation(Exception): pass
