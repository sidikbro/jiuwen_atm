"""TeamManager adapter — integration point for live JiuwenSwarm runtime.

StandaloneAdapter   → plain Agent objects (tests, standalone eval)
LiveTeamManagerAdapter → TeamManager + TeamAgentSpec (production)

IMPORTANT: Before implementing LiveTeamManagerAdapter, read:
  - docs/en/DistributedTeam.md
  - jiuwenswarm/agents/harness/team/team_manager.py
  - jiuwenswarm/agents/harness/team/config_loader.py

Child agents must be created as TeamAgentSpec entries registered through
TeamManager, not as plain Python objects — otherwise they are invisible
to A2A routing and the agent registry.
"""
from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass
from jiuwen_atm.models import Agent
from jiuwen_atm.safety.mutation_contract import ChildSpec


@dataclass
class ChildAgentHandle:
    agent_id: str
    agent: Agent
    live_handle: object = None  # TeamAgentSpec in production


class TeamManagerAdapter(ABC):
    @abstractmethod
    def create_child(self, spec: ChildSpec, initial_context: str,
                     parent_trust_level: str) -> ChildAgentHandle: ...
    @abstractmethod
    def teardown_child(self, agent_id: str) -> None: ...
    @abstractmethod
    def is_live(self) -> bool: ...


class StandaloneAdapter(TeamManagerAdapter):
    """For tests and standalone development. NOT for production.

    Created agents are not registered in the JiuwenSwarm agent registry
    and cannot be reached via A2A routing.
    """
    def __init__(self):
        self._children: dict[str, ChildAgentHandle] = {}

    def create_child(self, spec, initial_context, parent_trust_level):
        agent = Agent(
            agent_id=spec.id,
            system_prompt=f"You are {spec.id}.\n{initial_context[:1000]}",
            tools=spec.tools, memory_scope=spec.memory_scope,
            trust_level=parent_trust_level, agent_type="worker",
        )
        h = ChildAgentHandle(agent_id=spec.id, agent=agent)
        self._children[spec.id] = h
        return h

    def teardown_child(self, agent_id): self._children.pop(agent_id, None)
    def is_live(self) -> bool: return False


class LiveTeamManagerAdapter(TeamManagerAdapter):
    """Production adapter — STUB. Implement during Weeks 6-7.

    Steps:
    1. Import TeamManager from jiuwenswarm.agents.harness.team.team_manager
    2. Import load_team_spec_dict from config_loader
    3. Build TeamAgentSpec from ChildSpec + initial_context
    4. Call TeamManager to register the member
    5. Register with agent registry if distributed mode
    """
    def __init__(self, team_manager=None):
        if team_manager is None:
            raise RuntimeError(
                "LiveTeamManagerAdapter requires a live TeamManager. "
                "See topology/team_manager_adapter.py docstring.")
        self._tm = team_manager

    def create_child(self, spec, initial_context, parent_trust_level):
        raise NotImplementedError(
            "Implement LiveTeamManagerAdapter.create_child(). "
            "See topology/team_manager_adapter.py for instructions.")

    def teardown_child(self, agent_id):
        raise NotImplementedError

    def is_live(self) -> bool: return True
