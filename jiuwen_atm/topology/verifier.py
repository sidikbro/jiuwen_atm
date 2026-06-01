"""Verifier — shadow mode gating + validation window + commit/rollback.

Three-phase progression: observe_only → shadow_mutate → live_mutate.
Anti-oscillation: exponential cooldown (N×2^j tasks) after failed mutations.
"""
from __future__ import annotations
import time
from dataclasses import dataclass, field
from jiuwen_atm.models import ShadowMode
from jiuwen_atm.safety.mutation_contract import MutationContract
from jiuwen_atm.monitoring.event_log import EventLog, InMemoryEventLog

W_VALIDATION = 5
N_COOLDOWN_BASE = 10
MAX_COOLDOWN = 160


@dataclass
class TaskMetrics:
    success: bool
    memory_exposure_events: int = 0


@dataclass
class _Window:
    pre:  list[TaskMetrics] = field(default_factory=list)
    post: list[TaskMetrics] = field(default_factory=list)

    def should_commit(self) -> bool:
        if len(self.post) < W_VALIDATION: return False
        return (self._sr(self.post) >= self._sr(self.pre)
                and self._avg_exp(self.post) <= self._avg_exp(self.pre))

    def should_rollback(self) -> bool:
        if len(self.post) < 2: return False
        return (self._sr(self.post) < self._sr(self.pre)
                or self._avg_exp(self.post) > self._avg_exp(self.pre))

    @staticmethod
    def _sr(m: list[TaskMetrics]) -> float:
        return sum(1 for x in m if x.success)/len(m) if m else 0.0

    @staticmethod
    def _avg_exp(m: list[TaskMetrics]) -> float:
        return sum(x.memory_exposure_events for x in m)/len(m) if m else 0.0


class Verifier:
    def __init__(self, event_log: EventLog | None = None):
        self._log = event_log or InMemoryEventLog()
        self._windows:  dict[str, _Window] = {}
        self._mode:     dict[str, ShadowMode] = {}
        self._cooldown: dict[str, int] = {}
        self._failures: dict[str, int] = {}

    def get_mode(self, a: str) -> ShadowMode:
        return self._mode.get(a, ShadowMode.OBSERVE_ONLY)

    def set_mode(self, a: str, mode: ShadowMode) -> None:
        self._mode[a] = mode

    def in_cooldown(self, a: str) -> bool:
        return self._cooldown.get(a, 0) > 0

    def tick_cooldown(self, a: str) -> None:
        if self._cooldown.get(a, 0) > 0:
            self._cooldown[a] -= 1

    def run_shadow_pass(self, agent_id: str, contract: MutationContract,
                        task_input: str = "") -> bool:
        if not contract.children or not all(c.id for c in contract.children):
            return False
        contract.shadow_completed = True
        self._log.record("mutation_shadow_pass", agent_id=agent_id,
                         contract_id=contract.contract_id,
                         children=[c.id for c in contract.children])
        return True

    def record_pre_task(self, a: str, m: TaskMetrics) -> None:
        self._win(a).pre.append(m)

    def record_post_task(self, a: str, m: TaskMetrics) -> None:
        self._win(a).post.append(m)

    def should_commit(self, a: str) -> bool:
        return self._win(a).should_commit()

    def should_rollback(self, a: str) -> bool:
        if self._win(a).should_rollback():
            n = self._failures.get(a, 0) + 1
            self._failures[a] = n
            cooldown = min(N_COOLDOWN_BASE * (2 ** (n-1)), MAX_COOLDOWN)
            self._cooldown[a] = int(cooldown)
            self._log.record("mutation_rollback", agent_id=a,
                             cooldown_tasks=cooldown, failures=n)
            return True
        return False

    def reset_window(self, a: str) -> None:
        self._windows[a] = _Window()

    def _win(self, a: str) -> _Window:
        if a not in self._windows: self._windows[a] = _Window()
        return self._windows[a]
