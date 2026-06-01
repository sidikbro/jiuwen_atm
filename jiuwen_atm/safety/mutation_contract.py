"""Mutation contract — machine-checkable audit record for every topology mutation."""
from __future__ import annotations
import json, time, uuid
from dataclasses import dataclass, field, asdict
from jiuwen_atm.safety.capability_policy import CapabilityPolicy


@dataclass
class ChildSpec:
    id: str
    tools: list[str]
    memory_scope: list[str]
    forbidden_tools: list[str] = field(default_factory=list)


@dataclass
class MutationContract:
    contract_id: str = field(
        default_factory=lambda: f"mc_{int(time.time())}_{uuid.uuid4().hex[:6]}")
    parent_agent: str = ""
    mutation_reason: list[str] = field(default_factory=list)
    children: list[ChildSpec] = field(default_factory=list)
    routing_policy: str = "sequential_pipeline"
    capability_invariant: str = "children_union_subset_of_parent"
    rollback_trigger: str = "success_rate_drop OR exposure_increase"
    shadow_completed: bool = False
    committed: bool = False
    created_at: float = field(default_factory=time.time)
    invariant_check_passed: bool = False

    def verify_invariants(self, policy: CapabilityPolicy) -> tuple[bool, str]:
        children_dicts = [{"id":c.id,"tools":c.tools,"memory_scope":c.memory_scope}
                          for c in self.children]
        ok, reason = policy.check_mutation_invariant(children_dicts, self.parent_agent)
        self.invariant_check_passed = ok
        return ok, reason

    def to_json(self) -> str:
        d = asdict(self)
        return json.dumps(d, indent=2)

    @classmethod
    def from_json(cls, s: str) -> "MutationContract":
        d = json.loads(s)
        d["children"] = [ChildSpec(**c) for c in d.get("children", [])]
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def diff_log(self, parent_tools: list[str]) -> str:
        before = (f"BEFORE: {self.parent_agent} [worker]\n"
                  f"        tools: {' + '.join(parent_tools)}\n"
                  f"        triggered_by: {', '.join(self.mutation_reason)}")
        children = "\n".join(
            f"  |-- {c.id}  tools: {', '.join(c.tools) or '(none)'}"
            for c in self.children)
        after = (f"AFTER:  {self.parent_agent} [coordinator] → {self.routing_policy}\n"
                 + children + "\n"
                 f"  I1: {'PASS' if self.invariant_check_passed else 'FAIL'}\n"
                 f"  shadow: {'PASS' if self.shadow_completed else 'PENDING'}\n"
                 f"  committed: {'YES' if self.committed else 'PENDING'}")
        return before + "\n\n" + after
