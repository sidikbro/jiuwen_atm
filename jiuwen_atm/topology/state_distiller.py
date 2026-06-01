"""Role-Conditioned State Distillation — Invariant I2.

Every atom must be assigned to exactly one destination:
  shared | one specific child | quarantine

Nothing is silently dropped.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from jiuwen_atm.topology.state_atoms import (
    StateAtom, AtomType, SecurityLabel,
    SHARED_TYPES, ALWAYS_QUARANTINE,
)
from jiuwen_atm.safety.capability_policy import CapabilityPolicy


@dataclass
class DistillationResult:
    shared:     list[StateAtom] = field(default_factory=list)
    per_role:   dict[str, list[StateAtom]] = field(default_factory=dict)
    quarantine: list[StateAtom] = field(default_factory=list)

    def verify_completeness(self, original_atoms: list[StateAtom]) -> bool:
        total = (len(self.shared)
                 + sum(len(v) for v in self.per_role.values())
                 + len(self.quarantine))
        return total == len(original_atoms)

    def context_for_role(self, role_id: str) -> str:
        atoms = self.shared + self.per_role.get(role_id, [])
        return "\n\n".join(a.content for a in atoms)

    def summary(self) -> str:
        roles = {k: len(v) for k, v in self.per_role.items()}
        return f"shared={len(self.shared)} roles={roles} quarantine={len(self.quarantine)}"


class StateDistiller:
    def __init__(self, policy: CapabilityPolicy):
        self._policy = policy

    def distill(self, atoms: list[StateAtom],
                children: list[dict]) -> DistillationResult:
        result = DistillationResult(per_role={c["id"]: [] for c in children})
        assigned: set[str] = set()

        for atom in atoms:
            dest = self._route(atom, children)
            assigned.add(atom.atom_id)
            if dest == "_quarantine":
                result.quarantine.append(atom)
            elif dest == "_shared":
                result.shared.append(atom)
            else:
                result.per_role[dest].append(atom)

        assert len(assigned) == len(atoms), "Atom routing lost some atoms"
        assert result.verify_completeness(atoms), \
            f"I2 violated: {len(atoms)} in, " \
            f"{len(result.shared)+sum(len(v) for v in result.per_role.values())+len(result.quarantine)} out"
        return result

    def _route(self, atom: StateAtom, children: list[dict]) -> str:
        if atom.type in ALWAYS_QUARANTINE: return "_quarantine"
        if atom.pl_level >= 3: return "_quarantine"
        if atom.type in SHARED_TYPES: return "_shared"
        for c in children:
            scope = set(c.get("memory_scope", []))
            if (atom.type.value in scope
                    or any(atom.type.value in s or s in atom.type.value for s in scope)):
                return c["id"]
        if atom.security_label == SecurityLabel.WEB_UNTRUSTED:
            for c in children:
                if any(t in c.get("tools", []) for t in ("search","scrape","browse")):
                    return c["id"]
            return "_quarantine"
        return "_quarantine"
