"""Topology store — persists mutation profiles and rollback history."""
from __future__ import annotations
import json, time
from dataclasses import dataclass, field
from pathlib import Path
from jiuwen_atm.safety.mutation_contract import MutationContract
from jiuwen_atm.topology.verifier import _Window as ValidationWindow


@dataclass
class TopologyProfile:
    profile_id: str
    parent_agent_id: str
    contract: MutationContract
    window: ValidationWindow = field(default_factory=ValidationWindow)
    committed: bool = False
    created_at: float = field(default_factory=time.time)
    diff_log: str = ""


class TopologyStore:
    def __init__(self, base_path: str = "/tmp/jiuwen_topology"):
        self._base = Path(base_path)
        self._base.mkdir(parents=True, exist_ok=True)

    def save(self, p: TopologyProfile) -> None:
        path = self._base / f"{p.profile_id}.json"
        path.write_text(json.dumps({
            "profile_id": p.profile_id,
            "parent_agent_id": p.parent_agent_id,
            "contract": json.loads(p.contract.to_json()),
            "committed": p.committed,
            "created_at": p.created_at,
            "diff_log": p.diff_log,
        }, indent=2))

    def load(self, profile_id: str) -> TopologyProfile | None:
        path = self._base / f"{profile_id}.json"
        if not path.exists(): return None
        d = json.loads(path.read_text())
        contract = MutationContract.from_json(json.dumps(d["contract"]))
        return TopologyProfile(
            profile_id=d["profile_id"], parent_agent_id=d["parent_agent_id"],
            contract=contract, committed=d["committed"],
            created_at=d["created_at"], diff_log=d.get("diff_log",""))

    def commit(self, profile_id: str) -> None:
        p = self.load(profile_id)
        if p: p.committed = True; self.save(p)

    def rollback(self, profile_id: str) -> None:
        p = self.load(profile_id)
        if p: p.committed = False; self.save(p)

    def list_profiles(self, parent_agent_id: str = "") -> list[TopologyProfile]:
        profiles = []
        for f in self._base.glob("*.json"):
            p = self.load(f.stem)
            if p and (not parent_agent_id or p.parent_agent_id == parent_agent_id):
                profiles.append(p)
        return sorted(profiles, key=lambda x: x.created_at)
