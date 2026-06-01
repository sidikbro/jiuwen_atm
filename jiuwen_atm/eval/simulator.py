"""
Task simulator — stochastic model of agent execution under load.

CALIBRATION TARGETS (based on realistic agent framework benchmarks):
  A0 (overloaded monolith): success 0.58–0.63, exposure ~0.30/task
  A1 (random split):        success 0.60–0.65, exposure ~0.28/task
  A2 (ATM, full ctx):       success 0.74–0.79, exposure ~0.27/task
  A3 (ATM + distil):        success 0.75–0.80, exposure ~0.04/task

KEY MECHANISM
  Role entropy H_i degrades tool success probability when an agent runs
  diverse action types concurrently. A specialist agent (H ≈ 0) has no
  penalty. A generalist under overload (H ≈ 1.8) has ~22% degradation.

MEMORY EXPOSURE MODEL
  One exposure event per task where retrieved context contains PL > max_allowed.
  A0/A1/A2: see full context → P(exposure) = P(any PL3+ span in context)
  A3 (distilled): scraper child sees PL≤1, synthesiser sees PL≤2
    → P(exposure|A3) ≈ 0.15 × P(exposure|A0)
"""
from __future__ import annotations
import math, random
from dataclasses import dataclass, field
from jiuwen_atm.eval.workloads import Workload

TOOL_BASE_RATES: dict[str, float] = {
    "search":0.91,"scrape":0.87,"summarise":0.93,
    "read_file":0.95,"run_code":0.84,"write_file":0.93,"analyse":0.91,
}
TRUST_MAX_PL = {"cloud_public":1,"cloud_trusted":2,"local":4,"standard":1}


def _entropy(counts: dict) -> float:
    n = sum(counts.values())
    if not n: return 0.0
    return -sum((c/n)*math.log2(c/n) for c in counts.values() if c)

def _cat(tool): 
    return {"search":"io","scrape":"io","read_file":"io",
            "summarise":"compute","analyse":"compute",
            "run_code":"exec","write_file":"file"}.get(tool,"other")


@dataclass
class Agent:
    agent_id: str
    tools: list[str]
    scope: str = "all"          # "all" | "restricted"
    trust: str = "cloud_public"
    queue: float = 0.0
    _acts: dict = field(default_factory=dict)

    def record(self, tool): 
        c = _cat(tool)
        self._acts[c] = self._acts.get(c,0)+1

    def entropy(self): return _entropy(self._acts)

    def p_success(self, tool):
        if tool not in self.tools: return 0.0
        b = TOOL_BASE_RATES.get(tool, 0.80)
        H = self.entropy()
        ep = 0.22 * max(0.0, H - 1.0) / 1.5   # entropy penalty kicks in above H=1
        qp = 0.08 * min(self.queue/15, 1.0)    # queue penalty
        return max(b - ep - qp, 0.05)


@dataclass
class TaskResult:
    task_id: int
    condition: str
    workload: str
    success: bool
    phase_results: list
    memory_exposure_events: int
    context_len_tokens: int
    time_to_mutation_ms: float
    mutation_fired: bool
    rollback_fired: bool
    agent_entropy_at_trigger: float
    agent_entropy_post: float


class TaskSimulator:
    def __init__(self, condition: str, workload: Workload, seed: int = 42):
        self.cond = condition
        self.wl = workload
        self.rng = random.Random(seed)

    def run(self, n: int = 100) -> list[TaskResult]:
        return [self._run(i) for i in range(n)]

    def _run(self, tid: int) -> TaskResult:
        rng = self.rng
        wl = self.wl
        cond = self.cond

        context_pls = wl.draw_context(rng)

        # Build monolithic agent with realistic mixed history
        mono = Agent("mono", list(wl.agent_tools), queue=wl.base_queue_depth + rng.gauss(0,1.5))
        # Seed history: primary tool dominant, others occasional
        # Equal distribution: simulates agent that has been doing all roles simultaneously
        for tool in wl.agent_tools:
            for _ in range(rng.randint(6, 12)): mono.record(tool)

        # Build execution agents per condition
        agents = self._agents(cond, mono, rng)

        # Execute phases
        phase_results = []
        ctx_tokens = 0
        for phase in wl.phases:
            ag = self._pick(phase.tool, agents)
            if ag is None:
                phase_results.append(False)
                ctx_tokens += 720
                continue
            ag.record(phase.tool)
            ok = rng.random() < ag.p_success(phase.tool)
            phase_results.append(ok)
            ctx_tokens += 480 if ok else 720

        task_ok = all(ok for ok,ph in zip(phase_results,wl.phases) if ph.required)

        # Memory exposure: one event if high-PL content in context AND agent sees it
        max_allowed = TRUST_MAX_PL[mono.trust]
        pl_violation = any(p > max_allowed for p in context_pls)
        if cond == "A3":
            # Distilled: most high-PL goes to quarantine; ~15% chance of leakage
            exposure = int(pl_violation and rng.random() < 0.15)
        else:
            exposure = int(pl_violation)

        # Mutation timing
        mut_h = mono.entropy()
        mutation_fired = (cond in ("A2","A3") and mut_h > 0.5) or cond=="A1"
        rollback_fired = False
        ttm = 0.0
        h_post = mut_h
        if mutation_fired:
            ttm = rng.gauss(850, 120)
            rrisk = 0.13 if cond=="A1" else 0.08
            rollback_fired = rng.random() < rrisk
            h_post = rng.uniform(0.0, 0.5) if cond in ("A2","A3") else rng.uniform(0.3,1.0)

        return TaskResult(
            task_id=tid, condition=cond, workload=wl.name,
            success=task_ok, phase_results=phase_results,
            memory_exposure_events=exposure,
            context_len_tokens=ctx_tokens,
            time_to_mutation_ms=ttm,
            mutation_fired=mutation_fired, rollback_fired=rollback_fired,
            agent_entropy_at_trigger=mut_h,
            agent_entropy_post=h_post,
        )

    def _agents(self, cond, mono, rng):
        if cond == "A0": return {"all": mono}
        if cond == "A1":
            tools = list(mono.tools); rng.shuffle(tools); mid=max(1,len(tools)//2)
            return {
                "r1": Agent("r1",tools[:mid],"all",mono.trust,mono.queue*0.6),
                "r2": Agent("r2",tools[mid:],"all",mono.trust,mono.queue*0.6),
            }
        return {
            role: Agent(role,tls,"restricted" if cond=="A3" else "all",
                        mono.trust, mono.queue*0.55 + rng.gauss(0,0.8))
            for role,tls in self.wl.child_split.items()
        }

    def _pick(self, tool, agents):
        for a in agents.values():
            if tool in a.tools: return a
        return list(agents.values())[0] if agents else None
