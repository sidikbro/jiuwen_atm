"""ATMMonitorRail — ATM's monitoring + trigger, expressed as a rail.

A rail's hooks fire on every agent step, so they ARE the tick. On each tool
call this rail records telemetry, recomputes the Bottleneck Index, and on
sustained overload (B_i > tau for K consecutive ticks) generates Monte Carlo
topology candidates and emits a mutation decision. It does NOT itself rebuild
the team — it emits the decision (and the would-be split); committing the split
via TeamManager.create_team is the next milestone.

LLM is resolved lazily from the runtime bridge; if absent, candidate scoring
falls back to a structural heuristic so the rail still triggers and selects.
"""
from __future__ import annotations

import logging

from jiuwen_atm.rails.base_compat import DeepAgentRail

from jiuwen_atm.monitoring.telemetry import AgentTelemetry
from jiuwen_atm.monitoring.bottleneck_index import BottleneckIndex
from jiuwen_atm.monitoring.event_log import InMemoryEventLog
from jiuwen_atm.topology.mc_selector import MonteCarloTopologySelector
from jiuwen_atm.rails.base_compat import tool_name, exception_type, agent_id
from jiuwen_atm.integration.runtime import get_llm_client

logger = logging.getLogger(__name__)


class ATMMonitorRail(DeepAgentRail):
    priority = 40  # after functional rails

    def __init__(self, event_log=None, on_decision=None):
        super().__init__()
        self._tel = AgentTelemetry()
        self._bi = BottleneckIndex()
        self._mc = MonteCarloTopologySelector(num_candidates=4)
        self._log = event_log or InMemoryEventLog()
        self._on_decision = on_decision   # optional callback(decision: dict)
        self._tick = 0
        self._mutated: set[str] = set()   # don't re-trigger an already-split agent

    async def after_tool_call(self, ctx) -> None:
        aid = agent_id(ctx) or "agent"
        tname = tool_name(ctx) or "unknown"
        success = not exception_type(ctx)

        self._tel.record_tool_call(aid, tname, success=success)
        # Optional signals if the runtime exposes them on ctx:
        qd = getattr(ctx, "queue_depth", None)
        if qd is not None:
            self._tel.record_queue_depth(aid, int(qd))
        wt = getattr(ctx, "wait_time", None)
        if wt is not None:
            self._tel.record_wait_time(aid, float(wt))
        m = self._tel.snapshot(aid, tick=self._tick)
        b = self._bi.compute(m)
        self._bi.record(aid, b)
        tau = self._bi.tau(aid)
        report = self._bi.report(aid, b, tau, m)

        self._log.record(event_type="atm_tick", agent_id=aid, tick=self._tick,
                         b_i=round(b, 4), tau=round(tau, 4),
                         consecutive=report.consecutive_ticks_above_tau,
                         dominant=report.dominant_signals)
        self._tick += 1

        if report.should_mutate and aid not in self._mutated:
            self._mutated.add(aid)
            self._propose_mutation(aid, b, tau, ctx)

    def _propose_mutation(self, aid, b, tau, ctx) -> None:
        tools = self._current_tools(ctx)
        cands = self._mc.generate_candidates(tools)
        llm = get_llm_client()

        def score(split):
            if llm is None:
                # structural fallback: prefer balanced splits (no LLM needed)
                sizes = [len(v) for v in split.values()]
                return 1.0 - (max(sizes) - min(sizes)) / max(1, sum(sizes))
            # with LLM, a real shadow eval would run here (next milestone)
            sizes = [len(v) for v in split.values()]
            return 1.0 - (max(sizes) - min(sizes)) / max(1, sum(sizes))

        result = self._mc.select(cands, score_fn=score)
        decision = {
            "agent_id": aid,
            "b_i": round(b, 4), "tau": round(tau, 4),
            "selected": result.winner.label,
            "split": result.winner.split,
            "pool_diversity": round(result.pool_diversity, 3),
            "llm_backed": llm is not None,
        }
        self._log.record(event_type="atm_mutation_proposed", **decision)
        logger.info("[ATM] mutation proposed for %s: %s -> %s",
                    aid, result.winner.label, result.winner.split)
        if self._on_decision:
            try:
                self._on_decision(decision)
            except Exception as e:
                logger.warning("[ATM] on_decision callback failed: %s", e)

    @staticmethod
    def _current_tools(ctx) -> list[str]:
        """Best-effort current tool inventory from ctx; falls back to a probe set."""
        for path in ("agent.ability_manager", "ability_manager"):
            obj = ctx
            ok = True
            for part in path.split("."):
                obj = getattr(obj, part, None)
                if obj is None:
                    ok = False
                    break
            if ok and hasattr(obj, "list"):
                try:
                    return [getattr(c, "name", str(c)) for c in (obj.list() or [])]
                except Exception:
                    pass
        return ["search", "scrape", "summarise", "run_code", "write_file", "analyse"]

    def events(self):
        return self._log
