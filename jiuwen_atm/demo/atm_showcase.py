"""ATM showcast — self-contained, narrated demonstration of the full ATM
decision pipeline running on the real rails (no API key, no jiuwenswarm boot).

Drives one agent from calm warmup into sustained overload, showing live:
  1. warmup -> per-agent threshold (tau) calibration
  2. MemoryGuardRail redacting a high-privacy span (regex, no LLM)
  3. the Bottleneck Index climbing under overload (role-diversity, errors,
     queue depth, cross-agent wait)
  4. the K-sustain trigger firing
  5. Monte Carlo topology selection choosing a split
  6. the mutation decision with candidate pool + diversity

Same code that runs inside jiuwenswarm via the rail extensions; only the agent
loop is simulated, so the demo is reproducible.

Run:  python -m jiuwen_atm.demo.atm_showcase
Trace: ./atm_showcast_trace.json
"""
from __future__ import annotations

import asyncio
import json
import logging

logging.getLogger("jiuwen_atm").setLevel(logging.ERROR)

from jiuwen_atm.integration.atm_monitor_rail import ATMMonitorRail
from jiuwen_atm.rails.memory_guard_rail import MemoryGuardRail


class _ToolInputs:
    def __init__(self, name, exc=""):
        self.tool_name = name; self.exception_type = exc
        self.exception_summary = exc; self.tool_args = {}

class _Ctx:
    def __init__(self, agent_id, tool, exc="", queue_depth=None, wait_time=None):
        self.agent_id = agent_id
        self.tool_inputs = _ToolInputs(tool, exc)
        if queue_depth is not None: self.queue_depth = queue_depth
        if wait_time is not None: self.wait_time = wait_time


def banner(title):
    print(f"\n{'─'*66}\n  {title}\n{'─'*66}")

def last_tick(monitor):
    ticks = monitor.events().query(event_type="atm_tick")
    return ticks[-1].data if ticks else {}


async def main():
    AGENT = "research_agent"
    decisions = []
    monitor = ATMMonitorRail(on_decision=lambda d: decisions.append(d))
    monitor._bi.warmup_tasks = 12
    mem = MemoryGuardRail(trust_level="cloud_public")

    print("\n" + "="*66)
    print("  AUTONOMOUS TOPOLOGY MUTATION — live decision pipeline")
    print("  (real ATM rails; agent loop simulated for reproducibility)")
    print("="*66)

    # Phase 1 — warmup with mild, varied healthy load so tau is realistic
    banner("PHASE 1  Warmup — calibrating this agent's baseline (tau)")
    warm_tools = ["search", "scrape"]
    for i in range(12):
        await monitor.after_tool_call(
            _Ctx(AGENT, warm_tools[i % 2], queue_depth=2 + (i % 2)))
    tau = monitor._bi.tau(AGENT)
    print(f"  12 healthy ticks complete.   tau = {tau:.4f}")
    print(f"  tau is THIS agent's own baseline, not a global constant.")

    # Phase 2 — privacy redaction
    banner("PHASE 2  MemoryGuardRail — privacy redaction (no LLM)")
    secret = "Customer API key sk-live-9f8a7b6c5d4e3f2a and email a@corp.com"
    print(f"  raw    :  {secret}")
    print(f"  guarded:  {mem.guard_span(secret, source='local')}")
    print(f"  -> high-privacy content never reaches the model context.")

    # Phase 3 — overload across multiple signals
    banner("PHASE 3  Overload — Bottleneck Index climbs toward the threshold")
    print(f"  {'tick':>4} {'B_i':>8} {'tau':>7} {'×tau':>6} {'sustain':>8}   dominant")
    tools = ["search", "scrape", "summarise", "run_code", "write_file", "analyse"]
    trigger_tick = None
    for i in range(10):
        exc = "ValueError: bad arg" if i % 2 == 0 else ""
        n_before = len(decisions)
        await monitor.after_tool_call(
            _Ctx(AGENT, tools[i % 6], exc, queue_depth=12 + i, wait_time=6.0))
        d = last_tick(monitor)
        b = d.get("b_i", 0.0); sus = d.get("consecutive", 0)
        dom = ",".join(d.get("dominant", [])[:3]) or "—"
        x = (b / tau) if tau else float("inf")
        fired = len(decisions) > n_before
        if fired and trigger_tick is None:
            trigger_tick = monitor._tick
        flag = "  ◀ TRIGGER" if fired else ""
        xs = f"{x:>5.1f}×" if tau else "  inf"
        print(f"  {monitor._tick:>4} {b:>8.4f} {tau:>7.4f} {xs} {sus:>8}   {dom}{flag}")

    # Phase 4 — the decision
    banner("PHASE 4  Sustained overload → Monte Carlo topology selection")
    if decisions:
        d = decisions[-1]
        print(f"  TRIGGER fired for '{d['agent_id']}'  (B_i={d['b_i']} > tau={d['tau']})")
        print(f"  candidate pool generated  (diversity={d['pool_diversity']})")
        print(f"  selected split: '{d['selected']}'")
        for role, t in d["split"].items():
            print(f"      {role:<10} → {t}")
        print(f"  shadow scoring: {'LLM-backed' if d['llm_backed'] else 'structural heuristic (no model registered)'}")
        print(f"\n  In production this {{role: tools}} decision is handed to")
        print(f"  TeamManager.create_team to build the coordinator + children")
        print(f"  (the commit step — next milestone).")
    else:
        print("  (no trigger — raise overload ticks or lower warmup_tasks)")

    # Emit the trace artifact
    entries = [{"event": e.event_type, **e.data}
               for e in monitor.events().query()]
    out = {"agent": AGENT, "tau": round(tau, 4),
           "trigger_tick": trigger_tick, "decisions": decisions, "trace": entries}
    with open("atm_showcast_trace.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n  Trace written to atm_showcast_trace.json ({len(entries)} events).\n")


if __name__ == "__main__":
    asyncio.run(main())
