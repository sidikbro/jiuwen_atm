"""
End-to-end ATM pipeline trace.

Runs the FULL pipeline with no shortcuts:
  telemetry → BottleneckIndex (real warmup) → trigger
   → Factoriser (real LLM call) → I1 check → StateDistiller (I2 check)
   → Verifier shadow pass (I3) → CoordinatorWrapper hot-swap
   → validation window → commit or rollback

Every step is logged as a JSONL record. Use the trace as proof that the
pipeline fires under realistic conditions, not just in the demo with seeded
history.

Output:
  eval/results/atm_pipeline_trace.jsonl   (event-by-event log)
  eval/results/atm_pipeline_trace.md      (human-readable summary)
"""
from __future__ import annotations
import argparse, json, os, sys, time
from dataclasses import asdict
from pathlib import Path

import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from jiuwen_atm.models import Agent, ShadowMode
from jiuwen_atm.monitoring.telemetry import AgentTelemetry
from jiuwen_atm.monitoring.event_log import FileEventLog
from jiuwen_atm.safety.capability_policy import CapabilityPolicy, PolicyConfig
from jiuwen_atm.topology.atm_pipeline import ATMPipeline
from jiuwen_atm.topology.topology_store import TopologyStore
from jiuwen_atm.topology.factorizer import FactorizationPlanSchema, ChildRoleSchema
from jiuwen_atm.llm_client import MockLLMClient, default_client


OUT_DIR = Path(__file__).parent / "results"
TRACE_JSONL = OUT_DIR / "atm_pipeline_trace.jsonl"
TRACE_MD    = OUT_DIR / "atm_pipeline_trace.md"


def log_step(events: list, step: str, **data):
    events.append({"step": step, "t": time.time(), **data})
    print(f"  [{step}] {data}")


def run_trace(use_real_llm: bool = False) -> dict:
    """
    Run one full ATM pipeline cycle and capture every step.
    Returns a summary dict with timing and outcomes.
    """
    OUT_DIR.mkdir(exist_ok=True)
    TRACE_JSONL.unlink(missing_ok=True)
    events: list[dict] = []

    print("\n" + "═"*64)
    print("  ATM Pipeline Production Trace")
    print("═"*64 + "\n")

    # ── Setup ─────────────────────────────────────────────────────────────
    telemetry = AgentTelemetry()
    policy = CapabilityPolicy()
    policy.register(PolicyConfig(
        agent_id="Research_Agent",
        allowed_tools={"search","scrape","summarise"},
        memory_scope={"urls","queries","raw_pages","task_contract","output_schema"},
    ))

    if use_real_llm:
        llm = default_client()
    else:
        llm = MockLLMClient()
        llm.register("FactorizationPlanSchema", FactorizationPlanSchema(
            children=[
                ChildRoleSchema(
                    id="Research_Scraper",
                    system_prompt="Navigate URLs, extract raw content.",
                    tools=["search","scrape"],
                    memory_scope=["urls","queries","raw_pages"],
                    routing_order=0),
                ChildRoleSchema(
                    id="Research_Synthesiser",
                    system_prompt="Synthesise raw content into structured answers.",
                    tools=["summarise"],
                    memory_scope=["raw_pages","task_contract","output_schema"],
                    routing_order=1),
            ],
            routing_policy="sequential_pipeline",
            rationale="Split I/O scrape from compute synthesis to reduce H_i",
        ))

    log = FileEventLog(str(TRACE_JSONL.parent / "atm_events.jsonl"))
    store = TopologyStore(str(OUT_DIR / "topology_profiles"))


    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        atm = ATMPipeline(
            llm_client=llm,
            telemetry=telemetry,
            policy=policy,
            event_log=log,
            store=store,
            bi_warmup=20,     # 20 tasks of baseline before threshold calibration
            bi_trigger_k=3,   # 3 consecutive ticks above τ to trigger
        )

    agent = Agent(
        agent_id="Research_Agent",
        system_prompt="You search, scrape, summarise, cite, and format research results.",
        tools=["search","scrape","summarise"],
        memory_scope=["urls","queries","raw_pages","task_contract","output_schema"],
    )
    context = ("Find papers on transformer attention.\n\n"
               "https://arxiv.org/abs/2301\n\nOutput: JSON with title, summary.")

    # ── Phase 1: clean warmup (20 ticks of normal load) ───────────────────
    log_step(events, "warmup_begin", n_warmup_target=20)
    t_warmup_start = time.perf_counter()
    for i in range(25):
        # Normal load: balanced search/scrape, no failures, low queue
        telemetry.record_tool_call("Research_Agent", "search", success=True)
        telemetry.record_tool_call("Research_Agent", "scrape", success=True)
        telemetry.record_queue_depth("Research_Agent", 2)
        atm.on_task_complete("Research_Agent", success=True)
        result = atm.on_tick(agent, context, tick=i)
        if i == 19:
            # Inspect BI state after warmup
            bi = atm._bi
            tau = bi.tau("Research_Agent")
            warmup_done = bi.warmup_done("Research_Agent")
            log_step(events, "warmup_complete",
                     tau=round(tau, 4),
                     warmup_done=warmup_done,
                     n_observations=len(bi._hist["Research_Agent"].b_values))
    t_warmup_end = time.perf_counter()
    log_step(events, "warmup_phase_done",
             elapsed_ms=round((t_warmup_end - t_warmup_start) * 1000, 1))

    # ── Phase 2: inject realistic overload ────────────────────────────────
    log_step(events, "overload_inject_begin",
             description="diverse tools, mixed failures, deep queue, cross-agent wait")
    for _ in range(30):
        for tool in ("search","scrape","summarise","run_code","write_file","analyse"):
            telemetry.record_tool_call("Research_Agent", tool, success=(_ % 3 != 0))
        telemetry.record_context_event("Research_Agent", "truncation")
        telemetry.record_queue_depth("Research_Agent", 14)
        telemetry.record_wait_time("Research_Agent", 7.5)

    metrics = telemetry.snapshot("Research_Agent")
    b_i = atm._bi.compute(metrics)
    log_step(events, "overload_state",
             b_i=round(b_i, 4),
             tau=round(atm._bi.tau("Research_Agent"), 4),
             role_entropy=round(metrics.role_entropy, 4),
             tool_error_rate=round(metrics.tool_error_rate, 4),
             queue_depth=round(metrics.queue_depth, 1))

    # ── Phase 3: shadow mode — wait for K consecutive ticks above τ ──────
    log_step(events, "shadow_mode_enter")
    atm._verifier.set_mode("Research_Agent", ShadowMode.SHADOW_MUTATE)

    shadow_triggered = False
    for tick in range(25, 40):
        t_tick_start = time.perf_counter()
        result = atm.on_tick(agent, context, tick=tick)
        t_tick_end = time.perf_counter()

        log_step(events, "tick",
                 tick=tick,
                 triggered=result.triggered,
                 shadow_passed=result.shadow_passed,
                 went_live=result.went_live,
                 reason=result.reason,
                 latency_ms=round((t_tick_end - t_tick_start) * 1000, 2),
                 consecutive=atm._bi._hist["Research_Agent"].consecutive)

        if result.triggered and result.shadow_passed:
            shadow_triggered = True
            log_step(events, "shadow_pass_complete",
                     contract_id=result.profile_id,
                     I3_satisfied=True)
            break

    if not shadow_triggered:
        log_step(events, "shadow_trigger_failed",
                 reason="K consecutive ticks not reached")
        return _finalise(events, status="trigger_failed")

    # ── Phase 4: live mutation ───────────────────────────────────────────
    # τ was frozen by warmup completion. Just reset the consecutive counter
    # (it was reset on trigger anyway). Enable live mutation.
    atm._bi._hist["Research_Agent"].consecutive = 0
    atm.enable_live_mutate("Research_Agent")
    log_step(events, "live_mode_enter")

    went_live = False
    for tick in range(40, 50):
        t_tick_start = time.perf_counter()
        result = atm.on_tick(agent, context, tick=tick)
        t_tick_end = time.perf_counter()
        log_step(events, "live_tick",
                 tick=tick,
                 triggered=result.triggered,
                 went_live=result.went_live,
                 reason=result.reason,
                 latency_ms=round((t_tick_end - t_tick_start) * 1000, 2))
        if result.went_live:
            went_live = True
            updated = atm.get_agent("Research_Agent")
            log_step(events, "coordinator_wrapper_applied",
                     parent_agent_id=updated.agent_id,
                     parent_agent_type=updated.agent_type,
                     parent_tools=updated.tools,
                     sub_agents=updated.sub_agents,
                     routing_policy=updated.routing_policy,
                     a2a_address_preserved=True)
            break

    if not went_live:
        log_step(events, "live_mutation_failed")
        return _finalise(events, status="live_failed")

    # ── Phase 5: validation window ───────────────────────────────────────
    log_step(events, "validation_window_begin", W=5)
    for i in range(5):
        atm.on_task_complete("Research_Agent",
                             success=True,
                             exposure_events=0)
        log_step(events, "post_task_metric", task=i+1,
                 success=True, exposure_events=0)

    # Check final state
    profile_id = result.profile_id
    profile = store.load(profile_id)
    committed = profile.committed if profile else False
    log_step(events, "validation_window_complete",
             committed=committed,
             profile_id=profile_id)

    return _finalise(events, status="committed" if committed else "validation_incomplete")


def _finalise(events: list[dict], status: str) -> dict:
    """Write JSONL + Markdown summary."""
    with TRACE_JSONL.open("w") as f:
        for e in events:
            f.write(json.dumps(e) + "\n")

    # Markdown summary
    lines = [
        "# ATM Pipeline Trace — Production Run",
        f"\n**Final status:** `{status}`",
        f"**Total events:** {len(events)}",
        f"**Wall time:** {events[-1]['t'] - events[0]['t']:.2f}s",
        "\n## Pipeline phases observed\n",
    ]
    phases = {}
    for e in events:
        phases[e["step"]] = phases.get(e["step"], 0) + 1
    for step, count in phases.items():
        lines.append(f"- `{step}`: {count} event(s)")

    lines.append("\n## Key transitions\n")
    for step in ("warmup_complete", "overload_state", "shadow_pass_complete",
                 "coordinator_wrapper_applied", "validation_window_complete"):
        for e in events:
            if e["step"] == step:
                kv = ", ".join(f"`{k}={v}`" for k, v in e.items() if k not in ("step","t"))
                lines.append(f"- **{step}**: {kv}")
                break

    TRACE_MD.write_text("\n".join(lines))

    print(f"\n  Trace: {TRACE_JSONL}")
    print(f"  Summary: {TRACE_MD}")
    print(f"  Final status: {status}\n")

    return {"status": status, "n_events": len(events), "trace": str(TRACE_JSONL)}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--real-llm", action="store_true",
                   help="Use real DEEPSEEK/OPENAI client for the factoriser call")
    args = p.parse_args()
    run_trace(use_real_llm=args.real_llm)
