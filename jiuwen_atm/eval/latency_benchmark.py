"""
Latency benchmark for the Rails — measures hot-path overhead.

Reports p50 / p95 / p99 / mean / max for:
  - ToolRepairRail.before_tool_call (no failure, no LLM call)
  - ToolRepairRail.before_tool_call (HARD failure, with LLM call)
  - MemoryGuardRail.before_model_call (no PL violation)
  - MemoryGuardRail.before_model_call (1 PL4 redaction)

Uses MockLLMClient so the measurement isolates Rail overhead from LLM latency.
Run from project root parent:  python -m jiuwen_atm.eval.latency_benchmark
"""
from __future__ import annotations
import asyncio, statistics, time
import numpy as np
from jiuwen_atm.rails.tool_repair_rail import ToolRepairRail, _RepairResponse
from jiuwen_atm.rails.memory_guard_rail import MemoryGuardRail
from jiuwen_atm.rails.base_compat import AgentCallbackContext
from jiuwen_atm.llm_client import MockLLMClient
from jiuwen_atm.monitoring.event_log import InMemoryEventLog

from pathlib import Path
import json


N_ITER_NO_LLM = 10_000
N_ITER_WITH_LLM = 1_000   # fewer when LLM call dominates (~10ms mock latency)


def percentile(samples: list[float], p: float) -> float:
    return float(np.percentile(samples, p))


def summarise(samples_us: list[float], name: str) -> dict:
    return {
        "name": name,
        "n": len(samples_us),
        "mean_us":  round(statistics.mean(samples_us), 2),
        "p50_us":   round(percentile(samples_us, 50), 2),
        "p95_us":   round(percentile(samples_us, 95), 2),
        "p99_us":   round(percentile(samples_us, 99), 2),
        "max_us":   round(max(samples_us), 2),
        "stdev_us": round(statistics.stdev(samples_us) if len(samples_us) > 1 else 0, 2),
    }


def bench_tool_repair_passthrough():
    """No failure — Rail returns immediately."""
    log = InMemoryEventLog()
    mock = MockLLMClient()
    rail = ToolRepairRail(mock, log)
    samples = []
    for _ in range(N_ITER_NO_LLM):
        ctx = AgentCallbackContext(agent_id="a")
        ctx.tool_inputs.tool_name = "search"
        ctx.tool_inputs.exception_type = ""   # no failure
        ctx.tool_inputs.tool_args = {"query": "x"}
        t0 = time.perf_counter()
        asyncio.run(rail.before_tool_call(ctx))
        samples.append((time.perf_counter() - t0) * 1e6)
    return summarise(samples, "ToolRepairRail.before_tool_call (passthrough)")


def bench_tool_repair_soft():
    """SOFT failure — classified and logged, no LLM call."""
    log = InMemoryEventLog()
    mock = MockLLMClient()
    rail = ToolRepairRail(mock, log)
    samples = []
    for _ in range(N_ITER_NO_LLM):
        ctx = AgentCallbackContext(agent_id="a")
        ctx.tool_inputs.tool_name = "search"
        ctx.tool_inputs.exception_type = "TimeoutError"
        ctx.tool_inputs.exception_summary = "request timed out"
        ctx.tool_inputs.tool_args = {"query": "x"}
        t0 = time.perf_counter()
        asyncio.run(rail.before_tool_call(ctx))
        samples.append((time.perf_counter() - t0) * 1e6)
    return summarise(samples, "ToolRepairRail.before_tool_call (SOFT, no LLM)")


def bench_tool_repair_hard():
    """HARD failure — full repair path including LLM call."""
    log = InMemoryEventLog()
    mock = MockLLMClient()
    mock.register("_RepairResponse", _RepairResponse(
        corrected_args={"query": "fixed"}, confidence=0.9, explanation="ok"))
    rail = ToolRepairRail(mock, log)
    samples = []
    for _ in range(N_ITER_WITH_LLM):
        ctx = AgentCallbackContext(agent_id="a")
        ctx.tool_inputs.tool_name = "search"
        ctx.tool_inputs.exception_type = "ValidationError"
        ctx.tool_inputs.exception_summary = "expected str got int"
        ctx.tool_inputs.tool_args = {"query": 42}
        t0 = time.perf_counter()
        asyncio.run(rail.before_tool_call(ctx))
        samples.append((time.perf_counter() - t0) * 1e6)
    return summarise(samples, "ToolRepairRail.before_tool_call (HARD, MockLLM)")


def bench_memory_guard_clean():
    """No PL violations — all spans pass through."""
    log = InMemoryEventLog()
    rail = MemoryGuardRail(trust_level="cloud_public", event_log=log)
    parts = [
        "Python is a high-level programming language",
        "User asked about transformer attention mechanisms",
        "The paper was published in 2024 with strong results",
        "Output should be a numbered list",
    ]
    samples = []
    for _ in range(N_ITER_NO_LLM):
        ctx = AgentCallbackContext(agent_id="a")
        ctx.model_inputs.prompt_parts = list(parts)
        t0 = time.perf_counter()
        asyncio.run(rail.before_model_call(ctx))
        samples.append((time.perf_counter() - t0) * 1e6)
    return summarise(samples, "MemoryGuardRail.before_model_call (no redaction)")


def bench_memory_guard_redact():
    """1 PL4 span redacted out of 4 — classifier + replacement path."""
    log = InMemoryEventLog()
    rail = MemoryGuardRail(trust_level="cloud_public", event_log=log)
    parts = [
        "Python is a high-level programming language",
        "User prefers dark mode",
        "API key: sk-prod-abc123xyz789",     # PL4 — redacted
        "Output should be a numbered list",
    ]
    samples = []
    for _ in range(N_ITER_NO_LLM):
        ctx = AgentCallbackContext(agent_id="a")
        ctx.model_inputs.prompt_parts = list(parts)
        t0 = time.perf_counter()
        asyncio.run(rail.before_model_call(ctx))
        samples.append((time.perf_counter() - t0) * 1e6)
    return summarise(samples, "MemoryGuardRail.before_model_call (1 PL4 redaction)")


def write_latex_table(rows: list[dict]) -> str:
    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{Rail hot-path latency (microseconds). "
                 r"Measured on a single CPU core with MockLLMClient "
                 r"(removes API latency from the measurement). "
                 r"The HARD repair path includes one mock LLM call.}")
    lines.append(r"\label{tab:latency}")
    lines.append(r"\begin{tabular}{lrrrrr}")
    lines.append(r"\toprule")
    lines.append(r"\textbf{Rail \& path} & \textbf{Mean} & \textbf{p50} "
                 r"& \textbf{p95} & \textbf{p99} & \textbf{Max} \\")
    lines.append(r"\midrule")
    for r in rows:
        name = r["name"].replace("_", r"\_")
        lines.append(f"{name} & {r['mean_us']:.1f} & {r['p50_us']:.1f} "
                     f"& {r['p95_us']:.1f} & {r['p99_us']:.1f} & {r['max_us']:.1f} \\\\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


def main():
    print(f"\n{'═'*64}")
    print(f"  Rail Latency Benchmark")
    print(f"{'═'*64}\n")
    print(f"  N (no LLM):   {N_ITER_NO_LLM:,}")
    print(f"  N (with LLM): {N_ITER_WITH_LLM:,}\n")

    rows = []
    for bench in (bench_tool_repair_passthrough,
                  bench_tool_repair_soft,
                  bench_tool_repair_hard,
                  bench_memory_guard_clean,
                  bench_memory_guard_redact):
        print(f"  Running {bench.__name__}...")
        r = bench()
        rows.append(r)
        print(f"    mean={r['mean_us']:>8.2f}us  "
              f"p50={r['p50_us']:>8.2f}us  "
              f"p95={r['p95_us']:>8.2f}us  "
              f"p99={r['p99_us']:>8.2f}us")

    # Write LaTeX

    out_dir = Path(__file__).parent / "results"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "table_latency.tex").write_text(write_latex_table(rows))


    (out_dir / "latency.json").write_text(json.dumps(rows, indent=2))

    print(f"\n  Results: {out_dir / 'table_latency.tex'}")
    print(f"{'═'*64}\n")
    return rows


if __name__ == "__main__":
    main()
