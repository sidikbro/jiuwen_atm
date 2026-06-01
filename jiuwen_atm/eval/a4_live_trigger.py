"""
A4 condition: live-triggered ATM mutation.

In A0-A3 the split is hardcoded by the harness. A4 starts as A0 (a
monolithic agent), runs tasks while telemetry accumulates into the
Bottleneck Index, and ONLY mutates when B_i > tau for K consecutive
ticks. After the mutation it proceeds as A3 (factoriser split with
distillation).

We measure four numbers:
  - success_pre, exposure_pre   : metrics over tasks BEFORE the trigger fires
  - success_post, exposure_post : metrics over tasks AFTER the trigger fires
  - time_to_trigger              : tasks elapsed before mutation
  - trigger_fired_rate           : fraction of runs where the trigger ever fired

We expect:
  W2 (high role entropy)  : trigger fires early, success goes up
  W1 (research, low H_i)  : trigger may not fire, success stays at A0 level
  W3 (security)           : trigger may not fire; exposure stays high
                            until the trigger fires, then drops to 0

Output: eval/results/a4_live_trigger/summary.json + table.tex
"""
from __future__ import annotations
import argparse, json
from collections import deque, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from jiuwen_atm.eval.simulator import (
    TaskResult, Agent, TOOL_BASE_RATES, TRUST_MAX_PL, _cat
)
from jiuwen_atm.eval.workloads import build_workloads, Workload
from jiuwen_atm.monitoring.bottleneck_index import BottleneckIndex, IndexWeights
from jiuwen_atm.models import AgentMetrics
import random, math

WARMUP_TASKS = 8        # smaller than the 20-tick ATM warmup for tractability
TRIGGER_K = 3


@dataclass
class A4RunMetrics:
    pre_mutation_tasks: int = 0
    pre_mutation_success: int = 0
    pre_mutation_exposure_total: int = 0
    post_mutation_tasks: int = 0
    post_mutation_success: int = 0
    post_mutation_exposure_total: int = 0
    trigger_fired_at_task: int | None = None     # None = never fired


def _agent_metrics_from_agent(agent: Agent) -> AgentMetrics:
    """Translate the simulator's Agent telemetry into a BI input."""
    return AgentMetrics(
        agent_id=agent.agent_id,
        queue_depth=agent.queue,
        context_thrash=0.1,    # not tracked per-agent in simulator
        tool_error_rate=0.0,   # filled in by caller from recent task outcomes
        role_entropy=agent.entropy(),
        retry_loop_rate=0.0,
        cross_agent_wait=0.0,
    )


def run_a4_live(wl: Workload, n_tasks: int = 60, seed: int = 42) -> A4RunMetrics:
    """One run of A4 against workload wl."""
    rng = random.Random(seed)
    bi = BottleneckIndex(
        weights=IndexWeights(),
        warmup_tasks=WARMUP_TASKS,
        trigger_k=TRIGGER_K,
        tau_pct=95.0,
    )
    metrics = A4RunMetrics()
    mutated = False

    # Recent task outcomes for tool_error_rate estimation
    recent_errors = deque(maxlen=10)

    for task_id in range(n_tasks):
        # Build the agent for this task
        if not mutated:
            # Monolithic (A0-style)
            mono = Agent("mono", list(wl.agent_tools),
                         queue=wl.base_queue_depth + rng.gauss(0, 1.5))
            # Seed mixed history to drive H_i up
            for tool in wl.agent_tools:
                for _ in range(rng.randint(6, 12)):
                    mono.record(tool)
            agents = {"all": mono}
        else:
            # Specialised children + distillation (A3-style)
            mono = Agent("mono", list(wl.agent_tools),
                         queue=wl.base_queue_depth + rng.gauss(0, 1.5))
            for tool in wl.agent_tools:
                for _ in range(rng.randint(6, 12)):
                    mono.record(tool)
            agents = {}
            for role, role_tools in wl.child_split.items():
                q = mono.queue * 0.55 + rng.gauss(0, 0.8)
                agents[role] = Agent(role, role_tools, "restricted",
                                     queue=max(q, 1.0))

        # Execute task
        phase_results = []
        for phase in wl.phases:
            ag = None
            for a in agents.values():
                if phase.tool in a.tools: ag = a; break
            if ag is None:
                phase_results.append(False); continue
            ag.record(phase.tool)
            ok = rng.random() < ag.p_success(phase.tool)
            phase_results.append(ok)
            recent_errors.append(0 if ok else 1)

        success = all(ok for ok, ph in zip(phase_results, wl.phases) if ph.required)

        # Exposure (one event if context contains high-PL and we couldn't filter)
        context_pls = wl.draw_context(rng)
        pl_violation = any(p > 1 for p in context_pls)
        if mutated:
            # Distillation makes the leak rare
            exposure = int(pl_violation and rng.random() < 0.15)
        else:
            exposure = int(pl_violation)

        # Bookkeeping
        if mutated:
            metrics.post_mutation_tasks += 1
            metrics.post_mutation_success += int(success)
            metrics.post_mutation_exposure_total += exposure
        else:
            metrics.pre_mutation_tasks += 1
            metrics.pre_mutation_success += int(success)
            metrics.pre_mutation_exposure_total += exposure

        # Compute BI and check trigger (only when not yet mutated)
        if not mutated:
            err_rate = sum(recent_errors) / max(len(recent_errors), 1)
            m = _agent_metrics_from_agent(mono)
            m.tool_error_rate = err_rate
            b = bi.compute(m)
            bi.record("mono", b)
            tau = bi.tau("mono")
            if bi._hist["mono"].warmup_done and b > tau:
                bi._hist["mono"].consecutive += 1
            else:
                bi._hist["mono"].consecutive = 0
            if bi._hist["mono"].consecutive >= TRIGGER_K:
                mutated = True
                metrics.trigger_fired_at_task = task_id + 1

    return metrics


def _ratio(a: int, b: int) -> float:
    return a / b if b else 0.0


def main():
    out = Path(__file__).parent / "results" / "a4_live_trigger"
    out.mkdir(parents=True, exist_ok=True)

    workloads = build_workloads()
    n_runs = 20
    n_tasks_per_run = 60

    print(f"\n{'═'*66}")
    print(f"  A4 Live-Trigger Condition")
    print(f"  {n_runs} runs × {n_tasks_per_run} tasks per workload")
    print(f"{'═'*66}\n")

    summary = {}
    for wl_name, wl in workloads.items():
        runs = [run_a4_live(wl, n_tasks_per_run, seed=42+i) for i in range(n_runs)]
        triggered = [r for r in runs if r.trigger_fired_at_task is not None]
        not_triggered = [r for r in runs if r.trigger_fired_at_task is None]
        trigger_rate = len(triggered) / len(runs)

        # Pool pre/post across all runs
        total_pre  = sum(r.pre_mutation_tasks for r in runs)
        succ_pre   = sum(r.pre_mutation_success for r in runs)
        exp_pre    = sum(r.pre_mutation_exposure_total for r in runs)
        total_post = sum(r.post_mutation_tasks for r in runs)
        succ_post  = sum(r.post_mutation_success for r in runs)
        exp_post   = sum(r.post_mutation_exposure_total for r in runs)

        time_to_trigger = [r.trigger_fired_at_task for r in triggered]
        mean_ttt = sum(time_to_trigger)/len(time_to_trigger) if time_to_trigger else None

        d = {
            "workload": wl_name,
            "trigger_fired_rate":     round(trigger_rate, 3),
            "mean_time_to_trigger":   round(mean_ttt, 1) if mean_ttt else None,
            "pre_success_rate":       round(_ratio(succ_pre, total_pre), 3),
            "post_success_rate":      round(_ratio(succ_post, total_post), 3),
            "delta_success":          round(_ratio(succ_post, total_post)
                                            - _ratio(succ_pre, total_pre), 3),
            "pre_exposure_per_task":  round(exp_pre  / total_pre  if total_pre  else 0, 3),
            "post_exposure_per_task": round(exp_post / total_post if total_post else 0, 3),
            "pre_n":  total_pre,
            "post_n": total_post,
        }
        summary[wl_name] = d
        print(f"  {wl_name}:")
        print(f"    trigger fired in {trigger_rate*100:.0f}% of runs ", end="")
        print(f"(mean TTT = {mean_ttt:.1f} tasks)" if mean_ttt else "(never)")
        print(f"    pre-mutation:  success={d['pre_success_rate']:.3f} "
              f"exposure={d['pre_exposure_per_task']:.3f}  (N={total_pre})")
        print(f"    post-mutation: success={d['post_success_rate']:.3f} "
              f"exposure={d['post_exposure_per_task']:.3f}  (N={total_post})")
        print(f"    Δ success: {d['delta_success']:+.3f}\n")

    # LaTeX table
    tex = [
        r"\begin{table}[t]\centering\small",
        r"\caption{A4 live-trigger condition: agent starts monolithic, mutation "
        r"fires when the Bottleneck Index breaches the warmup-snapshot threshold "
        r"on $K=3$ consecutive tasks. TTT = mean tasks until trigger fires "
        r"(only over runs where it did fire). Pre/post = success and exposure "
        r"per task, computed on the tasks before and after the trigger.}",
        r"\label{tab:a4}",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"\textbf{Workload} & \textbf{Trigger} & \textbf{Mean TTT} "
        r"& \textbf{Succ pre} & \textbf{Succ post} & \textbf{$\Delta$} "
        r"& \textbf{Exp pre} & \textbf{Exp post}\\",
        r"& rate & (tasks) & ($\uparrow$) & ($\uparrow$) & & ($\downarrow$) & ($\downarrow$)\\",
        r"\midrule",
    ]
    for wl_name in ("W1", "W2", "W3"):
        d = summary[wl_name]
        ttt = f"{d['mean_time_to_trigger']:.1f}" if d['mean_time_to_trigger'] else "---"
        tex.append(f"{wl_name} & {d['trigger_fired_rate']:.2f} & {ttt} "
                   f"& {d['pre_success_rate']:.3f} & {d['post_success_rate']:.3f} "
                   f"& {d['delta_success']:+.3f} "
                   f"& {d['pre_exposure_per_task']:.3f} "
                   f"& {d['post_exposure_per_task']:.3f}\\\\")
    tex.append(r"\bottomrule\end{tabular}\end{table}")
    (out / "table_a4.tex").write_text("\n".join(tex))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    print(f"  Outputs:")
    print(f"    {out / 'summary.json'}")
    print(f"    {out / 'table_a4.tex'}")
    print(f"{'═'*66}\n")


if __name__ == "__main__":
    main()
