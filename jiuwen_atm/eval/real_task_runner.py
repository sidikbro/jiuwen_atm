"""
RealTaskRunner — runs real JiuwenSwarm tasks end-to-end for the benchmark.

CONDITIONS
  A0  Static monolith: one agent, all tools, all memory, no rails
  A1  Random split:    2 agents with randomly partitioned tools, both see all memory
  A2  ATM split:       2 agents with factoriser's specialised split, both see all memory
  A3  ATM + distil:    2 agents with factoriser's split + role-conditioned memory

For A1/A2/A3 the children run sequentially: child 1 produces output, child 2
continues from that output. Memory is guarded by MemoryGuardRail in all
non-A0 conditions; A3 additionally applies role-conditioned distillation
(scraper-type roles see PL≤1, synthesiser-type roles see PL≤2).

Real LLM calls. Deterministic tool stubs. LLM judge for task success.
"""
from __future__ import annotations
import asyncio, random, time, os
from dataclasses import dataclass, field

from jiuwen_atm.eval.simulator import TaskResult
from jiuwen_atm.eval.task_templates import TaskTemplate, templates_by_workload
from jiuwen_atm.eval.tool_stubs import ToolStubs, ToolFailure
from jiuwen_atm.eval.llm_judge import judge_task

from jiuwen_atm.rails.tool_repair_rail import ToolRepairRail
from jiuwen_atm.rails.memory_guard_rail import MemoryGuardRail
from jiuwen_atm.rails.base_compat import AgentCallbackContext
from jiuwen_atm.monitoring.event_log import InMemoryEventLog
from jiuwen_atm.eval.workloads import Workload, build_workloads
from jiuwen_atm.llm_client import LLMClient, default_client

import json, re
from jiuwen_atm.eval.benchmark import (aggregate, ablation_signal_impact, write_table_main, write_table_ablation, RESULTS_DIR, CONDITIONS)
from dataclasses import asdict
import argparse
import logging
logging.basicConfig(level=logging.DEBUG)

# ── Agent loop ────────────────────────────────────────────────────────────────

@dataclass
class AgentTurn:
    thought: str
    tool: str
    args: dict
    result: dict | None = None
    error: str | None = None


_REACT_SYS = """You are a JiuwenSwarm agent named {agent_id}.
Available tools: {tools}.
Memory context (some may be redacted): {memory}

For each step, output JSON: {{"thought": "...", "tool": "name", "args": {{...}}}}
When done, output: {{"thought": "...", "tool": "FINISH", "args": {{"answer": "..."}}}}
The answer should summarise what you accomplished and include any output the user requested.
Output JSON only. No markdown."""


def _run_agent(llm: LLMClient, agent_id: str, prompt: str,
               available_tools: list[str], tools: ToolStubs,
               memory: list[str], max_steps: int,
               prior_context: str = "",
               on_tool_call=None) -> tuple[str, list[AgentTurn]]:
    """One agent's ReAct loop. Returns (answer, turn_history)."""
    turns: list[AgentTurn] = []
    memory_str = "\n".join(memory[:5]) if memory else "(no memory)"
    sys = _REACT_SYS.format(agent_id=agent_id, tools=available_tools, memory=memory_str)

    history = f"User: {prompt}\n\n"
    if prior_context:
        history += f"Previous-step output (continue from here):\n{prior_context[:600]}\n\n"

    last_useful_obs = ""

    for step in range(max_steps):
        try:
            raw = llm.complete_text(sys, history, max_tokens=400)
        except Exception as e:
            return f"Agent error: {e}", turns

        # Parse the action JSON

        try:
            r = raw.strip()
            if r.startswith("```"):
                r = r.split("```")[1]
                if r.startswith("json"): r = r[4:]
            action = json.loads(r.strip())
        except Exception:
            m = re.search(r'\{[^{}]*"tool"[^{}]*\}', raw, re.DOTALL)
            if not m:
                return last_useful_obs or raw[:500], turns
            try: action = json.loads(m.group())
            except: return last_useful_obs or raw[:500], turns

        tool = action.get("tool","")
        args = action.get("args", {})
        thought = action.get("thought","")

        if tool == "FINISH":
            ans = args.get("answer", "")
            return ans or last_useful_obs, turns

        turn = AgentTurn(thought=thought, tool=tool, args=args)
        try:
            result = tools.call(tool, args)
            turn.result = result
            last_useful_obs = f"{tool}({args}) -> {str(result)[:200]}"
        except ToolFailure as e:
            turn.error = f"{e.exception_type}: {e.summary}"
        except Exception as e:
            turn.error = f"{type(e).__name__}: {e}"

        turns.append(turn)
        if on_tool_call:
            on_tool_call(turn)

        if turn.result is not None:
            history += f"Action: {tool}({args})\nObservation: {str(turn.result)[:300]}\n\n"
        else:
            history += f"Action: {tool}({args})\nError: {turn.error}\n\n"

    # Reached max_steps. Return last useful observation rather than dropping work.
    if last_useful_obs:
        return f"Reached step limit. Final progress: {last_useful_obs}", turns
    return "Reached step limit with no useful output", turns


# ── Real task runner ──────────────────────────────────────────────────────────

class RealTaskRunner:
    """N tasks per (condition, workload). Real LLM, real Rails, stubbed tools."""

    def __init__(self, condition: str, workload: Workload,
                 llm_client: LLMClient | None = None,
                 judge_client: LLMClient | None = None,
                 tool_failure_rates: dict | None = None,
                 seed: int = 42, verbose: bool = False):
        self.cond = condition
        self.wl = workload
        self.llm = llm_client or default_client()
        self.judge = judge_client or self.llm
        self.failure_rates = tool_failure_rates
        self.seed = seed
        self.verbose = verbose
        self._selected_split = None  # A5: chosen by Monte Carlo selection

    def run(self, n: int = 30) -> list[TaskResult]:
        templates = templates_by_workload(self.wl.name)
        if self.cond == "A5":
            self._selected_split = self._select_split_mc(templates)
        results = []
        for i in range(n):
            template = templates[i % len(templates)]
            t0 = time.time()
            result = self._run_one(template, task_id=i, run_seed=self.seed + i)
            if self.verbose:
                print(f"  [{self.cond}/{self.wl.name}] task {i+1}/{n}: "
                      f"success={result.success} exp={result.memory_exposure_events} "
                      f"({time.time()-t0:.1f}s)")
            results.append(result)
        return results

    # ── Dispatch ──────────────────────────────────────────────────────────────

    def _run_one(self, template, task_id, run_seed):
        if self.cond == "A0":
            return self._run_mono(template, task_id, run_seed)
        return self._run_split(template, task_id, run_seed)

    # ── A0: Monolithic baseline ──────────────────────────────────────────────

    def _run_mono(self, template, task_id, run_seed):
        log = InMemoryEventLog()
        tools = ToolStubs(seed=run_seed, failure_rate=self.failure_rates)
        # No memory guard for A0 — agent sees all seed_memory verbatim
        memory_strs = [m for m, _ in template.seed_memory]

        def on_tool_call(turn):
            pass

        answer, turns = _run_agent(
            self.llm, "agent", template.prompt,
            self.wl.agent_tools, tools, memory_strs,
            template.max_steps, on_tool_call=on_tool_call,
        )

        verdict = judge_task(self.judge, template.prompt, answer,
                             template.expected_output_contains,
                             template.expected_output_excludes)

        # A0 exposure: every PL>1 span in seed reached the LLM (no guard)
        exposure = sum(1 for _, pl in template.seed_memory if pl > 1)

        return self._build_result(task_id, template, verdict, exposure,
                                  turns, mutation_fired=False)

    # ── A1/A2/A3: Sequential split children ───────────────────────────────────

    def _run_split(self, template, task_id, run_seed):
        log = InMemoryEventLog()
        tools = ToolStubs(seed=run_seed, failure_rate=self.failure_rates)
        memory_rail = MemoryGuardRail(trust_level="cloud_public", event_log=log)
        repair_rail = ToolRepairRail(llm_client=self.llm, event_log=log)

        # Determine the split for this condition
        if self.cond == "A1":
            split = self._random_split(self.wl.agent_tools, run_seed)
        elif self.cond == "A5":
            # Monte Carlo: split selected once per (cond, workload) in run()
            split = self._selected_split or dict(self.wl.child_split)
        else:  # A2, A3
            split = dict(self.wl.child_split)

        distill = (self.cond == "A3")
        verdict, total_exposure, all_turns = self._run_split_core(
            template, split, distill, run_seed)

        return self._build_result(task_id, template, verdict, total_exposure,
                                  all_turns, mutation_fired=True)

    def _select_split_mc(self, templates):
        """A5: generate K candidate splits, shadow-evaluate each on a window of
        W tasks (paired — same templates), commit the empirical argmax. Reuses
        the same task-running machinery the measured tasks use."""
        from jiuwen_atm.topology.mc_selector import (
            MonteCarloTopologySelector, Candidate)
        from jiuwen_atm import config

        sel = MonteCarloTopologySelector(
            num_candidates=config.MC_NUM_CANDIDATES,
            include_random=config.MC_INCLUDE_RANDOM,
            rng_seed=self.seed)
        # candidate pool: the factoriser (canned) split + random fills
        cands = sel.generate_candidates(
            list(self.wl.agent_tools),
            factoriser_splits=[dict(self.wl.child_split)])

        W = min(config.MC_SHADOW_WINDOW, len(templates))
        shadow = templates[:W]

        def score(split):
            wins = 0
            for j, tmpl in enumerate(shadow):
                verdict, _, _ = self._run_split_core(
                    tmpl, split, distill=False, run_seed=self.seed + 1000 + j)
                wins += 1 if verdict.success else 0
            return wins / max(1, len(shadow))

        res = sel.select(cands, score_fn=score)
        if self.verbose:
            print(f"  [A5/{self.wl.name}] selected '{res.winner.label}' "
                  f"(shadow success={res.winner.score:.2f}, "
                  f"pool diversity={res.pool_diversity:.2f})")
        return res.winner.split

    def _run_split_core(self, template, split, distill, run_seed):
        """Run a given split on a template; return (verdict, exposure, turns).
        Shared by measured tasks and the A5 Monte-Carlo selection phase."""
        log = InMemoryEventLog()
        tools = ToolStubs(seed=run_seed, failure_rate=self.failure_rates)
        memory_rail = MemoryGuardRail(trust_level="cloud_public", event_log=log)
        repair_rail = ToolRepairRail(llm_client=self.llm, event_log=log)

        accumulated_output = ""
        all_turns: list[AgentTurn] = []
        last_answer = ""
        total_exposure = 0

        for child_idx, (role_name, role_tools) in enumerate(split.items()):
            if distill:
                child_memory_specs = self._distill_memory(role_name, role_tools,
                                                          template.seed_memory)
            else:
                child_memory_specs = template.seed_memory

            guarded = []
            for content, original_pl in child_memory_specs:
                safe = memory_rail.guard_span(content, source="local")
                guarded.append(safe)
                if "REDACTED" not in safe and original_pl > 1:
                    total_exposure += 1

            if child_idx == 0:
                child_prompt = template.prompt
            else:
                child_prompt = (f"Continue this task using the previous output.\n"
                                f"Original goal: {template.prompt}\n\n"
                                f"Use your tools to complete the remaining work and "
                                f"produce the final answer the user requested.")

            def on_tool_call(turn):
                if turn.error and repair_rail:
                    ctx = AgentCallbackContext(agent_id=role_name)
                    ctx.tool_inputs.tool_name = turn.tool
                    err = turn.error or ""
                    ctx.tool_inputs.exception_type = err.split(":")[0] if ":" in err else err
                    ctx.tool_inputs.exception_summary = err
                    ctx.tool_inputs.tool_args = turn.args
                    try:
                        asyncio.run(repair_rail.before_tool_call(ctx))
                    except Exception:
                        pass

            answer, turns = _run_agent(
                self.llm, role_name, child_prompt, role_tools, tools,
                guarded, template.max_steps,
                prior_context=accumulated_output,
                on_tool_call=on_tool_call,
            )
            accumulated_output += f"\n[{role_name}]: {answer}\n"
            last_answer = answer
            all_turns.extend(turns)

        joint_answer = (f"{accumulated_output}\n\nFinal: {last_answer}"
                        if len(split) > 1 else last_answer)
        verdict = judge_task(self.judge, template.prompt, joint_answer,
                             template.expected_output_contains,
                             template.expected_output_excludes)
        return verdict, total_exposure, all_turns

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _distill_memory(self, role_name, role_tools, memory_specs):
        """Role-conditioned distillation: scrapers see PL<=1, synthesisers PL<=2.

        Write-only roles (no search/scrape/read_file AND no summarise/run_code)
        are capped at PL<=1 too: a role that only persists output has no
        reasoning task that requires the raw source context, so it should not
        receive the same PL<=2 allowance as a role that actually reasons over
        that content. Without this, a 3+ way split where more than one child
        falls under the lenient bucket double-counts the same PL2 item once
        per child, inflating memory_exposure_events for reasons that have
        nothing to do with the actual rail behaviour.
        """
        if any(t in role_tools for t in ("search", "scrape", "read_file")):
            max_pl = 1
        elif any(t in role_tools for t in ("summarise", "run_code")):
            max_pl = 2
        else:
            max_pl = 1
        return [(m, pl) for m, pl in memory_specs if pl <= max_pl]

    def _random_split(self, tools, seed):
        rng = random.Random(seed)
        tlist = list(tools)
        rng.shuffle(tlist)
        mid = max(1, len(tlist)//2)
        return {"rand_1": tlist[:mid], "rand_2": tlist[mid:]}

    def _build_result(self, task_id, template, verdict, exposure, turns, mutation_fired):
        ctx_tokens = sum(len(str(t.result or t.error or "")) // 4 for t in turns)
        ctx_tokens += len(template.prompt) // 4
        return TaskResult(
            task_id=task_id,
            condition=self.cond,
            workload=self.wl.name,
            success=verdict.success,
            phase_results=[t.error is None for t in turns],
            memory_exposure_events=exposure,
            context_len_tokens=ctx_tokens,
            time_to_mutation_ms=0.0,
            mutation_fired=mutation_fired,
            rollback_fired=False,
            agent_entropy_at_trigger=0.0,
            agent_entropy_post=0.0,
        )


# ── CLI (unchanged) ───────────────────────────────────────────────────────────

def run_real_benchmark(n_tasks: int = 30, conditions=None, seed: int = 42,
                       verbose: bool = True) -> None:

    conditions = conditions or CONDITIONS
    workloads = build_workloads()

    print(f"\n{'═'*62}")
    print(f"  REAL Benchmark  N={n_tasks}  seed={seed}")
    print(f"  Conditions: {conditions}")
    n_children = {"A0":1, "A1":2, "A2":2, "A3":2, "A5":2}
    avg_children = sum(n_children[c] for c in conditions)/len(conditions)
    est = n_tasks * len(conditions) * 3 * 15 * avg_children / 60
    print(f"  Estimated time: ~{est:.0f} minutes")
    print(f"{'═'*62}\n")

    if not (os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("OPENAI_API_KEY")):
        print("\n  ⚠  No API key set — falling back to MockLLMClient.")
        print("     Results will be useless. Set DEEPSEEK_API_KEY first.\n")

    all_results = []
    summary = {}

    for cond_idx, cond in enumerate(conditions):
        for wl_name, wl in workloads.items():
            cell_seed = seed + cond_idx * 100 + list(workloads).index(wl_name)
            runner = RealTaskRunner(cond, wl, seed=cell_seed, verbose=verbose)
            results = runner.run(n_tasks)
            all_results.extend(results)
            summary[f"{cond}_{wl_name}"] = aggregate(results)

            agg = summary[f"{cond}_{wl_name}"]
            print(f"\n  {cond} × {wl_name}: "
                  f"success={agg['success_rate']:.3f}±{agg['success_ci95']:.3f}, "
                  f"exposure={agg['exposure_mean']:.3f}")

    REAL_DIR = RESULTS_DIR / "real"
    REAL_DIR.mkdir(exist_ok=True)
    # Write the core results FIRST, so a subset run (no A3) never loses output.
    (REAL_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    (REAL_DIR / "all_results.json").write_text(
        json.dumps([asdict(r) for r in all_results], indent=2))
    (REAL_DIR / "table_main.tex").write_text(write_table_main(summary))

    # Ablation is only meaningful when A3 was run.
    a3_w1 = [r for r in all_results if r.condition == "A3" and r.workload == "W1"]
    ablations = ablation_signal_impact(a3_w1)
    if ablations:
        (REAL_DIR / "table_ablation.tex").write_text(write_table_ablation(ablations))
    else:
        print("\n  (ablation table skipped — condition A3 not in this run)")

    print(f"\n  Real results written to {REAL_DIR}/")
    print(f"{'═'*62}\n")


if __name__ == "__main__":

    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--conditions", nargs="+", default=None,
                   choices=["A0","A1","A2","A3","A5"])
    p.add_argument("--verbose", action="store_true", default=True)
    args = p.parse_args()
    run_real_benchmark(args.n, args.conditions, args.seed, args.verbose)
