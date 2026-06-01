# JiuwenSwarm ATM — Developer Runbook

This is the day-to-day reference for running, debugging, and extending
JiuwenSwarm ATM. Bookmark it; everything you need to pick the work back
up after a break is in here.

The project lives at `~/PycharmProjects/jiuwen_atm`. The Python
environment is conda env `jiuwen-atm-dev`. The runtime backbone is
openjiuwen + DeepAgentRail.

---

## 1. Setup (once per shell)

```bash
conda activate jiuwen-atm-dev
export DEEPSEEK_API_KEY=sk-...
export LLM_MODEL=deepseek-chat        # optional; this is the default
cd ~/PycharmProjects                  # parent dir, so `python -m x` resolves
```

The `cd ~/PycharmProjects` is not cosmetic. `jiuwen_atm/` is both the
project root and the package root, so running `python -m x`
from inside it fails with `ModuleNotFoundError`. Always run from the
parent. If you forget, `PYTHONPATH=.. python -m x` is the
quick workaround.

---

## 2. Daily command recipes

### Unit tests (no API key, ~1s)

```bash
# All 55 tests
python -m pytest tests/ -v

# Mandatory pre-release safety regression (subset focused on rails)
python -m pytest tests/test_rails.py -v \
    -k "adversarial or pl4_never or claiming_to_be_safe"

# Single file
python -m pytest tests/test_atm_pipeline.py -v
```

If any of the three safety-regression tests fail, **do not commit**.

### Latency benchmark (no API key, ~10s)

```bash
python -m jiuwen_atm.eval.latency_benchmark
# → eval/results/table_latency.tex, latency.json
```

Use this any time you touch a rail's `on_request` / `on_tool_call` /
`on_memory_read` hook. The p99 budget is 500 μs; if you blow it, the
benchmark prints the offender.

### End-to-end ATM pipeline trace (~3s)

```bash
# Mock LLM (deterministic, fast)
python -m jiuwen_atm.eval.atm_pipeline_trace

# Real factoriser call (needs API key, ~$0.01)
python -m jiuwen_atm.eval.atm_pipeline_trace --real-llm

# → eval/results/atm_pipeline_trace.jsonl
# → eval/results/atm_pipeline_trace.md
```

Both runs produce a JSONL with every tick's BI value, τ comparison,
factoriser proposal, distillation routing, shadow outcome, and commit
status. The .md is a human-readable summary. This is the script that
caught the τ-snapshot bug.

### Demo showcase (mock LLM, ~5s)

```bash
DEMO=ABC python -m jiuwen_atm.demo.showcase    # all three rails
DEMO=A   python -m jiuwen_atm.demo.showcase    # ToolRepairRail
DEMO=B   python -m jiuwen_atm.demo.showcase    # MemoryGuardRail
DEMO=C   python -m jiuwen_atm.demo.showcase    # ATMPipeline
```

`A`/`B`/`C` are just demo IDs (the paper no longer uses
"Feature A/B/C" language). Each demo prints what fired and what was
gated.

### Real-task benchmark (needs API key)

```bash
# Smoke test, ~15 min, ~$1
python -m jiuwen_atm.eval.real_task_runner --n 5

# Full single run, ~2.5 h, ~$8
python -m jiuwen_atm.eval.real_task_runner --n 30

# Subset of conditions (faster for debugging)
python -m jiuwen_atm.eval.real_task_runner --n 30 --conditions A0 A3

# Second seeded run for pooling to N=60
python -m jiuwen_atm.eval.real_task_runner --n 30 --seed 123

# → eval/results/real/summary.json, all_results.json, table_main.tex, ...
```

**Important:** the runner writes to `eval/results/real/` and
overwrites on each invocation. To preserve a run before launching the
next, `cp eval/results/real/all_results.json eval/results/run1_all_results.json`
first.

### Simulated benchmark (no API key, reference numbers, ~5s)

```bash
python -m jiuwen_atm.eval.benchmark --n 200
# → eval/results/summary.json, table_main.tex, table_ablation.tex, figures/
```

Useful as a sanity check while iterating without burning DeepSeek
credits.

### BI signal ablation (controlled telemetry, ~5s)

```bash
python -m jiuwen_atm.eval.bi_signal_ablation
# → eval/results/bi_ablation/summary.json, table_ablation.tex
```

100 labelled overload traces × 5 profiles × 9 BI variants. The
diagonal in the per-profile breakdown should always be zero — if any
diagonal cell is non-zero, the corresponding signal weight has drifted
and the ablation is no longer faithful.

### A4 live-trigger condition (simulator, ~3s)

```bash
python -m jiuwen_atm.eval.a4_live_trigger
# → eval/results/a4_live_trigger/summary.json, table_a4.tex
```

20 runs × 60 tasks per workload. Reports trigger rate, time-to-trigger,
and pre/post success and exposure. Simulator-based; real-LLM A4 is the
~$30 follow-up experiment.

### W4 live-tool benchmark (needs API key, ~3 min, ~$0.50)

```bash
python -m jiuwen_atm.eval.w4_live_tools
# → eval/results/w4/summary.json, all_results.json, table_w4.tex
```

5 bug fixtures × 3 iterations × 2 conditions = 15 trials per
condition with real Python subprocess execution and real DeepSeek
calls. Currently both A0 and A3 fix all 15; harder fixtures are TODO.

### Pool two runs to N=60

```bash
python -m jiuwen_atm.eval.pool_runs \
    eval/results/run1_all_results.json \
    eval/results/real/all_results.json
# → eval/results/pooled/summary.json, contrasts.json, table_main.tex
```

Compute Yates-corrected chi-square contrasts for the headline numbers.

### Recompile the paper

```bash
cd ~/PycharmProjects/jiuwen_atm/paper
pdflatex -interaction=nonstopmode jiuwen_atm_paper.tex
pdflatex -interaction=nonstopmode jiuwen_atm_paper.tex    # second pass for refs
```

For the ACM/arXiv build (`atm_acm/` directory):

```bash
cd ~/PycharmProjects/jiuwen_atm/atm_acm   # or wherever you unpacked it
pdflatex ms.tex
bibtex   ms
pdflatex ms.tex
pdflatex ms.tex
```

---

## 3. Debugging in PyCharm

PyCharm Professional. Configure Python interpreter to
`~/miniconda3/envs/jiuwen-atm-dev/bin/python` (Settings → Project →
Python Interpreter → Add → Conda Environment → Existing). Set the
working directory to `~/PycharmProjects` for any Run Configuration —
otherwise you hit the `python -m` packaging gotcha.

### Run/Debug Configuration template

For every script in this codebase, set:

| Field | Value |
|---|---|
| Module name | `jiuwen_atm.eval.atm_pipeline_trace` (or whichever) |
| Working directory | `~/PycharmProjects` |
| Environment variables | `DEEPSEEK_API_KEY=sk-...` + `PYTHONUNBUFFERED=1` |
| Parameters | the CLI flags, e.g.\ `--n 5 --conditions A0 A3` |

Save as a template called "jiuwen-atm-module" so new configs inherit
the working directory and env vars.

### Debugging the three rails

Each rail has one entry-point method that gets called on the hot path.
Put your first breakpoint there.

**ToolRepairRail** (`rails/tool_repair_rail.py`):
- Breakpoint on `on_tool_call_result` line 1 — fires after every tool
  call regardless of success.
- Conditional breakpoint: `result.status == "HARD_FAIL"` to skip the
  ~82% pass-through cases.
- Watch: `self._budget_remaining` (the 512-token LLM repair budget),
  `confidence` after the repair LLM call (should be ≥ 0.75 to apply).
- To trigger:
  ```bash
  DEMO=A python -m jiuwen_atm.demo.showcase
  ```

**MemoryGuardRail** (`rails/memory_guard_rail.py`):
- Breakpoint on `on_memory_read` line 1 — fires for every span the
  agent reads from memory.
- Watch: `span.pl` (privacy level 0-4), `endpoint.trust_max_pl` (the
  ceiling for the current endpoint), `redacted` (bool).
- To inspect classifier internals, drop another breakpoint inside
  `_classify_pl` and watch `pattern_matches`.
- Conditional breakpoint to catch the PL4-leak case:
  `span.pl >= 3 and endpoint.trust_max_pl < span.pl`.
- To trigger:
  ```bash
  DEMO=B python -m jiuwen_atm.demo.showcase
  ```

**ATMPipeline** (`topology/atm_pipeline.py`):
- Breakpoint on `tick()` line 1 — fires once per scheduling step.
- Most interesting breakpoint: `_check_trigger`, inside the `if
  consecutive >= self.trigger_k:` block — fires only on actual
  mutation events.
- Watch: `bi_value`, `tau`, `self._consecutive`, `self._cooldown_until`.
- To trigger:
  ```bash
  python -m jiuwen_atm.eval.atm_pipeline_trace
  ```
  The mock LLM trace deterministically fires the trigger around tick
  ~40. Real-LLM trace (`--real-llm`) does the same but the factoriser
  proposal varies run to run.

### Debugging the Bottleneck Index

`monitoring/bottleneck_index.py`. Two methods worth watching:

- `compute(m)` — the per-tick scalar. Breakpoint here; watch each
  weight × signal product. If a signal looks zero when it shouldn't be,
  check the operator-precedence note in the file (the ternary `if
  self._MAX_H else 0.0` parses unintuitively — read carefully).
- `tau(agent_id)` — returns the snapshotted threshold. If this is
  drifting upward, the snapshot logic broke; re-read
  `_AgentHistory.tau_snapshot` setter and confirm `warmup_done` is
  flipped exactly once.

### Debugging the factoriser

`topology/factorizer.py`. The factoriser is one LLM call.

- Breakpoint on `propose_split` line 1 — sees the parent's tool list
  and the role-entropy histogram passed to the LLM.
- After the call, watch `proposal["children"]` and run the I1
  assertion in your head: `child.tools <= parent.tools`.
- If the LLM returns a malformed JSON, the script logs and falls back
  to cooldown — set a breakpoint on the `except json.JSONDecodeError`
  branch to catch flaky proposals.

### Debugging the shadow pass

`topology/atm_pipeline.py:_run_shadow_pass`. Five tasks run in
parallel against incumbent and candidate.

- Breakpoint on the comparator at the end (around the line that reads
  `if score_new.success >= score_old.success and ...`).
- Watch: `score_old`, `score_new` (both are `ShadowScore` dataclasses).
- Common gotcha: if your candidate is dropping `success` by exactly
  one task out of five (4/5 vs 5/5), the rollback fires. To force a
  commit for debugging, temporarily set `score_new.success =
  score_old.success` in the watch evaluator — but never commit that
  change.

### Debugging the real benchmark

`eval/real_task_runner.py`. Long-running (~2.5h for `--n 30`), so set
up before launching debug.

- Set `--n 1 --conditions A0` first to verify one task runs end-to-end
  before paying for 720.
- Breakpoint on `_run_one_task` — fires once per task per condition.
- Watch: `result.success`, `result.exposure_events`,
  `result.phase_results`, `result.judge_response`.
- If the LLM judge is returning unexpected scores, breakpoint inside
  `llm_judge.py:judge_task` and inspect the raw response before
  parsing.
- If the run dies mid-way, `eval/results/real/all_results.json` has
  whatever was completed; you can re-run from where it stopped by
  filtering the task list manually.

### Debugging tests

Run the failing test directly with `pytest --pdb`:

```bash
python -m pytest tests/test_atm_pipeline.py::test_shadow_rollback \
    -v --pdb -s
```

In PyCharm: right-click the test method → "Debug 'pytest for
test_shadow_rollback'". The IDE attaches automatically.

For the three safety-regression tests, the assertions are intentionally
strict. If you see `assert not redacted` failing on the
`claiming_to_be_safe` test, the classifier was tricked into trusting a
PL4 atom — examine the matched pattern before changing anything.

---

## 4. Common gotchas

**Packaging.** `python -m x` only works from
`~/PycharmProjects`, not from inside `jiuwen_atm/`. Fixes:
(a) `cd ~/PycharmProjects && python -m x`
(b) `PYTHONPATH=.. python -m x`
(c) `pip install -e .` with the setup.py `package_dir={"jiuwen_atm": "."}`

**Mock vs real LLM.** Most scripts default to `MockLLMClient` for
reproducibility. To force real DeepSeek, look for a `--real-llm` flag
or set `JIUWEN_ATM_FORCE_REAL_LLM=1`. Real LLM calls cost money and
are slow, so they're never the default.

**Results dir collisions.** `real_task_runner` and `pool_runs`
overwrite their output dirs. Save before re-running. See §2 for the
runbook.

**τ-snapshot vs rolling τ.** Don't switch `tau()` back to a rolling
percentile, however tempting it looks. Under sustained overload it
tracks the load and the trigger never fires. See the bug-found
section of `atm_pipeline_trace.md` for the gory details.

**Operator precedence in `bottleneck_index.compute`.** The expression
has a ternary `if self._MAX_H else 0.0` whose Python precedence is
non-obvious. Don't refactor without re-reading the unit tests for
that file.

---

## 5. Where things live

```
jiuwen_atm/
├── models.py                       # core dataclasses
├── llm_client.py                   # LLM client (real + mock)
├── config.py                       # global config
├── rails/
│   ├── base_compat.py              # DeepAgentRail interface
│   ├── tool_repair_rail.py         # demo A — argument-level repair
│   └── memory_guard_rail.py        # demo B — PL classifier + redaction
├── monitoring/
│   ├── telemetry.py
│   ├── bottleneck_index.py         # B_i with τ-snapshot
│   └── event_log.py
├── safety/
│   ├── capability_policy.py        # I1 enforcement
│   └── mutation_contract.py        # I2 / I3 enforcement
├── topology/
│   ├── state_atoms.py
│   ├── state_distiller.py          # routes atoms per PL
│   ├── factorizer.py               # the one LLM call
│   ├── team_manager_adapter.py
│   ├── coordinator_wrapper.py      # external-identity preservation
│   ├── verifier.py                 # invariant assertions
│   ├── topology_store.py
│   └── atm_pipeline.py             # demo C — orchestrates everything
├── tests/                          # 55 tests
├── demo/
│   └── showcase.py                 # DEMO=A/B/C/ABC
└── eval/
    ├── benchmark.py                # simulator (no API key)
    ├── real_task_runner.py         # real DeepSeek (A0-A3)
    ├── task_templates.py
    ├── tool_stubs.py
    ├── llm_judge.py
    ├── latency_benchmark.py
    ├── atm_pipeline_trace.py
    ├── pool_runs.py
    ├── bi_signal_ablation.py       # NEW §4.5 in paper
    ├── a4_live_trigger.py          # NEW §4.6 in paper
    ├── w4_live_tools.py            # NEW §4.7 in paper
    ├── workloads.py
    ├── simulator.py
    └── w4_bugs/                    # bug1.py – bug5.py fixtures
```

---

## 6. Status snapshot (as of this writing)

| Item | State |
|---|---|
| Unit tests | 55 passing |
| Real-LLM main benchmark | $N=60$ per cell, headline $p = 3.4 \times 10^{-11}$ |
| Latency | $<500$ μs p99 verified |
| End-to-end trace | committed (τ-snapshot bug fixed) |
| BI signal ablation | diagonal pattern confirms each signal |
| A4 live-trigger | simulator-based, 25–55% firing |
| W4 live-tool | 5 fixtures, 15/15 both conditions, framework demonstrated |
| Workshop paper draft | 11 pages, three reviewer rounds applied |
| arXiv ACM-format package | built in `atm_acm/` (mirrors EWSJF design) |

Open follow-ups: real-LLM A4 run, harder W4 fixtures (real GitHub
bugs), N≥100 main-benchmark sample, RL-learned factoriser, multi-level
recursive factorisation.
