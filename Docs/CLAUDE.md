# PROMPT.md — Context primer for jiuwen_atm

> Paste this into Claude (chat or Claude Code) together with the repo, or keep it
> as `CLAUDE.md` in the repo root so Claude Code auto-loads it. It gives a new
> maintainer or an AI assistant everything needed to work on this project in one
> read. Read it fully before changing anything.

---

## Your role

You are helping maintain **ATM (Autonomous Topology Mutation)** — a research +
production codebase for the openJiuwen / JiuwenSwarm agent runtime, by Toga
Networks (Huawei). Work like a careful engineer: small, tested changes; run the
test suite after edits; never invent benchmark numbers or citations; prefer
minimal diffs over rewrites.

---

## What the project is (one paragraph)

Multi-agent LLM frameworks fix the team topology at boot. When a single agent is
asked to mix too many roles/tools it gets overloaded — tool-call success
collapses, errors snowball, sensitive state can leak. ATM is a runtime mechanism
that monitors overload signals (a six-signal **Bottleneck Index**) and, when a
sustained breach fires, **factorises** the overloaded agent into a coordinator
plus specialised children, **distils** and routes its memory by sensitivity, runs
the new topology in **shadow** mode, and **hot-swaps** only if three safety
invariants hold. It integrates into JiuwenSwarm as three extension **rails** —
no fork. Full method and results are in the paper under `atm_acm/`.

---

## HARD RULES (do not violate)

1. **Keep ATM self-contained.** Do NOT introduce concepts, code, file references,
   or citations from any other project (internal or external) into this codebase
   or its docs. ATM stands alone: detect → factorise → distil → shadow → hot-swap
   → monitor, plus the two helper rails. If asked to merge in an unrelated
   framework or research line, decline and keep the boundary clean.
2. **Keep the paper claim narrow and honest.** The defensible result is:
   *runtime decomposition gives most of the code-task gain; ATM's contribution is
   making that decomposition telemetry-triggered, capability-monotone,
   state-aware, and shadow-validated.* Never claim "better at everything." A1
   (random split) is strong (~53%) by design — that supports the story, don't
   hide or alter it.
3. **Never weaken the invariants for a number.** I1 (capability monotonicity:
   child tools ⊆ parent), I2 (every state atom routed to a PL-permitted set or
   dropped with a logged reason), I3 (no live change without a passed shadow run).
   These are the contribution; do not relax them to improve a metric.
4. **No secrets in the repo.** Never commit API keys. The DeepSeek key used in
   live testing was exposed in plaintext and must be rotated — treat any key in
   history as compromised.
5. **No invented data.** Don't fabricate benchmark numbers, p-values, or arXiv
   IDs. Verified references and the reviewer-fix status are in `PAPER_REVISION.md`.

---

## Repo map

```
jiuwen_atm/                  the Python package (clean, framework-agnostic core)
  monitoring/                bottleneck_index, telemetry, event_log   (the BI)
  topology/                  atm_pipeline, factorizer, mc_selector, state_distiller,
                             state_atoms, coordinator_wrapper, verifier,
                             topology_store, team_manager_adapter
  rails/                     bir, memory_guard_rail, tool_repair_rail, base_compat
  safety/                    capability_policy (I1), mutation_contract (I2/I3)
  integration/              runtime (register_model bridge), llm_adapter,
                             atm_monitor_rail   (the JiuwenSwarm glue)
  eval/                      benchmark, real_task_runner, simulator, tool_stubs,
                             ablations, a4_live_trigger, w4_live_tools, llm_judge
  config.py, models.py, llm_client.py, demo/
extensions/                  the 3 installed rails (what JiuwenSwarm loads):
  atm_memory_guard/ atm_tool_repair/ atm_monitor/ + extensions_config.json
atm_acm/                     the paper (LaTeX: ms.tex + sections/ + figures/)
tests/                       81 tests, all green
install.py                   one-command setup (install + test + extensions + demo)
apply_reviewer_fixes.py      idempotent script that applies the paper reviewer fixes
```

---

## Environment (as used in development)

- Windows 10, conda env `jiuwen-atm` (Python 3.11), PyCharm.
- `jiuwenswarm` cloned and `pip install -e .` (editable — no reinstall after edits).
- `openjiuwen` from agent-core (branch develop).
- Agent workspace: `C:\Users\<user>\.jiuwenswarm\agent\workspace`; extensions go in
  `…\workspace\extensions`.
- Model: DeepSeek via OpenAI-compatible API (`deepseek-chat`,
  `https://api.deepseek.com/v1`). **Hardcode the values in `config.yaml` under
  `models.defaults`** — env-var (`${API_BASE}`) resolution was unreliable in
  testing.

Two patches to JiuwenSwarm's `interface_deep.py` are required (both safe no-ops if
ATM is absent; editable install means no reinstall):
- **session_id None guard** (~line 2998): the ACP CLI sends `session_id=None`,
  which crashes `.startswith()`. Guard with `if session_id and not (...)`.
- **model bridge** (~line 1629, in `_resolve_model_for_request`): register the
  JiuwenSwarm Model with ATM's adapter via
  `from jiuwen_atm.integration import register_model`.

---

## How to run / verify (do this after changes)

```bash
conda activate jiuwen-atm
python -m pytest tests/ -q          # must stay green (currently 81 passed)
python install.py --ext-only        # copy the 3 rails into the agent workspace
# live:
python jiuwenswarm\server\app_agentserver.py        # WS server on ws://127.0.0.1:18092
jiuwenswarm-tui acp --gateway-url ws://127.0.0.1:18092 --session-id t1 "Use bash to run dir"
```
`SETUP.md` is the single source of truth for install/integration;
`LIVE_INTEGRATION_RUNBOOK.md` reproduces a working live session step by step.

---

## Current status & the known gap

Working end-to-end: all three rails register
(`[RailManager] 成功注册 rail 扩展: atm_*`), the DeepSeek model resolves, a tool
call executes (e.g. bash `dir`), and the agent completes (`e2a.complete`).

**Known gap (next debug task):** no `[ATM]` hook lines appear in the logs — the
three rails register, but `after_tool_call` may not be dispatched to extension
rails by `RailManager`. Investigate how `RailManager.dispatch_event` calls
extension-rail hooks and whether `after_tool_call` is in the dispatched set. The
monitor only ticks on tool calls, so until this fires, BI telemetry from live
runs won't accumulate.

Also: the JiuwenSwarm TUI doesn't render non-streaming responses (use Ctrl+C; the
desktop Electron app renders properly) — a UI quirk, not an ATM bug.

---

## The paper (`atm_acm/`)

LaTeX, `acmart` (sigconf, nonacm), arXiv-targeted. The reviewer's must-fixes are
already applied (I2 wording, broken refs, "DeepSeek-V3 with deterministic tool
stubs", W3 full-system attribution, W2 failure analysis, C4 wording). If editing
the paper, run `python apply_reviewer_fixes.py` in `atm_acm/` (idempotent), then
compile **twice** (`pdflatex ms.tex` × 2 — refs resolve on the second pass; a
single pass shows `??` even when labels are correct). Status and the verified
reference list are in `PAPER_REVISION.md`.

Authoritative numbers (do not alter without re-measuring): W2 code success A0 3.3%
→ A1 random 53.3% → A2 factoriser 61.7% → A3 distillation 48.3%; factoriser
+58.4pp over baseline (p < 10⁻¹⁰); rails add < 500 µs p99; 720 DeepSeek-driven
runs with deterministic tool stubs.

---

## Companion docs (read as needed)

- `SETUP.md` — install + integration, single source of truth.
- `ARCHITECTURE.md` — the mutation-flow diagram and module rationale.
- `DEVELOPER_GUIDE.md` — how the rails/pipeline fit together for contributors.
- `RUNBOOK.md` / `LIVE_INTEGRATION_RUNBOOK.md` — operational + live-session repro.
- `PAPER_REVISION.md` — reviewer fixes status + verified references.
- `SPEAKER_NOTES.md` / `SHOWCAST.md` — demo script and walkthrough.
- `IDEAS.md` — prioritised backlog (bugs, completed work, future ideas).
- `FEATURES_DEFINITION.md`, `SELF_METHODS_SURVEY.md` — design background.

When in doubt: keep ATM self-contained, keep the invariants intact, keep the
paper claim narrow and honest, and never commit a key.
