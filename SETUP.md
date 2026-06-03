# SETUP.md — JiuwenATM complete setup & integration guide

> This is the single source of truth. It replaces the older INSTALL.md and
> INTEGRATION.md files, which have drifted. Last updated: 2026-06-03, v1.7.1.

---

## 1. Prerequisites

| Requirement | Version | Check |
|---|---|---|
| Python | 3.11 | `python --version` |
| Conda env | `jiuwen-atm` | `conda activate jiuwen-atm` |
| openjiuwen (agent-core) | develop branch | `python -c "from openjiuwen.harness.rails.base import DeepAgentRail; print('OK')"` |
| jiuwenswarm | cloned locally | `C:\Users\s00565604\PycharmProjects\jiuwenswarm` |
| pip deps | jsonschema, rich, numpy, pydantic, pytest | installed by `pip install -e .` |

**openjiuwen** was installed from the `agent-core` repo (branch `develop`):
```powershell
cd C:\Users\s00565604\PycharmProjects\agent-core
pip install -e .
```

---

## 2. Install jiuwen_atm

```powershell
cd C:\Users\s00565604\PycharmProjects\jiuwen_atm
pip install -e .
```

Or use the all-in-one installer (does install + test + extensions + demo):
```powershell
python install.py
```

Subcommands:
```powershell
python install.py --test-only    # reinstall + pytest only
python install.py --ext-only     # copy extensions to workspace only
python install.py --demo-only    # run showcast demo only
```

---

## 3. Verify (81 tests expected)

```powershell
pytest tests/ -q
```

Expected: `81 passed`. If `jsonschema` is missing, some repair tests fail
closed — run `pip install jsonschema` and retest.

---

## 4. Run the showcast demo (no API key, no jiuwenswarm boot)

```powershell
python -m jiuwen_atm.demo.atm_showcase
```

Shows the full ATM decision pipeline: warmup → tau calibration → privacy
redaction → B_i climbing across 6 signals → K-sustain trigger → Monte Carlo
topology selection → mutation decision. Emits `atm_showcast_trace.json`.

See `SPEAKER_NOTES.md` for the recording narration script.

---

## 5. Run the benchmark (needs DeepSeek API key)

```powershell
$env:DEEPSEEK_API_KEY = "sk-your-key"
$env:LLM_MODEL = "deepseek-chat"

# Full 4-condition benchmark (N=30, ~2.5 hours)
python -m jiuwen_atm.eval.real_task_runner --n 30 --seed 42

# Monte Carlo selection condition only
python -m jiuwen_atm.eval.real_task_runner --conditions A5 --n 30 --seed 42

# Single-signal ablation (no API key needed, instant)
python -m jiuwen_atm.eval.bi_single_signal_ablation
```

Results written to `jiuwen_atm/eval/results/real/`.

---

## 6. JiuwenSwarm integration — the extensions

ATM integrates as **three rails** through JiuwenSwarm's supported RailManager
extension system. No fork of jiuwenswarm required.

### What the three rails do

| Rail | Priority | LLM? | What it does |
|---|---|---|---|
| `MemoryGuardRail` | 70 | no | Redacts high-privacy memory spans (regex classifier). Works immediately. |
| `ToolRepairRail` | 60 | yes | Repairs hard tool-call failures in isolation (Bounded Isolated Repair). |
| `ATMMonitorRail` | 40 | lazy | Computes Bottleneck Index each step; on sustained overload proposes a Monte Carlo topology split. |

### Copy extensions to the agent workspace

The extensions go to the **runtime workspace directory**, NOT the jiuwenswarm
source tree:

```powershell
# Find the workspace path (should be C:\Users\s00565604\.jiuwenswarm\agent\workspace)
python -c "from jiuwenswarm.common.utils import get_agent_workspace_dir; print(get_agent_workspace_dir())"

# Copy (or use install.py --ext-only which does this automatically)
$ws = "C:\Users\s00565604\.jiuwenswarm\agent\workspace\extensions"
New-Item -ItemType Directory -Path $ws -Force

$src = "C:\Users\s00565604\PycharmProjects\jiuwen_atm\extensions"
Copy-Item "$src\atm_memory_guard" -Destination $ws -Recurse -Force
Copy-Item "$src\atm_monitor" -Destination $ws -Recurse -Force
Copy-Item "$src\atm_tool_repair" -Destination $ws -Recurse -Force
Copy-Item "$src\extensions_config.json" -Destination $ws -Force
```

**⚠ Do NOT put them in `jiuwenswarm\jiuwenswarm\extensions\`** — that is
jiuwenswarm's own Python package, not the RailManager directory.

Verify:
```powershell
Get-ChildItem "C:\Users\s00565604\.jiuwenswarm\agent\workspace\extensions"
```
Should show: `atm_memory_guard/`, `atm_monitor/`, `atm_tool_repair/`,
`extensions_config.json`.

### Wire the model bridge (enables the LLM-backed rails)

`ToolRepairRail` and Monte Carlo selection need access to the LLM.
JiuwenSwarm's model is `self._model` (an openjiuwen `Model` object). Register
it once at model resolution time.

**Add this block** to `interface_deep.py` in the `_resolve_model_for_request`
method, just before the final `return self._model` (around line 1629):

```python
try:
    from jiuwen_atm.integration import register_model
    register_model(self._model, self._resolve_model_name())
except Exception:
    pass
```

This is the **only edit** to jiuwenswarm source. It fails silently if
jiuwen_atm is not installed, so it's safe to commit.

### Verify the Model.invoke signature

The LLM adapter assumes `await model.invoke(messages=[...])`. Confirm:

```powershell
Get-ChildItem -Path C:\Users\s00565604\.conda\envs\jiuwen-atm\Lib\site-packages\openjiuwen -Recurse -Filter *.py | Select-String -Pattern "async def invoke" | Select-Object Path,LineNumber,Line
```

If the signature differs from `invoke(messages=...)`, adjust the single method
`jiuwen_atm/integration/llm_adapter.py::OpenJiuwenModelLLMClient._ainvoke`.

### Boot and verify

Start the jiuwenswarm agent server (however you normally do). Watch the logs for:

```
[RailManager] 初始化完成，扩展目录: ...                  ← found the extensions dir
[RailManager] 加载了 3 个扩展配置                         ← loaded our 3 extensions
[RailManager] 成功注册 rail 扩展: atm_memory_guard       ← registered
[RailManager] 成功注册 rail 扩展: atm_tool_repair
[RailManager] 成功注册 rail 扩展: atm_monitor
[ATM] model registered (deepseek-chat)                   ← model bridge fired
```

If you see `ImportError: No module named 'jiuwen_atm'`, the package is not
installed in the Python environment the server uses. Run `pip install -e .` in
that environment.

### Send a task and watch the trace

Send any task that drives tool calls (a code task is ideal). Watch for:

```
[ATM] mutation proposed for <agent>: <label> -> {<role>: [tools], ...}
```

The `ATMMonitorRail` event log carries the full trace: per-step `atm_tick`
events (b_i, tau, consecutive, dominant signals) and the
`atm_mutation_proposed` decision.

---

## 7. Graceful degradation

- **No model registered?** `MemoryGuardRail` still works (no LLM needed).
  `ATMMonitorRail` still triggers and selects via a structural heuristic.
  `ToolRepairRail` no-ops safely (never makes a call worse than baseline).
- **ATM not installed at all?** The model bridge is wrapped in `try/except`
  and fails silently. JiuwenSwarm runs exactly as before.
- **jsonschema not installed?** The repair rail logs a warning and fails closed
  (rejects the repair, same as no rail). Install: `pip install jsonschema`.

---

## 8. What's wired vs what's next

**Wired now:**
- Monitoring (B_i over all 6 signals — the precedence bug is fixed)
- K-sustain trigger with per-agent tau calibration
- Tool repair (3-way classifier, context-aware, optional semantic gate)
- Memory-privacy redaction (regex PL classifier, pluggable via PLClassifier ABC)
- Monte Carlo topology selection (candidate generation + structural scoring)
- Full integration layer (async→sync LLM adapter, runtime bridge, 3 extension wrappers)

**Next milestone (not yet wired):**
- **Committing the split**: turning the proposed `{role: [tools]}` into a live
  `TeamAgentSpec` and calling `TeamManager.create_team(...)`.
- **Tool dependency graph** (B18 in IDEAS.md): explicit `requires`/`co_locate`/
  `after` constraints that feed the factoriser and I1 gate.
- **W5 benchmark**: a workload with tool interdependencies where split quality
  matters (the headline MLSys experiment — designed, not yet built).

---

## 9. Project structure

```
jiuwen_atm/                              ← repo root
├── install.py                           ← all-in-one installer
├── SETUP.md                             ← THIS FILE
├── ARCHITECTURE.md                      ← mutation flow diagram (Mermaid)
├── IDEAS.md                             ← bugs fixed + 11 done + B1-B18 backlog
├── SHOWCAST.md                          ← showcast recording guide
├── SPEAKER_NOTES.md                     ← verbatim narration script
├── README.md, DEVELOPER_GUIDE.md, RUNBOOK.md
├── pyproject.toml                       ← pip install -e .
│
├── extensions/                          ← drop into agent workspace
│   ├── README.md                        ← extensions entry-point doc
│   ├── extensions_config.json           ← merge into existing config
│   ├── atm_memory_guard/rail.py         ← no-arg wrapper (no LLM)
│   ├── atm_tool_repair/rail.py          ← no-arg wrapper (lazy LLM)
│   └── atm_monitor/rail.py             ← no-arg wrapper (lazy LLM)
│
├── jiuwen_atm/                          ← the package
│   ├── config/, models.py, llm_client.py
│   ├── monitoring/                      ← bottleneck_index, telemetry, event_log
│   ├── rails/                           ← tool_repair_rail, memory_guard_rail, bir
│   ├── safety/                          ← capability_policy, mutation_contract
│   ├── topology/                        ← atm_pipeline, factorizer, mc_selector
│   ├── eval/                            ← real_task_runner, benchmark, ablation
│   ├── integration/                     ← runtime bridge, llm_adapter, atm_monitor_rail
│   └── demo/atm_showcase.py            ← the showcast
│
├── tests/                               ← 81 tests (7 files)
├── paper/                               ← workshop LaTeX
└── atm_acm/                             ← arXiv ACM format
```

---

## 10. Key commands cheat sheet

```powershell
# activate environment
conda activate jiuwen-atm

# install / update
cd C:\Users\s00565604\PycharmProjects\jiuwen_atm
pip install -e .

# all-in-one (install + test + extensions + demo)
python install.py

# test
pytest tests/ -q

# showcast demo (no API key needed)
python -m jiuwen_atm.demo.atm_showcase

# single-signal ablation (no API key needed)
python -m jiuwen_atm.eval.bi_single_signal_ablation

# full benchmark (needs DEEPSEEK_API_KEY)
$env:DEEPSEEK_API_KEY = "sk-..."
python -m jiuwen_atm.eval.real_task_runner --n 30 --seed 42

# just A5 (Monte Carlo selection)
python -m jiuwen_atm.eval.real_task_runner --conditions A5 --n 30 --seed 42

# copy extensions to workspace
python install.py --ext-only

# find agent workspace path
python -c "from jiuwenswarm.common.utils import get_agent_workspace_dir; print(get_agent_workspace_dir())"
```
