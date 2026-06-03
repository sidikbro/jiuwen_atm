# INTEGRATION.md — running ATM inside JiuwenSwarm

This is the handoff guide for wiring ATM into a JiuwenSwarm deployment. ATM
integrates entirely through JiuwenSwarm's **supported RailManager extension
system** — no fork of jiuwenswarm is required. Three rails are added; the only
touch to jiuwenswarm source is a 4-line model bridge (optional, see step 3).

## What ATM adds (three rails)

| Rail | Priority | LLM? | Hook | Does |
|---|---|---|---|---|
| `MemoryGuardRail` | 70 | no | `before_model_call` | redacts high-privacy-level memory spans before each model call (regex classifier) |
| `ToolRepairRail` | 60 | yes | `before/after_tool_call` | repairs hard tool-call failures in isolation (Bounded Isolated Repair) |
| `ATMMonitorRail` | 40 | lazy | `after_tool_call` | computes the Bottleneck Index each step; on sustained overload proposes a Monte Carlo topology split |

`MemoryGuardRail` needs no LLM and works the moment it's installed.
`ToolRepairRail` and `ATMMonitorRail` resolve the LLM lazily from the runtime
bridge (step 3); without it they degrade gracefully (repair no-ops; monitor
still triggers and selects via a structural heuristic).

## Step 1 — install the package

In the agent's Python environment (the one running jiuwenswarm):
```
pip install -e /path/to/jiuwen_atm
```
This makes `jiuwen_atm` and `jiuwen_atm.integration` importable.

## Step 2 — drop in the extensions

Copy the three extension folders and the config into the agent workspace's
`extensions/` directory (the path is `get_agent_workspace_dir() / "extensions"`;
print it with `python -c "from jiuwenswarm.common.utils import get_agent_workspace_dir; print(get_agent_workspace_dir())"`):

```
<agent_workspace>/extensions/
├── extensions_config.json          # merge with any existing config
├── atm_memory_guard/   (__init__.py, rail.py)
├── atm_tool_repair/    (__init__.py, rail.py)
└── atm_monitor/        (__init__.py, rail.py)
```

If an `extensions_config.json` already exists, merge our three entries into it
(don't overwrite). All three are `"enabled": true`. On the next agent init,
`JiuWenClawDeepAdapter.load_user_rails()` registers every enabled extension —
no further action needed.

## Step 3 — the model bridge (enables the LLM-backed rails)

`ToolRepairRail` and the Monte Carlo selector need an LLM. JiuwenSwarm's model
is `self._model` (an openjiuwen `Model`). Register it once at agent startup by
adding this block to `interface_deep.py`, right after `self._model` is resolved
(e.g. at the end of `_resolve_model` near line 1610, or in `_build_agent_rails`):

```python
try:
    from jiuwen_atm.integration import register_model
    register_model(self._model, self._resolve_model_name())
except Exception:
    pass
```

That is the **only** edit to jiuwenswarm source, and it fails silently if ATM
isn't installed. Without it, `MemoryGuardRail` and `ATMMonitorRail` still work
(monitor uses a structural heuristic); only LLM-backed repair is disabled.

## Step 4 — ⚠ verify the Model.invoke signature

The adapter in `jiuwen_atm/integration/llm_adapter.py` assumes a chat-style
`await model.invoke(messages=[{"role","content"}])`. Confirm against your
openjiuwen version:
```
Select-String -Path <site-packages>/openjiuwen/**/*.py -Pattern "async def invoke"
```
If the real signature differs (e.g. `invoke(prompt=...)` or `.generate(...)`),
adjust the single method `OpenJiuwenModelLLMClient._ainvoke` — everything else
is signature-agnostic.

## Step 5 — see it working

With the rails registered, run any agent task that drives an agent toward
overload (many diverse tool calls + failures). Watch the logs:
```
[ATM] mutation proposed for <agent>: <label> -> {<role>: [tools], ...}
```
The `ATMMonitorRail` event log carries the full trace: per-tick `atm_tick`
events (b_i, tau, consecutive) and the `atm_mutation_proposed` decision. Pull
it via `rail.events()` for the demo trace JSON.

## Scope: what's wired vs what's next

**Wired now:** monitoring (B_i over all 6 signals — the precedence bug is
fixed), the K-sustain trigger, tool repair, memory-privacy redaction, and
Monte Carlo topology *selection* (candidate generation + scoring + argmax,
emitted as a decision with the chosen split).

**Next milestone (not yet wired):** *committing* the split — turning the
proposed `{role: [tools]}` into a live `TeamAgentSpec` and calling
`TeamManager.create_team(...)` to hot-swap the monolith into a coordinator +
children. JiuwenSwarm builds teams from specs upfront, so the live hot-swap
needs a small adapter from an ATM split to a `TeamAgentSpec`. The selection
decision already produces exactly the `{role: tools}` mapping that spec needs.

## Test coverage

`tests/test_integration.py` covers the bridge, the async→sync adapter (incl.
inside a running loop), monitor triggering on sustained overload, and the
no-double-trigger guarantee — all without requiring openjiuwen (DeepAgentRail
is shimmed, the Model is mocked). Run `pytest tests/test_integration.py`.
