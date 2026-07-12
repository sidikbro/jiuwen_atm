# ATM rails for JiuwenSwarm — start here

This folder contains JiuwenSwarm rail extensions that add **Autonomous
Topology Mutation (ATM)** capabilities to a DeepAgent. They install through
JiuwenSwarm's supported RailManager extension system — **no fork required**.

> New to this? Read this page first (2 min), then `../INTEGRATION.md` for the
> full install + the openjiuwen specifics.

## The original three rails

| Folder | Class | LLM? | What it does |
|---|---|---|---|
| `atm_memory_guard/` | `MemoryGuardRail` | no | Redacts high-privacy-level memory spans before each model call (regex classifier). Works the instant it's installed. |
| `atm_tool_repair/` | `ToolRepairRail` | yes | Repairs hard tool-call failures (wrong arg types, malformed JSON) in an isolated, bounded, confidence-gated call. |
| `atm_monitor/` | `ATMMonitorRail` | lazy | Computes the Bottleneck Index every step; on sustained overload, proposes a Monte Carlo topology split. |

## Wider failure-class coverage (Feature I, opt-in)

These four ship **disabled by default** in `extensions_config.json` — newer
than the original three, opt in explicitly once you're comfortable with them.

| Folder | Class | LLM? | What it does |
|---|---|---|---|
| `atm_reference_repair/` | `ReferenceRepairRail` | yes, for substitution only | Grounded substitution for "referenced a subagent/tool/model that isn't registered right now," chosen only from the real, currently-registered candidate list. Permission-denied failures are diagnostic-only — never repaired. |
| `atm_model_guard/` | `ModelCallGuardRail` | no | Bounded, incremental message-compaction retry when a model call fails on context/token overflow. |
| `atm_loop_guard/` | `LoopGuardRail` | no | Flags repeated/no-progress tool-call sequences. Detection-only — never force-finishes; complements, doesn't replace, JiuwenSwarm's own circuit breaker. |
| `atm_outcome_guard/` | `OutcomeGuardRail` | no | Flags statistically-implausible "successful" tool results (e.g. unexpectedly empty) against a rolling per-(agent, tool) baseline. The only rail here that isn't exception-triggered. Detection-only — never mutates a result. |

See `Docs/FEATURES_DEFINITION.md` Feature I for the full design rationale.

Each folder is a thin no-arg wrapper over the real implementation in the
`jiuwen_atm` package (the RailManager loader instantiates with no arguments, so
the wrappers resolve their dependencies lazily).

## Quick install (3 steps)

1. **Install the package** into the agent's environment:
   ```
   pip install -e /path/to/jiuwen_atm
   ```
2. **Copy this whole `extensions/` content** into the agent workspace:
   ```
   <agent_workspace>/extensions/
   ```
   (find the path: `python -c "from jiuwenswarm.common.utils import get_agent_workspace_dir; print(get_agent_workspace_dir())"`).
   Merge `extensions_config.json` if one already exists — don't overwrite.
3. **Register the model** (enables the LLM-backed rails) — add 4 lines to
   `interface_deep.py`; see `../INTEGRATION.md` step 3.

On the next agent init, `load_user_rails()` registers whichever of the seven
are `enabled: true` in `extensions_config.json` (the original three, by
default). Done.

## Verify it's live

Watch the agent log for the registration lines, then for:
```
[ATM] mutation proposed for <agent>: <label> -> {<role>: [tools], ...}
```
The `ATMMonitorRail` event log holds the full trace (per-tick `atm_tick` +
the `atm_mutation_proposed` decision). That trace JSON is the demo artifact.

## Graceful degradation

- No model registered yet? `MemoryGuardRail` still works (no LLM needed);
  `ATMMonitorRail` still triggers and selects via a structural heuristic;
  `ToolRepairRail` no-ops safely (never makes a call worse than baseline).
- ATM not installed at all? The 4-line bridge is wrapped in `try/except` and
  fails silently — JiuwenSwarm runs exactly as before.

## One thing to verify per openjiuwen version

The LLM adapter assumes `await model.invoke(messages=[...])`. If your
openjiuwen `Model.invoke` differs, adjust the single method
`jiuwen_atm/integration/llm_adapter.py::OpenJiuwenModelLLMClient._ainvoke`.
See `../INTEGRATION.md` step 4.

## Where the real code lives

These wrappers are intentionally tiny. The implementations are in the package:
- `jiuwen_atm/rails/memory_guard_rail.py`, `tool_repair_rail.py`, `bir.py`
- `jiuwen_atm/rails/failure_taxonomy.py` (shared 5-tier classifier), `reference_repair_rail.py`, `model_call_guard_rail.py`, `loop_guard_rail.py`, `outcome_guard_rail.py`
- `jiuwen_atm/monitoring/bottleneck_index.py`, `telemetry.py`, `repair_knowledge_store.py`
- `jiuwen_atm/topology/mc_selector.py` (Monte Carlo selection)
- `jiuwen_atm/integration/` (bridge, adapter, monitor rail)

Architecture and the mutation-flow diagram: `../ARCHITECTURE.md`.
Development log, fixed bugs, and the B1–B17 backlog: `../IDEAS.md`.
