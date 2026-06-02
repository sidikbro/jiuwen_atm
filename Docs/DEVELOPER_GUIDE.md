# JiuwenSwarm ATM — Developer Guide v1.3

> **For daily commands and PyCharm debugging recipes, see [RUNBOOK.md](RUNBOOK.md).**
> This guide documents the *architecture and design*; RUNBOOK documents the *workflow*.


## Package layout

```
jiuwen_atm/
├── models.py               Shared types (Agent, ToolCallTrace, MemorySpan, etc.)
├── llm_client.py           LLM abstraction (DeepSeek/OpenAI + MockLLMClient)
│
├── rails/
│   ├── base_compat.py      DeepAgentRail shim (real if openjiuwen installed, stub otherwise)
│   ├── tool_repair_rail.py Feature A: Tool-Call Diagnostic Repair Rail
│   └── memory_guard_rail.py Feature B: Memory Privacy Guard Rail
│
├── monitoring/
│   ├── event_log.py        Append-only event log (InMemory + File-backed JSONL)
│   ├── telemetry.py        Signal collection from agent tool calls
│   └── bottleneck_index.py B_i computation with warmup calibration
│
├── safety/
│   ├── capability_policy.py Invariant I1 enforcement (reads JiuwenSwarm's allow/ask/deny)
│   └── mutation_contract.py Contract schema + diff log (stored per mutation)
│
└── topology/
    ├── state_atoms.py       StateAtom schema + decompose_context()
    ├── state_distiller.py   Role-Conditioned State Distillation (Invariant I2)
    ├── factorizer.py        Simplified CRE: one LLM call + I1 assertion
    ├── team_manager_adapter.py StandaloneAdapter (tests) + LiveTeamManagerAdapter stub
    ├── coordinator_wrapper.py  Hot-swap: demote parent, attach children (Invariant I3)
    ├── verifier.py          Shadow mode + validation window + exponential cooldown
    ├── topology_store.py    Profile persistence (JSON files)
    └── atm_pipeline.py      Full Feature C orchestrator
```

## How the Rail system works

openjiuwen's `DeepAgentRail` (in `openjiuwen/harness/rails/base.py`) extends
the core `AgentRail` with 10 lifecycle hooks:

```
Standard (AgentRail):           Added by DeepAgentRail:
  before_tool_call                before_task_iteration
  after_tool_call                 after_task_iteration
  before_model_call
  after_model_call
  before_invoke
  after_invoke
  on_error
  on_finish
```

`rails/base_compat.py` tries to import the real class. If openjiuwen is not
installed, it falls back to a stub with the same interface. All tests pass
either way. In production, pass real `DeepAgentRail` subclasses to the
JiuwenSwarm harness factory.

### Feature A — ToolRepairRail

**Hook:** `before_tool_call`

Fires when `ctx.tool_inputs.exception_type` is set (the tool previously
failed and the agent is retrying). Classifies the failure:

- **SOFT** (TimeoutError, ConnectionError, etc.) → skip, log, let standard retry run
- **HARD** (ValidationError, JSONDecodeError, bad args) → call repair agent

The repair agent makes one bounded LLM call (≤512 tokens). If confidence ≥ 0.75
and the repaired args pass JSON schema validation, writes to `ctx.tool_inputs.corrected_args`.
The harness substitutes these on re-execution. The worker sees a clean tool call.

**Hook:** `after_tool_call`

Records the outcome (success/failure, repair_applied) to the event log.
These records feed the Bottleneck Index's `tool_error_rate` signal.

### Feature B — MemoryGuardRail

**Hook:** `before_model_call`

Scans `ctx.model_inputs.prompt_parts`. Each part is classified by PL level
(0-4) using regex patterns (no LLM call). If PL > `max_pl(trust_level)`,
the part is replaced with a typed placeholder:
`[REDACTED:email_address pl=3 hint='user email address']`.

Results written to `ctx.model_inputs.safe_parts`. The harness uses
`safe_parts` if set; original `prompt_parts` if not. Every redaction
is logged (content is NOT logged — only the span type and PL level).

Trust levels and maximum PL:
| Level | Max PL | Use case |
|-------|--------|----------|
| `cloud_public` | PL 1 | Default cloud endpoint |
| `cloud_trusted` | PL 2 | Private/dedicated cloud |
| `local` | PL 4 | Local inference |
| `standard` | PL 1 | Default |

## Feature C — ATM Pipeline

### The three invariants (Python assertions, non-negotiable)

**I1 — Capability Monotonicity** (in `factorizer.py`)
```python
assert set(all_child_tools) <= set(parent_tools)
assert set(child_memory_scope) <= set(parent_scope)
```
After every LLM call. Plan rejected if violated.

**I2 — Quarantine Completeness** (in `state_distiller.py`)
```python
assert result.verify_completeness(atoms)
```
After every distillation. Every atom must have exactly one destination.

**I3 — Shadow-Before-Live** (in `coordinator_wrapper.py`)
```python
assert contract.shadow_completed, "shadow_completed must be True"
```
No topology change without a completed shadow pass.

### Bottleneck Index formula

```
B_i = 0.20·Q + 0.15·C + 0.20·E + 0.20·H + 0.15·R + 0.10·W
```

Where:
- Q = queue_depth / 20 (normalised)
- C = context_thrash events / 100
- E = tool_error_rate (0-1)
- **H = role_entropy** (novel term: entropy of action type distribution)
- R = retry_loop_rate (0-1)
- W = cross_agent_wait / 10 (normalised)

Threshold τ = p95(B_i history after 50-task warmup).
Mutation fires only after K=3 consecutive ticks above τ.

### Shadow mode state machine

```
observe_only  →(Bi>τ for K ticks)→  shadow_mutate  →(approved)→  live_mutate
     ↑                                                                  |
     └──────────────────── rollback on metrics degrade ─────────────────┘
```

`enable_live_mutate(agent_id)` must be called explicitly.
It is NOT automatic. Requires operator/config-level approval.

### TeamManager integration (Weeks 6-7, Stream 2)

`StandaloneAdapter` works in all tests but creates agents that are invisible
to JiuwenSwarm's A2A routing. For production, implement
`LiveTeamManagerAdapter.create_child()` in `topology/team_manager_adapter.py`:

```python
# Files to read first:
# - jiuwenswarm/docs/en/DistributedTeam.md
# - jiuwenswarm/agents/harness/team/team_manager.py
# - jiuwenswarm/agents/harness/team/config_loader.py

def create_child(self, spec: ChildSpec, initial_context: str, parent_trust_level: str):
    # 1. Build config dict that load_team_spec_dict() accepts
    # 2. Create TeamAgentSpec via load_team_spec_dict()
    # 3. Register with self._tm (the live TeamManager)
    # 4. If distributed mode: register with agent registry (agent-protocol)
    # 5. Return ChildAgentHandle(agent_id=spec.id, agent=..., live_handle=spec)
    raise NotImplementedError
```

## Auto Harness interaction

openjiuwen's Auto Harness (in `openjiuwen/auto_harness/`) handles Harness
optimization: evaluate → plan → implement → activate. This is distinct from ATM:

| Auto Harness | ATM (this package) |
|---|---|
| Optimises Harness configuration offline | Restructures agent teams at runtime |
| Triggered by user goal or schedule | Triggered by runtime Bottleneck Index |
| Produces new Expert Harness configs | Produces coordinator + specialised children |
| Persists to `extensions/` directory | Persists to `topology_profiles/` directory |

They can coexist and complement each other. A topology mutation profile
could eventually be fed into Auto Harness as an Expert Harness template.

## Mandatory pre-release tests

Run before MVP 2, 3, and 4:

```bash
# PL4 never reaches cloud
pytest tests/test_rails.py::TestMemoryGuardRail::test_pl4_never_reaches_any_cloud_trust_level

# Web content cannot escalate PL
pytest tests/test_rails.py::TestMemoryGuardRail::test_adversarial_web_source_cannot_escalate_pl

# Content cannot self-declare as safe
pytest tests/test_rails.py::TestMemoryGuardRail::test_content_claiming_to_be_safe_is_classified_by_content

# New tools blocked by I1
pytest tests/test_topology.py::TestCapabilityInvariant::test_new_tool_violates_invariant

# Shadow gate enforced by I3
pytest tests/test_topology.py::TestCoordinatorWrapper::test_shadow_not_completed_raises
```

---

## MEMTIER compatibility

MEMTIER (`jiuwenclaw_memtier` package, `MEMTIER_BACKEND=1`) is a tiered
memory plugin that patches `MemoryIndexManager.search()` with a two-stage
episodic retrieval engine. If it is active on the same JiuwenSwarm instance,
here is how the two systems interact:

### Feature B (MemoryGuardRail)

MEMTIER's patch runs **inside** `MemoryRail`, before `MemoryGuardRail.before_model_call`
fires. The ordering is:

```
MemoryRail.before_invoke
  └─ MemoryIndexManager.search()   ← MEMTIER intercepts here
       └─ episodic retrieval + five-signal ranking
  └─ assembles prompt_parts
MemoryGuardRail.before_model_call  ← we fire here
  └─ scans prompt_parts for PL violations
  └─ writes safe_parts if any redaction needed
```

No code changes are needed. `MemoryGuardRail` classifies content by text,
not by MEMTIER metadata. A low-CW entry can still contain PL4 credentials
that must be redacted — CW is irrelevant to privacy classification.

Note: MEMTIER cognitive weights start at 0.0 on a fresh deployment. Do not
treat CW as a meaningful ranking signal until the attribution loop has run
across many sessions.

### Feature C (ATMPipeline / state distillation)

MEMTIER episodic entries normally reach the agent context as formatted
natural language (after `MemoryRail` assembles them). `decompose_context()`
handles these correctly.

If raw episodic JSON appears in context (debug paths, direct testing),
`state_atoms._infer_type()` detects MEMTIER-specific keys
(`cognitive_weight`, `checksum`, `session_id`) and classifies the chunk as
`TOOL_RESULT`, routing it to the appropriate child role.

### Path isolation — no conflicts

| Path | Owner |
|------|-------|
| `~/.jiuwenswarm/workspace/memory/episodic/` | MEMTIER |
| `~/.jiuwenswarm/workspace/agent/topology_profiles/` | ATM pipeline |
| `~/.jiuwenswarm/workspace/agent/atm_events.jsonl` | EventLog |

### What not to suggest

- Do not suggest tuning MEMTIER's scoring weights. Weight-invariance is a
  confirmed finding: BM25 dominates bounded signals by 5-10×, making
  reweighting ineffective.
- The multi-session retrieval failure (R@2=0.038) requires dense retrieval
  or cross-session entity linking — it cannot be fixed by BM25 parameter
  tuning or additional linear signals.
- MEMTIER's semantic consolidation daemon (Phase 2a) and JiuwenSwarm's
  Dreaming are separate subsystems that should not be modified.


## Configuration and constants

All tunable constants live in `config/defaults.json` and are exposed as typed module-level constants by `jiuwen_atm/config.py`. Six groups:

- `bottleneck_index` — weights, warmup, trigger K, τ percentile, signal clamps
- `atm_pipeline` — validation window W, cooldown base/max/doubling
- `tool_repair_rail` — confidence threshold, repair token budget
- `memory_guard_rail` — per-endpoint trust caps (PL maximum per endpoint class)
- `llm` — model name, base URL, temperatures (env vars override)
- `benchmark` — default N, default seed, workload and condition lists
- `paths` — resolved against the package root

Consume from any module:
```python
import config
print(config.BI_WEIGHTS, config.VALIDATION_WINDOW_W, config.LLM_MODEL)
```

For sweep experiments that need to override a single value, write a JSON file with the same shape and call:
```python
import config
config.load_overrides("my_sweep.json")   # must run before other jiuwen_atm imports
```

## Import policy

All imports are at the top of each file, except for these five **deliberate lazy-loads** of optional third-party dependencies:

1. `from openai import OpenAI` in `llm_client.py` — only loaded if an OpenAI-backed client is requested
2. `from openjiuwen.*` in `rails/base_compat.py` — gracefully degrades to stub interfaces if openjiuwen isn't installed
3. `from rich.*` in `demo/showcase.py` — pretty printing is optional
4. `import pydevd_pycharm` in `demo/showcase.py` — only when `PYCHARM_DEBUG` env var is set
5. `import jsonschema` in `rails/tool_repair_rail.py` — only when a tool schema is supplied

Each of these is wrapped in a `try/except ImportError` block or a feature-flag conditional. Don't hoist them — hoisting would force every consumer of jiuwen_atm to install every optional dep.

Anything outside this list should be at the top of its file.
