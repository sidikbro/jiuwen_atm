# JiuwenSwarm ATM — Install & Test Guide

## What this package is

`jiuwen-atm` adds three features to JiuwenSwarm on top of `openjiuwen` (agent-core):

| Feature | What it is | How it integrates |
|---|---|---|
| **A** Tool-Call Diagnostic Repair | `ToolRepairRail` | `DeepAgentRail` registered in `deep_agent.py` |
| **B** Memory Privacy Guard | `MemoryGuardRail` | `DeepAgentRail` registered in `deep_agent.py` |
| **C** Autonomous Topology Mutation | `ATMPipeline` | Called from `AgentServer` message handler |

---


## Quick start (standard Python install)

```bash
git clone https://github.com/sidikbro/jiuwen_atm.git
cd jiuwen_atm

# Create env (Python 3.11+)
conda create -n jiuwen-atm python=3.11 -y
conda activate jiuwen-atm

# Install in editable mode with dev dependencies
pip install -e ".[dev]"

# Verify
python -m pytest tests/ -q
# expect: 55 passed
```

After this, `python -m jiuwen_atm.X` works from any directory. The `[dev]`
extra pulls pytest + pytest-asyncio. Other extras: `[ui]` for `rich`,
`[schema]` for `jsonschema`, or `[all]` for everything.

For openjiuwen and JiuwenSwarm integration, see the sections below.

## Prerequisites

| Requirement | Version | Notes |
|---|---|---|
| Python | 3.11+ | 3.11.4 recommended (same as agent-core) |
| uv | latest | Preferred; pip also works |
| Git | 2.x | Required for worktree operations in Feature C |

---

## Step 1 — Clone agent-core and install openjiuwen

```bash
git clone https://github.com/openJiuwen-ai/agent-core.git
cd agent-core
git checkout develop        # or main — check the repo's default branch

# Install with pip (works on Linux, macOS, Windows; recommended if you
# already have a conda or venv active):
pip install -e ".[dev]"

# Alternative on Linux/macOS without an active env: uv sync (creates .venv/
# inside the project — do NOT use this when you have conda active, it will
# install into a separate venv that your conda env cannot see).
# uv sync
```

Verify:
```bash
python -c "from openjiuwen.harness.rails.base import DeepAgentRail; print('openjiuwen OK')"
```

If this succeeds, `jiuwen-atm`'s Rails will automatically use the real `DeepAgentRail`
instead of the standalone stub. All tests pass either way.

---

## Step 2 — Clone JiuwenSwarm

```bash
cd ..
git clone https://github.com/openJiuwen-ai/jiuwenswarm.git
cd jiuwenswarm
git checkout develop
uv sync    # or pip install -e ".[dev]"
```

---

## Step 3 — Install jiuwen-atm

```bash
# From the root of this repo
cd /path/to/jiuwen_atm

# Install in editable mode with all dependencies
pip install -e ".[llm,dev]"
```

Or with uv:
```bash
uv pip install -e ".[llm,dev]"
```

---

## Step 4 — Configure LLM API key

DeepSeek is recommended (best quality-to-cost ratio for the repair and
factorisation calls):

```bash
export DEEPSEEK_API_KEY=sk-your-key-here
export LLM_BASE_URL=https://api.deepseek.com
export LLM_MODEL=deepseek-chat
```

For OpenAI:
```bash
export OPENAI_API_KEY=sk-your-key-here
# LLM_BASE_URL defaults to openai if DEEPSEEK_API_KEY is not set
export LLM_MODEL=gpt-4o-mini
```

If neither key is set, `MockLLMClient` is used automatically. All tests
pass without a real API key.

---

## Step 5 — Run tests

### Full suite (no API key required)

```bash
cd /path/to/jiuwen_atm
pytest tests/ -v
```

Expected output:
```
55 passed in 0.8s
```

### Adversarial safety regression tests (REQUIRED before every release)

These must pass before shipping MVP 2, MVP 3, or MVP 4:

```bash
pytest tests/test_rails.py -v -k "adversarial or pl4_never or claiming_to_be_safe"
```

Expected: all 3 pass.

### Individual test files

```bash
pytest tests/test_rails.py -v        # Feature A (ToolRepairRail) + Feature B (MemoryGuardRail)
pytest tests/test_monitoring.py -v   # Bottleneck Index + Telemetry
pytest tests/test_topology.py -v     # Feature C (ATM pipeline, factoriser, distiller, etc.)
```

### With coverage

```bash
pip install pytest-cov
pytest tests/ --cov=jiuwen_atm --cov-report=term-missing
```

---

## Step 6 — Integrate with JiuwenSwarm

### Features A and B: register the Rails

Find the harness factory in JiuwenSwarm
(`jiuwenswarm/agents/harness/cli/agent/factory.py` or wherever `DeepAgent`
is assembled) and add the Rails:

```python
from jiuwen_atm.rails.tool_repair_rail import ToolRepairRail
from jiuwen_atm.rails.memory_guard_rail import MemoryGuardRail
from jiuwen_atm.monitoring.event_log import FileEventLog
from llm_client import default_client

log = FileEventLog(".jiuwenswarm/workspace/agent/atm_events.jsonl")

repair_rail = ToolRepairRail(
    llm_client=default_client(),
    event_log=log,
    repair_threshold=0.75,   # min confidence to apply repair
    max_tokens=512,          # token budget for repair call
)

memory_rail = MemoryGuardRail(
    trust_level="cloud_public",   # adjust per endpoint
    event_log=log,
)

# Add to the agent's rails list before building DeepAgent
# The exact API depends on JiuwenSwarm's harness factory
agent = build_deep_agent(
    ...,
    extra_rails=[repair_rail, memory_rail],
)
```

**For MemoryGuardRail**: the Rail fires in `before_model_call`. It scans
`ctx.model_inputs.prompt_parts` and writes redacted versions to
`ctx.model_inputs.safe_parts`. The harness must use `safe_parts` if set.
Check `openjiuwen/harness/rails/memory/memory_rail.py` for the correct
injection point in the existing memory pipeline.

**For ToolRepairRail**: the Rail fires in `before_tool_call` when
`ctx.tool_inputs.exception_type` is set (i.e., the tool previously failed
and is being retried). It writes corrected args to
`ctx.tool_inputs.corrected_args`. The harness must substitute these before
re-executing the tool.

### Feature C: wire the ATM pipeline

```python
from jiuwen_atm.topology.atm_pipeline import ATMPipeline
from jiuwen_atm.topology.topology_store import TopologyStore
from jiuwen_atm.monitoring.telemetry import AgentTelemetry
from jiuwen_atm.safety.capability_policy import CapabilityPolicy, PolicyConfig

telemetry = AgentTelemetry()
policy = CapabilityPolicy()

# Register each agent's permitted tools + memory scope
# (read from JiuwenSwarm's existing config.yaml tool_permissions section)
policy.register(PolicyConfig(
    agent_id="Research_Agent",
    allowed_tools={"search", "scrape", "summarise"},
    memory_scope={"urls", "queries", "raw_pages", "task_contract"},
))

atm = ATMPipeline(
    llm_client=default_client(),
    telemetry=telemetry,
    policy=policy,
    event_log=log,
    store=TopologyStore(".jiuwenswarm/workspace/agent/topology_profiles"),
    # adapter=LiveTeamManagerAdapter(team_manager)  ← Week 6-7
)

# In AgentServer message handler (every N=10 interactions):
result = atm.on_tick(agent, agent_context=current_context, tick=tick_n)
if result.went_live:
    # Coordinator wrapper applied.
    # Update your agent registry with atm.get_agent(agent.agent_id)

# After each task completes:
atm.on_task_complete(agent.agent_id, success=task_ok, exposure_events=0)

# Promote from shadow to live (requires operator approval):
atm.enable_live_mutate(agent.agent_id)
```

---

## Environment variables reference

| Variable | Default | Description |
|---|---|---|
| `DEEPSEEK_API_KEY` | — | API key for DeepSeek (recommended) |
| `OPENAI_API_KEY` | — | API key for OpenAI (fallback) |
| `LLM_BASE_URL` | `https://api.deepseek.com` | LLM API base URL |
| `LLM_MODEL` | `deepseek-chat` | Model name |

---

## Troubleshooting

**`ImportError: cannot import name 'DeepAgentRail'`**
→ openjiuwen is not installed. The package falls back to the standalone stub automatically.
   Install agent-core if you need live integration.

**`RuntimeWarning: ATMPipeline using StandaloneAdapter`**
→ Expected during development. Suppress by passing `adapter=LiveTeamManagerAdapter(...)`.

**`AssertionError: Invariant I3 violated: shadow_completed must be True`**
→ You called `apply_coordinator_wrapper()` without a shadow pass.
   Call `verifier.run_shadow_pass(agent_id, contract)` first.

**Tests fail with `asyncio` deprecation warning**
→ Harmless deprecation in Python 3.10+. Upgrade to `pytest-asyncio>=0.21`
   and add `asyncio_mode = auto` to `pytest.ini` (already included).

**`LLMClientError: No response registered for 'FactorizationPlanSchema'`**
→ You're running the factoriser test with `MockLLMClient` but forgot to
   call `mock_llm.register("FactorizationPlanSchema", ...)`. See `test_topology.py`.
