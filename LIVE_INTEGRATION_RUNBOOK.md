# LIVE_INTEGRATION_RUNBOOK.md — Reproducing the JiuwenSwarm + ATM live session

> Tested 2026-06-03 on Windows 10, conda env `jiuwen-atm` (Python 3.11),
> DeepSeek V4 Flash via OpenAI-compatible API. All 3 ATM rails registered,
> tool calls executed, agent completed e2a.complete.

---

## Prerequisites

| What | Where |
|---|---|
| jiuwen_atm | `pip install -e .` in the repo root |
| jiuwenswarm | `pip install -e .` in the jiuwenswarm clone |
| openjiuwen (agent-core) | `pip install -e .` from `agent-core` repo, branch `develop` |
| DeepSeek API key | https://platform.deepseek.com — rotate after any plaintext exposure |
| conda env | `jiuwen-atm` with Python 3.11 |

Verify all three are importable:

```powershell
conda activate jiuwen-atm
python -c "import jiuwen_atm; print('atm ok')"
python -c "import jiuwenswarm; print('swarm ok')"
python -c "from openjiuwen.harness.rails.base import DeepAgentRail; print('rails ok')"
```

---

## Step 1 — Install extensions to the agent workspace

```powershell
cd C:\Users\s00565604\PycharmProjects\jiuwen_atm
python install.py --ext-only
```

Verify:

```powershell
Get-ChildItem C:\Users\s00565604\.jiuwenswarm\agent\workspace\extensions
```

Expected: `atm_memory_guard/`, `atm_monitor/`, `atm_tool_repair/`,
`extensions_config.json`.

---

## Step 2 — Configure the LLM model

Edit `C:\Users\s00565604\.jiuwenswarm\config\config.yaml`. Under
`models.defaults`, replace the placeholder values with real credentials:

```yaml
models:
  defaults:
    - model_client_config:
        api_base: "https://api.deepseek.com/v1"
        api_key: "sk-YOUR-ROTATED-KEY"
        model_name: "deepseek-chat"
        client_provider: "OpenAI"
        timeout: 1800
        verify_ssl: false
        custom_headers: {}
      model_config_obj:
        temperature: 0.95
      is_default: true
```

The config supports `${ENV_VAR}` syntax, but during our test env var resolution
was unreliable via CLI. Hardcoding works. If you prefer env vars, set them **in
the same terminal session** before starting the server:

```powershell
$env:API_BASE = "https://api.deepseek.com/v1"
$env:API_KEY = "sk-YOUR-KEY"
$env:MODEL_NAME = "deepseek-chat"
$env:MODEL_PROVIDER = "OpenAI"
```

---

## Step 3 — Apply the session_id patch (jiuwenswarm bug)

The ACP CLI path sends `session_id=None`, which crashes at line ~2998 of
`interface_deep.py`. Apply this one-line fix:

File: `jiuwenswarm/server/runtime/agent_adapter/interface_deep.py`
Line: ~2998

```python
# BEFORE:
if not (session_id.startswith("heartbeat") or session_id.startswith("cron")):

# AFTER:
if session_id and not (session_id.startswith("heartbeat") or session_id.startswith("cron")):
```

Since jiuwenswarm is editable-installed (`pip install -e .`), no reinstall
needed — just save and restart the server.

---

## Step 4 — Add the model bridge (one-time edit)

In `interface_deep.py`, inside the `_resolve_model_for_request` method, just
before the final `return self._model` (around line 1629), add:

```python
try:
    from jiuwen_atm.integration import register_model
    register_model(self._model, self._resolve_model_name())
except Exception:
    pass
```

This registers the jiuwenswarm Model instance with ATM's LLM adapter, enabling
LLM-backed tool repair and Monte Carlo shadow scoring. Fails silently if
jiuwen_atm is not installed.

---

## Step 5 — Start the agent server

```powershell
cd C:\Users\s00565604\PycharmProjects\jiuwenswarm
python jiuwenswarm\server\app_agentserver.py
```

Watch for these lines in the startup log:

```
[AgentServer] ready: ws://127.0.0.1:18092  Ctrl+C to stop
```

The ATM rails register when the first task comes in (not at boot):

```
[RailManager] 加载了 3 个扩展配置
[RailManager] 成功注册 rail 扩展: atm_memory_guard   ✅
[RailManager] 成功注册 rail 扩展: atm_tool_repair     ✅
[RailManager] 成功注册 rail 扩展: atm_monitor         ✅
```

---

## Step 6 — Send a task via the ACP CLI

Open a **second terminal** (keep the server running):

```powershell
conda activate jiuwen-atm
jiuwenswarm-tui acp --gateway-url ws://127.0.0.1:18092 --session-id test-001 "Use the bash tool to run 'dir' and show me the output"
```

The TUI may appear to hang (it doesn't display non-streaming responses well).
Check the **server terminal** for:

```
[LLM] <<< response: content_len=..., tool_call_count=1    ← tool was called
Executing tool: bash with args: {"command": "dir"}         ← bash executed
[LLM] <<< response: content_len=..., tool_call_count=0    ← final answer
response_kind=e2a.complete                                 ← SUCCESS
```

Ctrl+C in the TUI terminal to exit.

---

## Step 7 — Verify the full pipeline

What to confirm in the server log:

| Check | Log line to look for |
|---|---|
| Model resolved | `api_base: 'https://api.deepseek.com/v1'` in the config dump |
| Rails registered | `[RailManager] 成功注册 rail 扩展: atm_*` (3 lines) |
| LLM responded | `[LLM] <<< response:` with `tool_call_count` |
| Tool executed | `Executing tool: bash` |
| Agent completed | `response_kind=e2a.complete` |

---

## Known issues

### TUI doesn't display responses
The `jiuwenswarm-tui acp` CLI doesn't render non-streaming responses. The
server completes correctly (`e2a.complete`) but the TUI appears stuck. Use
Ctrl+C to exit. The full desktop app (Electron) renders responses properly.

### ATM hook dispatch (next step)
The 3 rails register successfully, but `[ATM]` log lines (B_i ticks from
`after_tool_call`) were not observed in this session. The `RailManager` may not
dispatch `after_tool_call` events to extension rails in the current version.
This is the next debug item: verify how `RailManager.dispatch_event` calls
extension rail hooks, and whether `after_tool_call` is in the dispatched event
set.

### Env var resolution
The `${API_BASE}` syntax in `config.yaml` was unreliable when set via
PowerShell `$env:API_BASE`. Hardcoding values in the YAML is the reliable path.

---

## Architecture summary

```
jiuwenswarm (agent server)
  └── RailManager
        ├── atm_memory_guard  (priority 70, no LLM)  → redacts PII in memory spans
        ├── atm_tool_repair   (priority 60, lazy LLM) → repairs failed tool calls
        └── atm_monitor       (priority 40, lazy LLM) → B_i monitoring + MC selection
              └── register_model bridge → connects to jiuwenswarm's Model.invoke
```

No jiuwenswarm fork required. Two edits to `interface_deep.py`:
1. session_id None guard (line ~2998)
2. model bridge registration (line ~1629)

Both are safe no-ops if jiuwen_atm is not installed.

---

## Quick re-run checklist

```
[ ] conda activate jiuwen-atm
[ ] python install.py --ext-only          (copy extensions)
[ ] config.yaml has real api_key/api_base  (not placeholders)
[ ] session_id patch applied               (line ~2998)
[ ] model bridge added                     (line ~1629)
[ ] python jiuwenswarm\server\app_agentserver.py
[ ] jiuwenswarm-tui acp --gateway-url ws://127.0.0.1:18092 --session-id test-001 "your prompt"
[ ] Server log shows: RailManager ✅, LLM response ✅, e2a.complete ✅
```
