# PyCharm Debug Guide — JiuwenSwarm ATM

## Step 1 — Open the project

File → Open → select the `jiuwen_atm/` folder.
PyCharm should detect `setup.py` and offer to create a run configuration.

## Step 2 — Set the Python interpreter

Settings → Project → Python Interpreter → Add Interpreter → Conda Environment
→ Existing environment → select `jiuwen-atm-dev`

Verify:
```
python -c "from jiuwen_atm.rails.base_compat import LIVE_MODE; print(LIVE_MODE)"
```
Should print `True` if openjiuwen is installed.

## Step 3 — Create Run Configuration

Run → Edit Configurations → + → Python

| Field | Value |
|-------|-------|
| Script path | `demo/showcase.py` |
| Working directory | `/path/to/jiuwen_atm` |
| Environment variables | `DEMO=ABC` (or `A`, `B`, `C` for one feature) |

Click OK, then Run (Shift+F10).

## Step 4 — Breakpoints

Recommended breakpoints to set before running:

**Feature A — tool repair logic:**
```
rails/tool_repair_rail.py  line: tier = _classify(exc_t, exception_summary(ctx))
rails/tool_repair_rail.py  line: repaired = await self._repair(...)
rails/tool_repair_rail.py  line: set_corrected_args(ctx, repaired["args"])
```
Step through `_classify()` to see SOFT/HARD decision.
Step into `_repair()` to see the LLM call and confidence check.

**Feature B — PL classification:**
```
rails/memory_guard_rail.py  line: pl = classify_span(span)
rails/memory_guard_rail.py  line: safe.append(_placeholder(st, int(pl)))
```
Inspect `span.content`, `pl`, `max_allowed` in the Variables panel.

**Feature C — bottleneck detection:**
```
monitoring/bottleneck_index.py  line: return (w.alpha * min(...
topology/factorizer.py          line: plan: FactorizationPlanSchema = self._llm.complete_structured(
topology/coordinator_wrapper.py line: assert contract.shadow_completed
```
At the bottleneck index line, inspect each weighted signal.
At factorizer, inspect `plan.children` to see the proposed split.
At coordinator_wrapper, inspect `updated` to see the demoted parent.

## Step 5 — Watch expressions

Add these to the Watches panel:

```python
# In tool_repair_rail.py context:
ctx.tool_inputs.exception_type
ctx.tool_inputs.corrected_args
resp.confidence

# In memory_guard_rail.py context:
pl
max_allowed
int(pl) > int(max_allowed)

# In bottleneck_index.py context:
m.role_entropy / self._MAX_H
m.tool_error_rate
h.consecutive
```

## Step 6 — Debug with real openjiuwen (LIVE_MODE=True)

When openjiuwen is installed, `LIVE_MODE=True` and the Rails receive the real
`AgentCallbackContext`. To debug a live Rail invocation:

1. In JiuwenSwarm's harness factory, add the Rails with the debugger attached
2. Set a breakpoint in `before_tool_call` or `before_model_call`
3. Run a JiuwenSwarm task that exercises the relevant feature
4. PyCharm will pause at the breakpoint when the Rail fires

To attach the debugger to a running JiuwenSwarm process:
```bash
# In your JiuwenSwarm startup script, add:
export PYCHARM_DEBUG=1
# Then start jiuwenswarm — showcase.py shows the settrace() call pattern
```

Or use Run → Attach to Process in PyCharm.

## Step 7 — Run single feature

```bash
# Feature A only
DEMO=A python demo/showcase.py

# Feature B only
DEMO=B python demo/showcase.py

# Feature C only
DEMO=C python demo/showcase.py

# All features
DEMO=ABC python demo/showcase.py
```

## Common issues

**Import error `No module named 'jiuwen_atm'`**
→ `cd` to the parent of `jiuwen_atm/` and run `pip install -e jiuwen_atm/`

**`LIVE_MODE=False` when openjiuwen is installed**
→ Wrong interpreter selected. Check Settings → Python Interpreter.

**Feature C doesn't trigger**
→ The demo seeds warmup history artificially (see `h.b_values = _deque(...)`).
   This is intentional — in production, warmup runs over 50 real tasks.
