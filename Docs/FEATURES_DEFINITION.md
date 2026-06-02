# JiuwenSwarm ATM — Additional Features Definition

## Overview

Three implemented features (A, B, C) are in production.
Feature D is defined and deferred.
Features E–H are proposed here for the next planning cycle.

---

## Feature D — Behaviour-to-Tool Compilation *(defined, MVP 5)*

**Problem.** Agents repeatedly execute the same sequence of 3–5 tool calls to accomplish a subtask (e.g., always: `search → scrape → summarise` with the same parameter patterns). Each repetition carries full LLM overhead. The agent re-derives the same chain every time.

**Solution.** A runtime observer watches tool-call sequences across sessions. When a sequence exceeds a frequency threshold and its inputs/outputs show stable structure, the sequence is compiled into a deterministic Python function and promoted as an MCP server tool. The new tool is registered in the harness and appears in the agent's tool list on the next session.

**Distinction from Auto Harness skill actions.** Auto Harness optimises skill descriptions (natural language, SKILL.md) in response to user goals. Feature D promotes *observed runtime sequences* into *executable MCP tools* — different input (runtime observation vs. user goal), different output (deterministic Python vs. updated doc).

**Key components.**
- `SequenceObserver` Rail (`after_tool_call`): records tool name + arg patterns to a JSONL log
- `SequenceAnalyser`: runs periodically, finds frequent stable sequences (min_frequency=10, stability_threshold=0.85)
- `ToolCompiler`: generates Python function, wraps as MCP server, registers via harness tool discovery
- Rollback: if the compiled tool degrades task success rate, deregister and fall back

**Complexity.** High. MCP server generation and dynamic registration require careful harness integration. Defer until Features A–C are stable in production.

---

## Feature E — Topology Profile Replay *(proposed, MVP 6)*

**Problem.** Every overload event for a given agent type triggers a fresh LLM factorisation call (≈800ms). If the same agent with the same tool set has been successfully mutated before, the system already knows the right split — it just doesn't use that knowledge.

**Solution.** Before calling the factoriser, check the `TopologyStore` for committed profiles for this agent type and tool set. If a high-confidence match exists (tool set overlap > 0.9, same dominant signals), skip the LLM call and use the stored profile directly, subject to shadow validation.

**Key components.**
- `ProfileMatcher`: cosine similarity on tool set + signal pattern vectors, returns best match
- `ATMPipeline` change: `if profile_match.confidence > 0.85: skip factoriser, use stored profile`
- Shadow validation still runs (I3 is never bypassed)
- Experience credit: if replay succeeds, increment profile reuse_count

**Expected gain.** Reduces factorisation latency from ~800ms to ~50ms for recurring overload patterns. Particularly valuable for agents that operate in predictable load cycles (e.g., daily batch research tasks).

**Complexity.** Medium. Profile matching is straightforward. The main risk is false matches when tool sets are similar but tasks are structurally different.

---

## Feature F — Fleet-Level Bottleneck Aggregation *(proposed, MVP 6)*

**Problem.** The current Bottleneck Index is per-agent. If 4 agents in the same team all show elevated B_i simultaneously, the problem may be the task itself (too complex for the current team configuration), not any individual agent. Feature C would attempt to mutate all 4 independently — expensive, potentially conflicting.

**Solution.** A `FleetMonitor` aggregates B_i across all active agents. If `N_agents_above_tau / N_agents_total > fleet_threshold` (default 0.5), it raises a `FleetBottleneckEvent` instead of individual `BottleneckDetected` events. The ATM pipeline pauses individual mutations and instead proposes a team-level restructuring (a higher-level factorisation that treats the whole team as the unit of analysis).

**Key components.**
- `FleetMonitor` (runs alongside ATMPipeline): collects per-agent B_i snapshots, computes fleet_ratio
- `FleetBottleneckEvent`: triggered when fleet_ratio > fleet_threshold for K_fleet=2 ticks
- `TeamFactoriser`: extends the existing factoriser — takes multiple agent specs as input, proposes a reorganised team topology
- Coordination: FleetMonitor blocks individual ATMPipeline mutations during a fleet event

**Expected gain.** Prevents oscillating individual mutations (agent A mutates, then B, then C — each disturbing the others) when the root cause is at the team level.

**Complexity.** High. Team-level factorisation is architecturally novel. Requires careful coordination with individual ATMPipelines. Propose as a research contribution for the paper.

---

## Feature G — Privacy Exposure Audit Report *(proposed, MVP 5)*

**Problem.** The MemoryGuardRail logs every redaction, but the logs are not surfaced in any actionable form. A security/compliance reviewer cannot currently answer: "which agents are generating the most high-PL content?" or "which skills consistently trigger PL3+ redactions?"

**Solution.** A periodic audit report generator reads the event log and produces a structured JSON + Markdown report:
- Top-5 agents by redaction frequency
- Top-5 span types redacted (credential, email, file_path, etc.)
- Per-trust-level breakdown (cloud_public vs cloud_trusted)
- Tasks that consistently produce high-PL content (candidates for redesign)

The report is written to `.jiuwenswarm/workspace/agent/privacy_audit_YYYYMMDD.md` and is also exposed as a JiuwenSwarm slash command: `/privacy-audit`.

**Key components.**
- `AuditReporter`: reads `FileEventLog`, aggregates by agent_id, span_type, trust_level
- Report template: Markdown with summary table + per-agent breakdown
- TUI integration: `/privacy-audit` command in jiuwenswarm-tui

**Complexity.** Low. Pure analytics on the existing event log. No new Rail or pipeline changes needed. Good candidate for the researcher as a side contribution.

---

## Feature H — Adaptive Repair Learning *(proposed, MVP 7)*

**Problem.** The `ToolRepairRail` makes repair decisions based on static confidence threshold (0.75) and basic schema validation. It does not learn from outcomes. A repair that passed validation but failed at execution (tool returned an error despite corrected args) is treated the same as a repair that succeeded.

**Solution.** Extend the repair loop with an outcome feedback channel. After `after_tool_call` records the outcome, if a repair was applied and the follow-up call still failed, the `ToolRepairRail` records a negative experience to the `ExperienceStore` (if available). Future repair attempts for the same tool+exception pattern retrieve these experiences and adjust their confidence threshold upward.

**Key components.**
- `RepairOutcomeTracker`: persists per-tool repair outcomes (success/failure) across sessions
- `AdaptiveThreshold`: raises the confidence threshold for tools with high repair-failure history
- Experience integration: writes to `ExperienceStore` using `ExperienceType.OPTIMIZATION`
- Fallback: if a tool's repair success rate drops below 0.3, flag it for human review

**Complexity.** Medium. Experience store integration is straightforward (already in agent-core). The adaptive threshold logic needs careful tuning to avoid over-penalising.

---

## Summary table

| Feature | Problem | Output | Complexity | Target |
|---------|---------|--------|------------|--------|
| A | Tool call semantic failures pollute context | ToolRepairRail | ✅ Done | MVP 1 |
| B | PL3/4 memory leaks to cloud | MemoryGuardRail | ✅ Done | MVP 2 |
| C | No runtime team restructuring | ATMPipeline | ✅ Done | MVP 4 |
| D | Repeated tool sequences waste LLM budget | MCP tool compilation | High | MVP 5 |
| E | Repeated overload patterns re-invoke LLM | Topology profile replay | Medium | MVP 6 |
| F | Individual mutations miss fleet-level cause | Fleet bottleneck aggregation | High | MVP 6 |
| G | Redaction logs not actionable | Privacy audit report | Low | MVP 5 |
| H | Repair does not learn from failures | Adaptive confidence threshold | Medium | MVP 7 |

---

## Combination opportunity: ATM + MEMTIER

Looking further ahead, there is a natural combination between ATM (Feature C) and MEMTIER. When ATM factorises an overloaded agent into specialised sub-agents, each child needs initialised episodic memory scoped to its role. MEMTIER's two-stage retrieval and attribution loop could be run per-child rather than per-session — children accumulate their own cognitive weights, building role-specific memory quality over time. This is a future research direction, not an immediate feature.
