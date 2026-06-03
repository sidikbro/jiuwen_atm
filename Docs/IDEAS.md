# IDEAS.md — ATM development log & backlog

> Living document. Section 1 logs bugs found & fixed. Section 2 lists what was
> implemented in the 2026-06-01 debug session. Section 3 is the remaining
> prioritised backlog for whoever continues the project.

---

## 1. Bugs found & fixed

### BUG-1 (CRITICAL): Bottleneck Index dropped 2 of 6 signals
**Found:** 2026-06-01 debug walk-through, Session 4.
**Symptom:** `retry_loop_rate` (ε) and `cross_agent_wait` (ζ) contributed 0.0 to
B_i regardless of value.
**Cause:** operator precedence on the `... if self._MAX_H else 0.0` ternary in
`BottleneckIndex.compute()`. The ternary bound to the entire preceding sum, so
when `_MAX_H` was truthy (always — it is `log2(6)≈2.585`), the expression
collapsed to `(α·Q + β·C + γ·E + δ·H)` and silently discarded `+ ε·R + ζ·W`.
**Impact:** the implementation ran on 4 of the 6 signals the paper's equation
claims. **All benchmark numbers prior to this fix used a 4-signal index and
must be regenerated.** The headline result (role-entropy δ·H drives the W2
improvement) is expected to survive, because δ·H was among the 4 included.
**Fix:** parenthesised the role-entropy term so its guard applies only to that
term. Added `TestSignalCoverage` (7 tests) asserting every signal contributes.
**Status:** FIXED on `dev`. ⚠ Benchmark re-run pending.

### BUG-2: misleading trigger reason string
**Found:** 2026-06-01, Session 4.
**Symptom:** `MutationResult.reason` reported `"B_i=X <= tau=Y"` even when
`X > Y` (during the K-sustain climb).
**Cause:** the reason string was hardcoded for both "below threshold" and
"above threshold but consecutive < K" cases.
**Fix:** distinguish the two — below-threshold shows `<= tau`; sustaining shows
`> tau, sustaining n/3`.
**Status:** FIXED on `dev`.

---

## 2. Implemented (2026-06-01 session, branch `dev`)

| # | Idea | What shipped |
|---|---|---|
| 1 | **BIR pattern generalization** | `rails/bir.py`: `BoundedIsolatedRepair` ABC encoding the 4-property contract (isolated context, bounded cost, confidence gate, fail-equal-to-baseline) + `RepairContext`/`RepairOutcome`. ToolRepairRail is the canonical instance. |
| 2 | **UNKNOWN exception tier** | `_classify` is now 3-way; UNKNOWN failures attempt repair at a stricter gate (`unknown_confidence_threshold=0.90` vs 0.75). |
| 3 | **Semantic preservation gate** | Optional `semantic_check_enabled` flag; a 2nd LLM call verifies the repair preserves intent. Fails open. Off by default. |
| 4 | **Context-aware repair** | Recent successful calls per (agent, tool) are fed into the repair prompt as few-shot examples (`context_examples_max=5`). |
| 5 | **Role-entropy pluggable** | `RoleEntropyStrategy` callable injectable into `AgentTelemetry`; default `shannon_role_entropy`. |
| 6 | **MemoryGuardRail extensibility** | `PLClassifier` ABC + `RegexPLClassifier` default; injectable via `MemoryGuardRail(classifier=...)`. Layered with config-driven patterns. |
| 7 | **Config-inheritance cleanup** | `BottleneckIndex` constructor defaults `warmup_tasks`/`trigger_k`/`tau_pct` from config (was hardcoded `warmup_tasks=50`, conflicting with config's 20). |
| 8 | **Warmup-representativeness check** | Warns when warmup B_i variance is suspiciously low (CV < 0.05) → τ unreliable, will over-trigger. |
| 9 | **Single-signal ablation trace** | `eval/bi_single_signal_ablation.py`: drives each signal in isolation, reports B_i, Δ-over-baseline, ×τ. Confirms all 6 signals load-bearing post-fix. |
| 10 | **Windowed-signal → config** | Telemetry averaging window is now `TELEMETRY_WINDOW_SIZE` config (was hardcoded maxlen=100). Documents the time-averaging behaviour. |
| 11 | **FP-rate gap** | `TestFalsePositiveRate`: normal load does not trigger; a single transient spike does not trigger (K=3 sustain rejects it). |

Test count: 55 → 66.

---

## 3. Backlog (prioritised, not yet done)

### High leverage (v2-paper material)

**B1. Learned BI signal weights.** Weights `(0.20,0.15,0.20,0.20,0.15,0.10)` are
hand-tuned and currently co-equal for the top three. The ablation (idea #9)
shows each weight = that signal's max marginal contribution, so learning the
weights = learning relative signal importance. Bayesian-optimise over the
conditions × workloads grid; leave-one-workload-out CV. ~1-2 days.
*Note: now that all 6 signals actually contribute (BUG-1 fix), this experiment
is finally meaningful — before the fix, optimising ε and ζ would have done
nothing.*

**B2. Bayesian K-sustain.** Replace fixed K=3 with a posterior threshold
(P[true overload | run] > 0.95) under a 2-state HMM. Adapts to per-workload
noise. ~3 days.

**B3. Per-tool repair confidence thresholds.** Mine event logs for
(tool, confidence, outcome); set per-tool gates. `search_web` can tolerate 0.6;
`delete_file` should demand 0.95. ~half day on a log dump.

**B4. Repair LRU cache.** Cache `(tool, arg_hash, error_sig) → corrected_args`.
~30-50% of HARD failures within a session are recurrent. ~1-2 hrs.

### Medium leverage (backlog)

**B5. Recursive factorisation.** Children that themselves overload cannot be
re-split. Extend CoordinatorWrapper depth tracking + I1/I2 proofs to the tree
case. ~3-5 days (proofs are the bulk).

**B6. Two-stage factoriser.** Split the monolithic "roles + tools" LLM call
into two smaller calls. Lower hallucination, easier debug. ~1 day.

**B7. Rolling-window τ re-calibration.** τ is frozen at warmup; drifts stale.
Re-calibrate every ~200 ticks with hysteresis. ~half day. (Pairs naturally with
idea #8, the warmup-representativeness warning.)

**B8. Variance-aware validation window.** Replace fixed W=5 with "shadow until
the score-difference CI is narrow enough" (Welch's t, max W=15). ~1 day.

**B9. Learned PL classifier.** A `PLClassifier` subclass (idea #6 made this
pluggable) using a small fine-tuned model. Raises recall on obfuscated/novel
inputs from ~80% to ~95%. ~3-4 days (corpus is the bottleneck).

**B10. Per-PL redaction strategies.** Type-preserving redaction
(`[REDACTED:API_KEY]`) so the LLM can still reason structurally. ~half day.

### Cross-cutting / small

**B11. Schema-in-prompt for repair.** Put the schema in the repair prompt so the
LLM produces conformant args upfront, instead of post-hoc reject. ~1-2 hrs.

**B12. Cooldown reset on success.** Verify (and fix if needed) that a successful
mutation resets the rollback cooldown to base. ~1 hr.

**B13. Weighted commit criterion.** Make the time-vs-exposure tiebreaker a
configurable weight. ~2 hrs.

**B14. jsonschema-missing behaviour.** When `jsonschema` isn't installed, the
repair rail currently fails CLOSED (rejects the repair) and logs a warning.
This silently changes behaviour based on an optional dep. Decide: fail-open
(apply on confidence alone) or make jsonschema a hard dep. ~1 hr.
*(Found 2026-06-01 while rebuilding the sandbox — a repair test failed only
because jsonschema was absent.)*

### HEADLINE MLSys EXPERIMENT — W5: a workload where split quality matters

**Why:** Three independent results (A1≈A2, A5≈A2, A5 can be < A1) show that on
W2 — a linearly-decomposable pipeline — split quality is irrelevant: any 2-way
partition works, so neither the factoriser nor Monte Carlo selection beats
random. To show split quality CAN matter (and that ATM's selection machinery
earns its cost), build a workload with genuine tool interdependencies where a
bad split FAILS the task.

**Integrity guardrails (do NOT skip):**
- Motivate the dependencies from a real agent task, not from what the factoriser
  happens to produce. Realistic, not gerrymandered.
- Pre-register the hypothesis: "split quality matters when tool-dependency
  density is high." Report the result either way — including if factoriser still
  ties random.
- Keep W2 in the paper. The honest claim is the SCOPING one: split quality is
  irrelevant on linearly-decomposable workloads and matters only under tool
  interdependence. Stronger and more defensible than "we always win."

**Concrete W5 design (starting point):**
- Tools: fetch_a, fetch_b, validate, transform, join, write_db, rollback, notify
- Dependencies: transform consumes validate's output; join needs both fetches;
  rollback MUST co-locate with write_db (transactional safety); notify fires only
  on write_db success.
- Expectation: a random split breaks >=1 dependency most of the time -> low A1;
  a dependency-aware split -> high A2/A5; the ablation finally separates.

**B18. Tool dependency graph — explicit constraints for the factoriser.**
Currently the factoriser relies on LLM intuition from tool names to group
related tools. An explicit `ToolDependencyGraph` declares hard constraints:
- `requires`: tool B consumes tool A's output (data-flow dependency)
- `co_locate`: tools X and Y must be on the same agent (transactional safety)
- `after`: ordering constraint (Y runs only after X succeeds)

The dependency graph feeds into: (a) the factoriser's prompt (as hard
constraints the proposed split must respect), (b) the I1 gate (reject proposals
that violate co-location or data-flow), (c) the MC selector's candidate
generator (only generate dependency-respecting candidates). This is the
ANALYTICAL complement to the MC selector's EMPIRICAL approach — together they
form a layered defense: constraints prevent obviously bad splits, LLM proposes
among the valid ones, MC selection tests and picks the best.

Data structure sketch:
```python
tool_dependencies = {
    "transform": {"requires": ["validate"]},
    "join":      {"requires": ["fetch_a", "fetch_b"]},
    "rollback":  {"co_locate": ["write_db"]},
    "notify":    {"after": ["write_db"]},
}
```
Location: `safety/tool_dependency_graph.py`. ~1 day to implement + wire into
factoriser prompt + I1 check. Gates the W5 experiment (above).

**Selection-noise fixes that GATE this experiment** (else W=5 is too noisy even here):
- B8 variance-aware shadow window: shadow until top-2 CI is narrow (cap ~15).
  At W=5 the selector could not resolve a ~13pp difference — it was noise on W2.
- Tie-break bias: MonteCarloTopologySelector.select() returns the FIRST argmax,
  and the factoriser candidate is added first, so ties ALWAYS go to the factoriser
  — silently making A5 == A2. Break ties by diversity or randomly.

### v3+ (research-scale)

**B15. Mutation rollback after commit** — keep the old topology, periodically
compare, revert if the swap regressed in production.

**B16. Federation-aware ATM** — co-overload detection across sibling agents.

**B17. ATM Gym** — RL policy that emits factorisation proposals end-to-end from
telemetry. Separate project.

---

## How to use this file

Add bugs to Section 1, completed work to Section 2, new ideas to Section 3.
A maintainer should be able to read this once and have a prioritised research
backlog plus an honest record of what changed and why.
