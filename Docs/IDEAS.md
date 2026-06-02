# IDEAS.md — ATM future work

> Captured during PyCharm debug walk-through, 2026-06-01.
> Each idea has a hypothesis, an experiment to validate it, and an effort estimate.
> Ordered roughly by impact × ease (top = high impact, low effort).
> See also: `SELF_METHODS_SURVEY.md` for related-work positioning.

---

## High leverage (likely to make it into a v2 paper)

### 1. Learned BI signal weights
**Current.** Weights `(α=0.20, β=0.15, γ=0.20, δ=0.20, ε=0.15, ζ=0.10)` are hand-tuned.

**Hypothesis.** Per-workload-learned weights would lift the trigger F1 by 5-10pp,
because role-entropy mattered most on W2 (code), queue depth most on W1 (research),
and tool-error most on W4 (live-tool). Currently we average over all.

**Experiment.**
1. Treat the weights as 6 free parameters on `[0, 1]`, sum-to-1 constraint.
2. Bayesian optimisation over the four conditions × three workloads grid.
3. Compare F1 of (trigger fires within 5 ticks of true overload) for each weight vector.

**Effort.** 1-2 days. The eval harness in `eval/bi_signal_ablation.py` already
exercises the weights — just wrap it in BO.

**Risk.** Overfits to the synthesised workloads; doesn't generalise to W4 live-tool
without re-tuning. Mitigation: leave-one-workload-out CV.

---

### 2. Bayesian K-sustain
**Current.** Trigger fires after K=3 consecutive ticks of `B_i > τ`.

**Hypothesis.** A posterior-based decision rule (`P[true overload | observed run] > 0.95`)
would adapt K to per-workload noise level, reducing both false positives (low-noise
workloads, K could be 2) and false negatives (high-noise workloads, K may need 5).

**Experiment.** Compute the posterior under a two-state HMM (overloaded / nominal)
with the observed B_i sequences as emissions. Threshold the posterior at 0.95.

**Effort.** 1 day for the math, 1 day to integrate, 1 day to re-run benchmarks.

---

### 3. Per-tool repair confidence thresholds
**Current.** `REPAIR_CONFIDENCE_THRESHOLD = 0.75` is a single global gate.

**Hypothesis.** Risk-of-mistake varies enormously by tool. `search_web` tolerates
imperfect args; `delete_file` does not. Per-tool calibrated thresholds would
both increase repair acceptance on safe tools and reduce dangerous applies on
destructive ones.

**Experiment.**
1. Mine event logs for (tool, repair_confidence, outcome) tuples.
2. Per tool, plot success-rate-given-confidence curve.
3. Pick per-tool thresholds at the inflection point.

**Effort.** Half a day on a saved log dump. Could ship per-tool thresholds as
another section of `config/defaults.json`.

---

### 4. Repair LRU cache
**Current.** Every HARD failure spawns a fresh LLM call, even for repeats.

**Hypothesis.** ~30-50% of HARD failures within one session are recurrent (same
agent retries the same broken `list_files(path="/usr/local")`, same fix).

**Experiment.**
1. Add an in-memory LRU cache keyed on `(tool_name, hash(args), error_signature)`.
2. Cache size 128 by default.
3. Measure cache hit rate on 720-task benchmark.

**Effort.** 1-2 hrs.

**Risk.** Stale entries if the underlying tool behavior changes. Mitigation:
TTL of 30 min, or cache-bust on context change.

---

## Medium leverage (handoff backlog)

### 5. Recursive factorisation
**Current.** ATM only does single-level splits. A child agent becoming overloaded
later cannot itself be factorised.

**Hypothesis.** Long-running agents on complex workflows will hit second-level
overload — the W2 code-fix split into Research + Code may eventually want Code
to split into Read + Test + Patch. Without recursive support, we either over-split
upfront (losing the W1 advantage) or stay stuck.

**Experiment.** Extend `CoordinatorWrapper` to track depth. Extend the I1/I2
proofs to handle the tree case. Run a long-horizon benchmark.

**Effort.** 3-5 days. The formal proofs are the bulk; the code is straightforward.

---

### 6. Two-stage factoriser
**Current.** One LLM call asks for both roles AND tool assignment.

**Hypothesis.** Decoupling produces lower hallucination rate, easier-to-debug
failure modes, smaller prompts.

**Experiment.** Add a flag to use two-stage. A/B against monolithic on the
same task seeds.

**Effort.** 1 day.

---

### 7. Rolling-window tau re-calibration
**Current.** `τ` is set once at warmup tick 20 and never updated.

**Hypothesis.** Workload distribution drifts over the lifetime of an agent (day
vs night, weekday vs weekend). Stale tau causes either over- or under-triggering.

**Experiment.** Re-calibrate τ every 200 ticks from the trailing window.
Add hysteresis to prevent thrash.

**Effort.** Half a day. Risk: thrashy mutation cadence.

---

### 8. Variance-aware validation window
**Current.** Shadow window is fixed at W=5.

**Hypothesis.** On obvious cases, W=2 would suffice (saving 60% of shadow LLM
cost). On marginal cases, W=10 is needed to commit confidently.

**Experiment.** Compute Welch's t-statistic on the (S1.success - S0.success)
running sample. Continue shadow until p < 0.1 or max W=15.

**Effort.** 1 day.

---

### 9. Learned PL classifier
**Current.** Regex-based PL labelling. Brittle to obfuscation, novel TLDs,
character substitutions.

**Hypothesis.** A small transformer head (e.g. sentence-transformers
mini-LM + 5-class linear head) would raise recall on adversarial inputs from
~80% to ~95%.

**Experiment.** Curate a labelled corpus (PL0..PL4 across ~5k spans). Fine-tune.
Eval on adversarial inputs.

**Effort.** 3-4 days including corpus curation. Risk: corpus is the bottleneck.

---

### 10. Per-PL redaction strategies
**Current.** All flagged content replaced with `[REDACTED]`.

**Hypothesis.** Type-preserving redaction (`[REDACTED:API_KEY]`, `[REDACTED:EMAIL]`)
lets the LLM still reason structurally about what was there, raising downstream
task success on the PL3-touched W3 subset.

**Experiment.** A/B the two redaction strategies on W3 with N=30.

**Effort.** Half a day.

---

## Cross-cutting / infrastructure

### 11. Schema-in-prompt for repair
**Current.** Repair generates args, then we post-validate against the schema.
Bad proposals waste an LLM call.

**Hypothesis.** Putting the schema directly into the repair prompt + asking
the LLM for schema-conformant output upfront reduces wasted calls.

**Effort.** 1-2 hrs.

---

### 12. Cooldown reset on success
**Current.** Cooldown doubles per rollback (5, 10, 20, 40, 80, 160 ticks).
After a successful mutation, does it reset to base? (Check this — possibly
already correct.)

**Effort.** 1 hr to verify + fix if needed.

---

### 13. Weighted commit criterion
**Current.** `S1.success >= S0.success AND (S1.time < S0.time OR S1.exposure < S0.exposure)`.
Time and exposure treated as equal-priority tiebreakers.

**Hypothesis.** Some deployments prioritise safety (high exposure weight),
others prioritise latency. Make it configurable in `config/defaults.json`.

**Effort.** 2 hrs.

---

## Things the system doesn't do at all (future v3+)

### 14. Mutation rollback after commit
Currently a committed swap is permanent until the next mutation event triggers.
A "revert this swap" path would require keeping the old topology in memory
plus periodic comparison against the active one.

### 15. Cross-agent / federation-aware ATM
If a multi-agent system has parallel sibling agents, none of them currently
share BI snapshots. A federated trigger could fire when multiple agents
are co-overloaded for related reasons.

### 16. ATM Gym
Train an RL policy that emits factorisation proposals end-to-end given
telemetry input. Bigger paper, separate project (the "Aethelgard Gym"
concept noted in earlier sessions).

---

## How to use this file

When you find something during debug, add it here in the same format. The
goal is that whoever takes over the project can read this file once and
have a prioritised research backlog for v2.
