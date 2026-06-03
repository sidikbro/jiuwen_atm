# SHOWCAST.md — recording the ATM demo

A 2–3 minute screencast that shows the full ATM decision pipeline running on the
real rails. Reproducible, no API key, no jiuwenswarm boot — so it records
cleanly every time.

## What to run

```
python -m jiuwen_atm.demo.atm_showcase
```

Records to terminal; writes `atm_showcast_trace.json` (the durable artifact).
Run it once before recording so the output is warm and you know the timing.

## The four beats (what to say over each phase)

**Phase 1 — Warmup / τ calibration.**
> "ATM watches an agent and learns *its own* healthy baseline. After a short
> warmup it freezes a threshold, tau — here 0.025. This is per-agent, not a
> global constant: a busy agent gets a higher tau, a calm one a lower one.
> That's what makes the trigger adaptive."

**Phase 2 — Memory privacy.**
> "Before anything reaches the model, MemoryGuardRail redacts high-privacy
> content. Here a live API key and an email are replaced with a typed redaction
> marker. No LLM call — pure classification — so it's cheap and runs on every
> step. In the benchmark this drove PL≥3 exposure from 2.0 to 0.0."

**Phase 3 — The Bottleneck Index climbing (the centerpiece).**
> "Now the agent overloads — juggling diverse tools, hitting failures, queue and
> cross-agent wait rising. The Bottleneck Index aggregates six signals into one
> number. Watch it climb past tau — 4×, 6×, 9× over baseline — while the sustain
> counter counts consecutive overloaded ticks. We don't react to a single spike:
> the trigger only fires after K=3 sustained ticks. There it goes."

(Point out the `◀ TRIGGER` line at sustain=3.)

> "Worth noting: B_i is a true six-signal index now — an operator-precedence bug
> had been silently dropping two of the six signals; that's fixed, with
> regression tests."

**Phase 4 — Monte Carlo topology selection + the decision.**
> "On trigger, ATM doesn't trust one proposal. It generates a diverse pool of
> candidate topologies, shadow-evaluates them, and commits the empirical winner —
> best-of-K is provably at least as good as any single candidate. It emits the
> chosen split as a {role: tools} mapping. In production that mapping is handed
> to the team manager to build a coordinator plus children — the commit step,
> which is the next milestone."

## The honest one-liner to close on

> "Our benchmark shows the big win is *decomposition itself* plus the safety
> guarantees — splitting an overloaded monolith lifts code-task success from 10%
> to ~55%. On linearly-decomposable tasks, *which* split you pick doesn't matter
> — so the Monte Carlo selection earns its cost only on workloads with real tool
> interdependencies. That's the scoping result, and it's honest."

This framing is your credibility: you're not overclaiming the factoriser; you're
showing exactly when ATM's machinery pays off.

## Optional upgrade (after the live-integration debug session)

Once the rails are wired into a running jiuwenswarm agent (INTEGRATION.md), the
same four beats can be recorded against the *live* system: the `[ATM] mutation
proposed ...` log line replaces Phase 4, and the trace comes from the live
`ATMMonitorRail` event log. The self-contained demo above is the reliable
fallback and the thing to record first.

## If you want a richer visual

The trace JSON (`atm_showcast_trace.json`) has every per-tick `atm_tick` event
(b_i, tau, consecutive, dominant signals) plus the `atm_mutation_proposed`
decision. It feeds directly into a chart (B_i vs tau over ticks) if you want a
plotted figure for slides — the data is all there.
