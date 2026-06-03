# Speaker Notes — ATM Showcast Recording

> Total time: ~3–4 minutes. Run `python -m jiuwen_atm.demo.atm_showcase` before
> you start recording so the openjiuwen startup logs are cached and the demo
> runs faster on camera.

---

## OPENING (before running the command) — ~20 seconds

**[Show the terminal, cursor ready]**

> "This is a live demonstration of Autonomous Topology Mutation — ATM — a system
> that monitors a running AI agent, detects when it's overloaded, and
> autonomously proposes how to split it into a team of specialized children.
>
> Everything you're about to see runs on the real production code — the same
> rails that plug into JiuwenSwarm through the standard extension system, with
> no fork required. Let me run it."

**[Type and enter:]** `python -m jiuwen_atm.demo.atm_showcase`

**[Wait for the startup logs to scroll, then the banner appears]**

---

## PHASE 1 — Warmup + tau calibration — ~30 seconds

**[The output shows: "12 healthy ticks complete. tau = 0.0250"]**

> "Phase one is warmup. The system watches the agent under normal, healthy load
> and learns its own baseline — what we call tau. Here tau calibrated to 0.025.
>
> The key insight: tau is per-agent, not a global constant. A busy code agent
> gets a higher baseline than a quiet research agent. That's what makes the
> trigger adaptive — it fires relative to THIS agent's normal, not a
> one-size-fits-all threshold."

---

## PHASE 2 — Memory privacy redaction — ~25 seconds

**[The output shows the raw span with API key + email, then the redacted version]**

> "Before anything reaches the model, MemoryGuardRail scans every memory span
> for high-privacy content. Here it catches a live API key and redacts it with
> a typed marker — the model never sees the credential.
>
> This is a regex classifier, no LLM call — so it's cheap and runs on every
> single step. In our benchmark, this drove privacy-level-three exposure from
> 2.0 events per task down to zero."

---

## PHASE 3 — Bottleneck Index climbing (THE CENTERPIECE) — ~60 seconds

**[The table appears with B_i climbing: 0.1077 → 0.2903, ×tau rising 4.3× → 11.6×]**

> "Now the agent overloads. It's juggling six different tool types — search,
> scrape, summarize, run code, write file, analyze — and hitting failures on
> half of them. Queue depth and cross-agent wait are rising too.
>
> Watch the Bottleneck Index column — B_i — climbing from 0.11 to 0.29. That's
> 4× over baseline, then 6×, then 9×."

**[Point at the ×tau column as it climbs]**

> "The system aggregates six independent signals into this single index —
> role entropy, which measures how many different kinds of work the agent is
> juggling; tool error rate; retry loops; context thrash; queue depth; and
> cross-agent wait time.
>
> Worth noting — we found and fixed a real operator-precedence bug where two
> of these six signals were being silently dropped. The index now genuinely
> uses all six, with regression tests locking that in."

**[Point at the sustain counter: 1 → 2 → 3]**

> "We don't react to a single spike — that would cause false triggers. The
> sustain counter tracks consecutive overloaded ticks. Only after K equals 3
> sustained ticks does the trigger fire."

**[Point at the ◀ TRIGGER line at sustain=3]**

> "There it goes. Sustained overload confirmed."

---

## PHASE 4 — Monte Carlo topology selection — ~45 seconds

**[The decision block appears with the selected split]**

> "On trigger, the system doesn't trust a single split proposal. It generates
> a diverse pool of candidate topologies — here with pool diversity 1.0, meaning
> the candidates are genuinely different — shadow-evaluates each, and commits
> the empirical winner.
>
> Best-of-K selection is provably at least as good as any single candidate.
> We tested this property over 200 random draws — single-shot never beat
> best-of-K."

**[Point at the selected split: role → tools mapping]**

> "The result is a concrete role-to-tools mapping. In production, this gets
> handed to the TeamManager to build a coordinator plus specialized children —
> each child inherits only the tools it needs, satisfying capability
> monotonicity."

**[Point at "structural heuristic (no model registered)"]**

> "In this standalone demo, scoring uses a structural heuristic. In the live
> JiuwenSwarm integration, the model bridge connects to the real LLM for
> shadow evaluation — same code, real model."

---

## CLOSING — the honest result — ~30 seconds

> "Our benchmark on 720 task-runs shows the main effect clearly:
> splitting an overloaded monolith lifts code-task success from 10% to about
> 55% — that's a 40-plus percentage-point gain at p less than one in a million.
> Privacy exposure drops to zero.
>
> We're honest about what the data says on split quality: on linearly
> decomposable tasks, which split you pick doesn't matter — random ties the
> factoriser. The Monte Carlo selection earns its cost on workloads with real
> tool interdependencies — that's the scoping result, and it's the right
> foundation for production.
>
> The entire system integrates as three rails through JiuwenSwarm's supported
> extension mechanism — no fork. Install, enable, restart. That's ATM."

**[Hold for 2 seconds on the trace-written line, then stop recording]**

---

## IF SOMEONE ASKS (Q&A talking points)

**"Why not just use a fixed threshold instead of per-agent tau?"**
> Because a code agent's normal B_i differs from a research agent's. A fixed
> threshold either over-triggers calm agents or under-triggers busy ones.
> Per-agent calibration is what makes it adaptive.

**"What are the three safety invariants?"**
> I1 — capability monotonicity: children can never have tools the parent didn't.
> I2 — state-routing completeness: every memory atom must be routed, none dropped.
> I3 — shadow-before-live: no swap without a validation window where the user
> only sees the incumbent. A bad candidate never touches live traffic.

**"What about the overhead?"**
> The monitoring rail adds microseconds per step (B_i is a weighted sum, no LLM).
> Monte Carlo selection costs K × W shadow LLM calls — but mutations only fire
> on sustained overload, which is rare. Amortized cost is negligible.

**"What's next?"**
> The live commit step — turning the selected split into a running TeamAgent via
> TeamManager.create_team. Plus a harder benchmark with tool interdependencies
> where split quality actually differentiates — that's the MLSys version.
