# ATM Architecture — how a mutation works

This document describes the full lifecycle of an Autonomous Topology Mutation
event, from telemetry collection through the safety-gated hot-swap. It is the
canonical reference for the `on_tick()` orchestration in
`jiuwen_atm/topology/atm_pipeline.py`.

## The mutation flow

```mermaid
flowchart TD
    Start([Agent serving user tasks]) --> Tick[Every tick:<br/>collect telemetry]
    Tick --> Compute["Compute B_i from 6 signals<br/>queue · thrash · tool-error<br/>role-entropy · retries · cross-agent wait"]

    Compute --> Warmup{Warmup<br/>complete?}
    Warmup -->|No| Record["Record B_i<br/>(calibrating τ = p95 of warmup)"]
    Record --> Tick

    Warmup -->|Yes| Threshold{B_i > τ ?}
    Threshold -->|No| Reset["consecutive = 0<br/>(agent healthy)"]
    Reset --> Tick

    Threshold -->|Yes| Sustain["consecutive += 1"]
    Sustain --> KCheck{consecutive<br/>≥ K = 3 ?}
    KCheck -->|"No (sustaining n/3)"| Tick

    KCheck -->|Yes| Factorise["**FACTORISE**<br/>LLM proposes child agents<br/>+ tool assignment + routing"]

    Factorise --> I1{"**I1**<br/>children tools<br/>⊆ parent tools?"}
    I1 -->|No| Abort1["ABORT<br/>I1 violated"]
    Abort1 --> Cooldown

    I1 -->|Yes| Distill["**DISTILL**<br/>route every memory atom<br/>to a child or to shared"]
    Distill --> I2{"**I2**<br/>every atom<br/>routed?"}
    I2 -->|No| Abort2["ABORT<br/>I2 violated"]
    Abort2 --> Cooldown

    I2 -->|Yes| Shadow["**SHADOW VALIDATION** (W = 5 tasks)<br/>incumbent serves the user (only its output returned)<br/>candidate runs in parallel — scored, never delivered"]

    Shadow --> Commit{"Commit criterion?<br/>cand.success ≥ inc.success<br/>AND (cand.time < inc.time<br/>OR cand.exposure < inc.exposure)"}
    Commit -->|No| Rollback["ROLLBACK<br/>discard candidate<br/>(never received live traffic)"]
    Rollback --> Cooldown["Exponential cooldown<br/>5 → 10 → 20 → 40 → 80 → 160 ticks"]
    Cooldown --> Tick

    Commit -->|Yes| Swap["**COMMIT** — I3 satisfied<br/>hot-swap: parent demoted to coordinator<br/>(keeps agent_id + A2A address)<br/>children registered, go live"]
    Swap --> Tick

    classDef gate fill:#fff3cd,stroke:#d39e00,stroke-width:2px,color:#000;
    classDef abort fill:#f8d7da,stroke:#c82333,stroke-width:2px,color:#000;
    classDef commit fill:#d4edda,stroke:#28a745,stroke-width:2px,color:#000;
    classDef phase fill:#d1ecf1,stroke:#17a2b8,stroke-width:2px,color:#000;

    class I1,I2,Threshold,KCheck,Commit,Warmup gate;
    class Abort1,Abort2,Rollback abort;
    class Swap commit;
    class Factorise,Distill,Shadow phase;
```

## Phase-by-phase

### 1. Monitor (every tick)
`telemetry.snapshot()` → `BottleneckIndex.compute()` produces a single scalar
`B_i` from six signals. The role-entropy term is the novel one: it rises when a
single agent juggles diverse action categories (read / reason / write / …),
which is the signature of an overloaded monolith.

Code: `monitoring/telemetry.py`, `monitoring/bottleneck_index.py`.

### 2. Calibrate τ (warmup only)
For the first `BI_WARMUP_TICKS` (default 20), the pipeline only records B_i and
does not trigger. At warmup completion, `τ` is frozen as the 95th percentile of
the warmup window. **τ is relative to the agent's own baseline** — there is no
global threshold. A calm agent gets a low τ; a busy one gets a high τ.

> ⚠ τ is only as good as the warmup being representative of real load. If
> warmup traffic is unusually calm, τ will be near-zero and the trigger will
> over-fire under normal production load. See `IDEAS.md` (warmup-representativeness check).

### 3. Trigger (K-sustain)
On each post-warmup tick, if `B_i > τ` the `consecutive` counter increments;
otherwise it resets to 0. The trigger fires only when `consecutive ≥ K`
(default 3). This rejects transient spikes — a single bad tick will not
restructure the team.

Code: `monitoring/bottleneck_index.py::report()`.

### 4. Factorise — gated by I1 (capability monotonicity)
The factoriser makes one LLM call proposing child agents, their tool
assignments, and a routing policy. The proposal must satisfy **I1: every
child's tool set is a subset of the parent's tool set.** A mutation can never
grant a capability the parent did not already have. Violation → abort, no swap.

Code: `topology/factorizer.py`, `safety/capability_policy.py`.

### 5. Distil — gated by I2 (state-routing completeness)
Memory atoms from the parent are routed to children (or to a shared scope).
**I2: every atom must be routed somewhere** — no memory is silently dropped.
Sensitive atoms (credentials, PII) are routed to a quarantine scope. Violation
→ abort.

Code: `topology/state_distiller.py`.

### 6. Shadow validate — I3 (shadow-before-live)
The candidate topology runs in parallel with the incumbent for `W` tasks
(default 5). **Crucially, the user receives only the incumbent's response
during this window.** The candidate produces its own output on the same input,
which is scored but never delivered. This bounds the downside of a bad mutation
to the LLM cost of `W` extra background invocations — zero user-visible
disruption.

Code: `topology/verifier.py`.

### 7. Commit or rollback
Commit requires the candidate to **tie-or-beat** the incumbent on success
**and** strictly improve on at least one of {time, exposure}. On commit, the
parent is demoted in place to a coordinator — it keeps its `agent_id` and A2A
address so upstream callers are unaffected — and the children go live. On
rollback, the candidate is discarded (it never touched live traffic) and an
exponential cooldown prevents thrash.

Code: `topology/coordinator_wrapper.py`, `topology/verifier.py`.

## The three invariants at a glance

| Invariant | Property | Gate location | Violation effect |
|---|---|---|---|
| **I1** | children tools ⊆ parent tools | after factorise | abort, cooldown |
| **I2** | every memory atom routed | after distil | abort, cooldown |
| **I3** | no live swap without W-task shadow pass | before commit | rollback, cooldown |

## Two intervention regimes

ATM's three rails share a hook interface but apply different safety regimes:

- **Online healing** (`ToolRepairRail`): localised, observed-now failures.
  Repairs a single tool call in the current task. Worst case = the call fails
  anyway, same as no rail. No shadow window needed.
- **Shadow-validated mutation** (`ATMPipeline`, this document): structural,
  observed-later failures. A bad mutation degrades many future tasks, so it
  must be shadow-validated before commit.

The choice is a function of intervention scope: *localised, observable-now
failures admit online healing; structural, observable-later failures require
shadow-validated mutation.*
