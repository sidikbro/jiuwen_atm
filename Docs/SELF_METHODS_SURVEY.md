# Self-Healing, Self-Improving, and Self-Evolving Agent Systems
## A Comparative Survey for the JiuwenSwarm ATM Paper

This document surveys existing methods for agent self-modification, organized
by *what* the system changes about itself, and positions our method
(jiuwen-atm Features A, B, C) within this landscape.

---

## Taxonomy

The literature uses "self-improving" loosely. We separate three categories
based on **what gets modified** and **when**.

| Category | What changes | When | Persistence |
|---|---|---|---|
| **Self-healing** | The current execution path | During one task | Ephemeral — discarded after the task |
| **Self-improving** | Agent behaviour or knowledge | Across tasks/sessions | Persistent (skills, memory, prompts) |
| **Self-evolving** | The agent's structure or code | Across deployments | Persistent (config files, code, team graph) |

These categories matter because they have different safety implications.
Healing must be fast and bounded. Improving must avoid feedback loops.
Evolving must preserve invariants — and is the hardest to validate.

---

## Category A — Self-Healing (per-execution recovery)

### What's out there

**Reflexion** (Shinn et al., NeurIPS 2023). After a task attempt fails, the
agent generates verbal self-reflection ("what went wrong"), stores it, and
uses it on the next attempt. The reflection is natural language, written to
memory. Healing happens *between* attempts, not within one. Improves task
success by 10–20% on HumanEval and AlfWorld.

**Self-Refine** (Madaan et al., NeurIPS 2023). Single agent iteratively
refines its own output: generate → critique → revise. Same LLM plays all
roles. Works for code, dialogue, and reasoning. The refinement is on the
*output*, not the execution path. Convergence is not guaranteed and can
degrade with too many iterations.

**CRITIC** (Gou et al., ICLR 2024). Tool-augmented self-correction. Agent
produces an output, then queries external tools (search, code execution) to
verify factual claims, then revises if discrepancies found. Different from
Reflexion in that the critique comes from tools, not from the same LLM.

**Self-Healing Router** (Bholani, arXiv:2603.01548, Feb 2026). A
graph-based orchestration architecture that treats most control-flow
decisions as routing rather than reasoning. When a tool fails mid-execution,
its graph edges are reweighted to infinity and Dijkstra's algorithm
recomputes the path — recovery happens *without* invoking the LLM. Trades
generality for cost.

**Constitutional AI** (Bai et al., Anthropic 2022). RLHF replaced with
RLAIF — the model critiques itself against a written constitution, then is
fine-tuned on its own corrections. This is offline self-healing baked into
training, not runtime.

### Limitations of existing healing methods

1. **Reflection-based methods pollute context.** The full traceback or
   error message ends up in the agent's working memory, biasing future
   reasoning toward error-handling rather than the original task.

2. **Tool-routing methods (Self-Healing Router) require pre-defined
   alternative tools.** If no alternative exists for a failed tool, the
   system has nothing to route to.

3. **Self-Refine can over-correct.** Studies show >3 iterations sometimes
   degrade quality.

4. **All of these heal at the output or task level, not the argument level.**
   A tool call that fails with `ValidationError: expected str got int` is
   not the same problem as a wrong final answer — but most methods treat
   them identically.

### Our Feature A — Tool-Call Diagnostic Repair Rail

**Position**: argument-level repair, isolated from worker context, bounded.

- A `DeepAgentRail` that intercepts `before_tool_call` when an exception
  is set on the context.
- Classifies the failure as SOFT (network/timeout → standard retry path)
  or HARD (schema violation → repair).
- For HARD failures: one bounded LLM call (≤512 tokens) to an isolated
  repair agent that sees only the tool schema and failed args.
- Confidence threshold (0.75) and JSON schema validation gate the result.
- Repaired args replace the original in `ctx.tool_inputs`; the worker
  never sees the traceback.

**What this adds**: clean context preservation. Existing methods all
eventually contaminate the agent's reasoning state with error context.
Feature A is the only one that keeps the worker's context length
non-increasing across a repair.

---

## Category B — Self-Improving (skills, prompts, memory)

This is the most crowded category. Most agent frameworks claim to be
self-improving, but they mean different things.

### Skill-level evolution

**OpenClaw / Molty** (Steinberger, 2026). Long-running Node.js agent
runtime, 68k GitHub stars. The agent autonomously writes SKILL.md files
when it solves a hard problem — natural-language skill documents with
YAML frontmatter that other instances can install via
`openclaw install --badge-level gold`. Static files, no compilation step.
The "improvement" is the agent writing better skills over time.

**Hermes Agent** (Nous Research, Feb 2026). Self-improving learning loop:
after completing complex tasks, the agent automatically creates reusable
skill documents, refines them during subsequent use, and builds a
deepening model of the user. Uses **GEPA** (Genetic Evolution of Prompts
and Agents) for prompt optimization. 140k GitHub stars in three months.
Like OpenClaw, the skills are text artifacts, not executable code.

**JiuwenSwarm SkillSelfEvolution** (openJiuwen 2025). The most structured
of the three: `SignalDetector` (rule-based, no LLM) watches for execution
failures and user correction phrases → `SkillEvolutionManager` calls an
LLM to generate evolution suggestions → writes to `evolutions.json` →
optional `.solidify()` merges into `SKILL.md`. Distinguishing feature:
**signals are detected without an LLM call**, making the trigger cheap.

### Configuration-level evolution

**Auto-Harness Expert Optimization** (openJiuwen agent-core, 2026). Goes
beyond skills to optimize the entire Expert Harness extension:
prompts, skills, tools, MCP plugins, rails, context assets, personas,
stop-conditions. Closed-loop pipeline: **assess → plan → implement →
verify → activate**. Each task runs in an isolated git worktree.
Two-phase fix loop (CI fix + evaluator review). Experience flywheel
writes outcomes to a JSONL store with keyword + recency scoring.
Hot-loads the new extension into the running agent.

### Programmatic optimization

**DSPy** (Khattab et al., Stanford, 2023). Treats LLM programs as
compositional pipelines that can be "compiled" — finding optimal prompts
and demonstrations through automated search over labeled examples. Not
runtime self-improvement; offline optimization of a fixed program.

### Memory-level improvement

**Hermes 3-level memory**: session memory, project memory, and long-term
preferences. Persistence across sessions. The user's pattern of corrections
implicitly improves retrieval.

**MEMTIER** (anonymous EMNLP 2026 submission, running on the same
deployment as our work). Tiered episodic memory with two-stage retrieval:
Stage 1 BM25 on semantic facts to find relevant sessions, Stage 2
five-signal scoring (BM25 0.35, time decay 0.25, cognitive weight 0.25,
tier boost 0.15) within those sessions. Attribution loop: tool outcomes
update cognitive weights of retrieved entries. Key finding: weight
invariance — BM25 dominates the bounded signals by 5–10×, so weight
tuning is ineffective. The path forward is dense retrieval, not better
weighting.

**Anthropic Constitutional AI memory**, **OpenAI Memory** (GPT plugins).
General-purpose persistent memory features.

### Our Feature C (partial overlap)

Feature C doesn't compete directly with this category — it's about
structural change, not skill or prompt refinement. But the **mutation
contract** that ATM produces is a form of self-improvement artifact: a
machine-checkable record of how the team should be structured for a
given workload pattern. Stored in `topology_profiles/`, it accumulates
over time and serves a similar role to skills/prompts in the existing
systems.

### Where Auto-Harness Expert Optimization stops, our Feature C begins

Auto-Harness optimizes one agent's configuration (`coding_expert/`,
`marketing_expert/`, etc.). It does not change *how many agents there
are* or *how they coordinate*. Our Feature C does exactly that — it
restructures the agent team at runtime. The two methods are complementary:
Auto-Harness tunes each agent's Expert Harness; ATM decides whether the
team should split that agent into specialised children.

---

## Category C — Self-Evolving (structural changes to the system)

### Auto-Harness Meta Optimization (openJiuwen)

The most ambitious existing self-evolution system in the open-source
agent ecosystem. Optimizes the **Meta Harness base code**, not just
configuration. Pipeline: **assess → plan → implement → verify → commit
→ publish_pr → learnings**. Submits a real PR to the upstream repository
for human review before merging. Includes industry research (competitor
gap analysis), scheduled tasks (auto-runs every 48 hours), and budget
control (`SessionBudgetController`: $10 cost ceiling, 3600s wall-clock,
80% warning threshold).

This is the highest-fidelity self-evolution we have seen in production.
But it operates at the level of static codebase optimization, not
runtime team structure.

### MetaGPT / AutoGen

**MetaGPT** (Hong et al., 2023). Role-based multi-agent framework where
roles (Product Manager, Engineer, etc.) are defined statically at
startup. Has internal SOP (Standard Operating Procedures) that guide
agent interactions. No runtime restructuring — the team is fixed at
config time.

**AutoGen** (Wu et al., Microsoft 2023). Multi-agent conversation
framework. Supports nested chats and group chats. Roles and connections
are defined in code. Same limitation as MetaGPT: team structure is
authored, not discovered.

**CrewAI** (Moura, 2024). Similar to MetaGPT — explicit Crew/Agent/Task
hierarchy. No runtime restructuring.

### Auto-Improving LLM systems

**DSPy compilation** comes closest to structural self-improvement, but
operates offline on a fixed program structure.

**Reflexion + memory accumulation** is sometimes called "self-evolving"
but doesn't change the agent's structure — only its policy.

### Our Feature C — Autonomous Topology Mutation (ATM)

**Position**: detect runtime agent overload, restructure the team during
execution, validate before committing.

| Phase | What happens |
|---|---|
| 1 | Bottleneck Index computes per-agent overload score using six signals, including the novel **role entropy** (H_i) |
| 2 | Factoriser (one LLM call) proposes 2–4 specialised sub-roles. Python asserts Invariant I1 (children's tools ⊆ parent's tools) |
| 3 | State distillation: parent context is decomposed into typed atoms, routed to shared/per-role/quarantine. Invariant I2: every atom has exactly one destination |
| 4 | Shadow-mode validation runs the proposed topology on a cached input. Invariant I3: no live mutation without shadow_completed=True |
| 5 | Coordinator wrapper: parent is demoted to routing node, keeps its agent_id and A2A address (backward-compatible hot-swap). Validation window over W=5 tasks. Commit or rollback with exponential cooldown |

**What this adds**:
1. The only system (to our knowledge) that restructures a multi-agent team
   at runtime based on observed overload.
2. The role entropy signal H_i identifies overloaded agents *before*
   error rates rise (an early-warning signal that simple error-based
   triggers miss).
3. The combination of I1 (capability monotonicity) + I2 (quarantine
   completeness) + I3 (shadow-before-live) is a formal safety property
   set that no other system imposes.

---

## Category D — Privacy/Safety Adjuncts (Feature B context)

### What's out there

**NeMo Guardrails** (NVIDIA, 2023). Configurable policy-driven guardrails
applied to LLM I/O. Patterns (Colang) define allowed/blocked content
flows. Operates at the prompt/response boundary.

**LangChain content moderation**. Prompt-level filtering via classifier
calls or regex policies.

**OpenAI Moderation API**. External classifier service for filtering
unsafe content from prompts/responses.

**OpenClaw badge system** (registry-level trust). Skills receive Gold,
Verified, or Community badges based on test coverage and maintenance.
The runtime can filter by badge level: `openclaw install --badge-level
gold`. Trust enforcement is at install time, not retrieval time.

**Hermes Agent secure-by-default**: tool execution sandboxed, credentials
isolated, no automatic skill installation from untrusted sources.

### Limitations

1. Most systems operate at the **prompt** level (the whole concatenated
   string), not the **span** level (individual memory chunks).
2. PII detection is typically binary (sensitive / not) rather than
   graduated (PL 0 to 4).
3. Trust is per-skill or per-tool, not per-endpoint. A cloud_public
   endpoint and a local endpoint receive the same content.

### Our Feature B — Role-Conditioned Memory Guard Rail

**Position**: PL-classified, retrieval-time, per-span, per-endpoint.

- Sits as `before_model_call` Rail inside DeepAgent.
- Each memory span is classified PL 0–4 by regex patterns (no LLM call —
  fast).
- Each endpoint has a trust level (cloud_public, cloud_trusted, local)
  that defines `max_pl`.
- Spans with PL > max_pl are replaced with typed placeholders
  (`[REDACTED:credential pl=4 hint='access credential']`) before the
  prompt is sent. The agent sees a structured indication that
  *something* was redacted, but not the content.
- All redactions logged for audit (content is never logged).

**What this adds**: the only system we have seen that combines (a)
graduated PL classification, (b) per-endpoint trust enforcement, (c)
retrieval-time guard inside the memory pipeline. Sits cleanly inside
the existing MemoryRail in openjiuwen — no replacement, no fork.

---

## Comparison Matrix

The table below maps each system to the categories above. ✓ means the
system implements this category. ◯ means it has partial support.

| System | A: Heal | B: Privacy | C-skill | C-config | C-struct | Notes |
|---|:---:|:---:|:---:|:---:|:---:|---|
| Reflexion | ✓ | — | ◯ | — | — | Verbal self-reflection between attempts |
| Self-Refine | ✓ | — | — | — | — | Single agent iterative refinement |
| CRITIC | ✓ | — | — | — | — | Tool-augmented verification |
| Self-Healing Router | ✓ | — | — | — | — | Graph-based, no LLM for routing |
| Constitutional AI | ✓ | ◯ | — | — | — | Offline RLAIF training |
| **OpenClaw** | — | ◯ | ✓ | — | — | SKILL.md files, badge-based trust |
| **Hermes Agent** | — | ◯ | ✓ | — | — | GEPA prompt evolution, persistent memory |
| **JiuwenSwarm SkillSelfEvolution** | — | — | ✓ | — | — | Rule-based SignalDetector → LLM evolution |
| **Auto-Harness Expert (openJiuwen)** | — | — | ✓ | ✓ | — | Full Expert Harness config optimization |
| **Auto-Harness Meta (openJiuwen)** | — | — | — | — | ✓ | Codebase-level optimization with PR submission |
| MetaGPT | — | — | — | — | ◯ | Static role-based teams |
| AutoGen | — | — | — | — | ◯ | Static multi-agent conversation |
| DSPy | — | — | — | ✓ | — | Offline program compilation |
| NeMo Guardrails | — | ✓ | — | — | — | Policy-driven I/O filtering |
| **MEMTIER** | — | — | ◯ | — | — | Episodic memory with attribution loop |
| **Our Feature A** | ✓ | — | — | — | — | Argument-level repair, isolated, bounded |
| **Our Feature B** | — | ✓ | — | — | — | PL-graduated, per-endpoint, span-level |
| **Our Feature C (ATM)** | — | — | — | — | ✓ | **Runtime team topology mutation** |

---

## The novelty claim — distilled

When we write the paper, the related work section needs to make three
specific positioning claims:

**Claim 1.** Feature A is the first agent self-healing method that
operates at the tool-call argument level with an isolated, bounded
repair agent that keeps the worker's context length non-increasing
across a repair. (Differentiator from Reflexion, Self-Refine, CRITIC,
Self-Healing Router.)

**Claim 2.** Feature B is the first memory-side privacy guard that
combines graduated PL classification (0–4), per-endpoint trust
enforcement, and span-level (not prompt-level) redaction inside the
existing memory pipeline. (Differentiator from NeMo Guardrails,
LangChain moderation, OpenAI Moderation API.)

**Claim 3 — the headline.** Feature C is the first runtime topology
mutation system for multi-agent LLM frameworks, with three formal
invariants (I1 capability monotonicity, I2 quarantine completeness, I3
shadow-before-live) and a novel role-entropy signal that identifies
overloaded agents before error rates rise. (Differentiator from
Auto-Harness, DSPy, MetaGPT, AutoGen, and all skill-evolution systems
that change behaviour but not structure.)

Claim 3 is where the paper lives. Claims 1 and 2 are supporting
infrastructure that make Claim 3 deployable.

---

## What the paper doesn't claim

To avoid reviewer pushback, the paper should be explicit about what we
*don't* do:

1. We don't optimize prompts. (Auto-Harness, Hermes GEPA, DSPy do that.)
2. We don't accumulate skills. (OpenClaw, Hermes do that.)
3. We don't modify codebases. (Auto-Harness Meta does that.)
4. We don't replace existing safety systems. We integrate with them.

What we do uniquely is restructure agent teams at runtime, with formal
safety properties.

---

## Recommended citations (for the related work section)

Beyond the systems above, these are the methodological papers most
likely to be cited by reviewers:

- Reflexion: Shinn et al., *Language Agents with Verbal Reinforcement
  Learning*, NeurIPS 2023.
- Self-Refine: Madaan et al., *Self-Refine: Iterative Refinement with
  Self-Feedback*, NeurIPS 2023.
- CRITIC: Gou et al., *CRITIC: Large Language Models Can Self-Correct
  with Tool-Interactive Critiquing*, ICLR 2024.
- AutoGen: Wu et al., *AutoGen: Enabling Next-Gen LLM Applications via
  Multi-Agent Conversation*, arXiv:2308.08155, 2023.
- MetaGPT: Hong et al., *MetaGPT: Meta Programming for a Multi-Agent
  Collaborative Framework*, arXiv:2308.00352, 2023.
- DSPy: Khattab et al., *DSPy: Compiling Declarative Language Model
  Calls into Self-Improving Pipelines*, arXiv:2310.03714, 2023.
- Constitutional AI: Bai et al., *Constitutional AI: Harmlessness from
  AI Feedback*, arXiv:2212.08073, Anthropic, 2022.
- NeMo Guardrails: Rebedea et al., *NeMo Guardrails: A Toolkit for
  Controllable and Safe LLM Applications*, arXiv:2310.10501, NVIDIA,
  2023.
- Self-Healing Router: Bholani, *Graph-Based Self-Healing Tool Routing
  for Cost-Efficient LLM Agents*, arXiv:2603.01548, 2026.
- Saltzer & Schroeder, *The Protection of Information in Computer
  Systems*, IEEE 63(9), 1975. (For the least-privilege framing of I1.)

For the systems-level survey (OpenClaw, Hermes, JiuwenSwarm, Auto-Harness),
citations are project URLs and the technical blog posts. These are not
peer-reviewed but are the de-facto documentation for these systems.
