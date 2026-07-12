"""Reference-miss / permission-denied repair rail.

Handles the two failure tiers ToolRepairRail deliberately declines
(failure_taxonomy.py): a call that referenced a named resource (subagent,
tool, model, ...) that isn't registered right now, or a call refused by a
permission/policy boundary. Neither is an argument-shape problem, so neither
gets ToolRepairRail's "guess corrected args against a bare schema" treatment.

registry_miss: substitution is only ever chosen from a CLOSED, REAL candidate
list -- the subagent/tool names actually registered on the live agent right
now (base_compat.agent_subagent_names / agent_tool_names). The LLM is asked
to pick the closest match or say NONE; if it answers anything outside the
candidate set, that answer is rejected outright, never trusted. If no good
match exists, the rail does not force a substitution -- it escalates with a
structured, actionable message instead of the raw exception text.

permission_denied: never "repaired" by loosening the boundary. The only
response is a clearer diagnostic; substitution is never attempted for this
tier under any circumstance.

Integration point: register as on_tool_exception + before_tool_call (same
dual-hook pattern as ToolRepairRail, for live vs. test-stub compatibility).
"""
from __future__ import annotations
import logging
import re
from typing import Any

from pydantic import BaseModel, Field

from jiuwen_atm import config
from jiuwen_atm.rails.base_compat import (
    DeepAgentRail,
    tool_name, exception_type, exception_summary, exception_status_name,
    tool_args, agent_id, agent_subagent_names, agent_tool_names,
    set_corrected_args, request_retry,
)
from jiuwen_atm.rails.failure_taxonomy import classify
from jiuwen_atm.llm_client import LLMClient, LLMClientError
from jiuwen_atm.monitoring.event_log import EventLog, InMemoryEventLog
from jiuwen_atm.monitoring.repair_knowledge_store import (
    RepairKnowledgeStore, make_signature,
)

logger = logging.getLogger(__name__)

_HANDLED_TIERS = frozenset({"registry_miss", "permission_denied"})

# Best-effort extraction of the specific name the call referenced, straight
# from the framework's own error text (e.g. "Subagent spec not found:
# general-purpose", "agent tool not found, reason: xyz"). This is a heuristic
# -- if it can't find a name, substitution is skipped and the rail falls back
# to diagnostic-only escalation rather than guessing.
_NAME_AFTER = re.compile(
    r"(?:not found|not registered|not enabled|not available)\s*[:\-]?\s*['\"]?([\w][\w\-.]*)['\"]?",
    re.IGNORECASE,
)
_NAME_BEFORE = re.compile(
    r"['\"]?([\w][\w\-.]*)['\"]?\s+(?:is\s+)?(?:not found|not registered|not enabled|not available)",
    re.IGNORECASE,
)


def _extract_requested_reference(exc_summary: str, args: dict) -> str:
    for pattern in (_NAME_AFTER, _NAME_BEFORE):
        m = pattern.search(exc_summary or "")
        if m:
            return m.group(1)
    # Fall back to a string-valued arg that looks like an identifier rather
    # than free text (short, no spaces) -- best-effort only.
    for v in (args or {}).values():
        if isinstance(v, str) and v and " " not in v and len(v) <= 64:
            return v
    return ""


class _ReferenceMatchResponse(BaseModel):
    chosen: str = Field(description="One of the exact candidate strings, or the literal string NONE")
    confidence: float = Field(ge=0.0, le=1.0)
    explanation: str = Field(description="One sentence: why this candidate fits (or why none do)")


_MATCH_SYS = """You match a failed reference to the closest currently-available
alternative. Rules: answer ONLY with one of the exact candidate strings given,
or the literal string NONE if nothing fits. Never invent a name that is not in
the candidate list. Output ONLY JSON matching the schema."""

_MATCH_USER = """The caller referenced '{requested}', which is not currently
available for tool '{tool}'.
Currently available candidates: {candidates}
Task/args the caller was trying to accomplish: {context}
Which candidate (if any) serves the same intent?"""


class ReferenceRepairRail(DeepAgentRail):
    """Feature: grounded substitution + diagnostic escalation for
    registry-miss / permission-denied failures."""

    priority = 60

    def __init__(self, llm_client: LLMClient, event_log: EventLog | None = None,
                 knowledge_store: RepairKnowledgeStore | None = None,
                 confidence_threshold: float = config.REFERENCE_REPAIR_CONFIDENCE_THRESHOLD,
                 max_tokens: int = config.REFERENCE_REPAIR_BUDGET_TOKENS):
        super().__init__()
        self._llm = llm_client
        self._log = event_log or InMemoryEventLog()
        self._store = knowledge_store or RepairKnowledgeStore()
        self._threshold = confidence_threshold
        self._max_tokens = max_tokens
        self._attempts: dict[tuple, int] = {}
        self._max_attempts = config.REFERENCE_REPAIR_MAX_ATTEMPTS_PER_CALL_SITE
        self._pending_signature: dict[tuple, str] = {}

    async def before_tool_call(self, ctx) -> None:
        """Test-mode entry point (mirrors ToolRepairRail)."""
        if not exception_type(ctx):
            return
        await self._handle_failure(ctx)

    async def on_tool_exception(self, ctx) -> None:
        """Live integration point."""
        await self._handle_failure(ctx)

    async def after_tool_call(self, ctx) -> None:
        if exception_type(ctx):
            return
        key = (agent_id(ctx), tool_name(ctx))
        sig = self._pending_signature.pop(key, None)
        if sig:
            self._store.record_use(sig)
        self._attempts.pop(key, None)

    async def _handle_failure(self, ctx) -> None:
        exc_t = exception_type(ctx)
        if not exc_t:
            return

        tier = classify(exc_t, exception_summary(ctx), exception_status_name(ctx))
        if tier not in _HANDLED_TIERS:
            return  # not ours -- ToolRepairRail (or nothing) handles it

        aid = agent_id(ctx)
        tname = tool_name(ctx)

        if tier == "permission_denied":
            self._log.record("reference_repair_permission_diagnostic", agent_id=aid,
                             tool=tname, exc=exc_t, summary=exception_summary(ctx))
            # Never repaired: no substitution, no retry. The original failure
            # still propagates -- only a clearer diagnostic has been logged.
            return

        site = (aid, tname)
        attempts = self._attempts.get(site, 0) + 1
        self._attempts[site] = attempts
        if attempts > self._max_attempts:
            self._log.record("reference_repair_budget_exhausted", agent_id=aid,
                             tool=tname, attempts=attempts)
            return

        args = tool_args(ctx)
        requested = _extract_requested_reference(exception_summary(ctx), args)
        candidates = sorted(set(agent_subagent_names(ctx)) | set(agent_tool_names(ctx)))
        # A candidate identical to what was requested would mean the name IS
        # registered and something else is wrong -- exclude it defensively.
        candidates = [c for c in candidates if c != requested]

        if not requested or not candidates:
            self._log.record("reference_repair_escalate", agent_id=aid, tool=tname,
                             reason="no_requested_name_or_no_candidates",
                             requested=requested, candidates=candidates)
            return

        sig = make_signature(tname, tier, requested)
        recalled = self._store.recall(sig)
        if recalled and recalled.fix.get("chosen") in candidates:
            self._apply(ctx, args, requested, recalled.fix["chosen"], aid, tname, sig,
                       confidence=recalled.confidence, source="recalled")
            return

        match = await self._match(tname, requested, candidates, args, gate=self._threshold)
        if not match:
            self._log.record("reference_repair_escalate", agent_id=aid, tool=tname,
                             requested=requested, candidates=candidates,
                             message=(f"'{requested}' isn't available for '{tname}' right now. "
                                      f"Available: {candidates}."))
            return

        self._apply(ctx, args, requested, match["chosen"], aid, tname, sig,
                   confidence=match["confidence"], source="llm")
        self._store.remember(sig, {"chosen": match["chosen"]}, match["confidence"])

    def _apply(self, ctx, args, requested, chosen, aid, tname, sig,
              confidence: float, source: str) -> None:
        corrected = {k: (chosen if v == requested else v) for k, v in (args or {}).items()}
        set_corrected_args(ctx, corrected)
        request_retry(ctx)
        self._pending_signature[(aid, tname)] = sig
        self._log.record("reference_repair_success", agent_id=aid, tool=tname,
                         requested=requested, chosen=chosen, confidence=confidence,
                         source=source)

    async def _match(self, tname: str, requested: str, candidates: list[str],
                     args: dict, gate: float) -> dict | None:
        user = _MATCH_USER.format(
            requested=requested, tool=tname, candidates=candidates,
            context={k: v for k, v in (args or {}).items() if k != "_schema"})
        try:
            resp: _ReferenceMatchResponse = self._llm.complete_structured(
                _MATCH_SYS, user, _ReferenceMatchResponse, self._max_tokens)
        except LLMClientError as e:
            logger.warning("Reference-match LLM call failed: %s", e)
            return None
        if resp.chosen == "NONE" or resp.chosen not in candidates:
            return None
        if resp.confidence < gate:
            return None
        return {"chosen": resp.chosen, "confidence": resp.confidence}
