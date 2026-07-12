"""Feature A: Tool-Call Diagnostic Repair Rail.

Integration point: register as on_tool_exception + before_tool_call +
after_tool_call Rail.

In LIVE_MODE (openjiuwen installed):
  on_tool_exception is the real integration point — it fires when a tool
  call raises, with ctx.exception populated. before_tool_call runs before
  the tool executes, so ctx.exception is never set there; it is a no-op
  in live mode.

In test mode (stub ctx):
  before_tool_call reads ctx.tool_inputs.exception_type which tests set
  directly to simulate a failure scenario, since the stub has no separate
  on_tool_exception dispatch.

Both hooks funnel into _handle_failure() to avoid duplicating the
classify/repair/log logic.

All ctx access goes through base_compat accessor functions — never
access ctx.tool_inputs or ctx.inputs directly from Rail methods.
"""
from __future__ import annotations
import json
import logging
from typing import Any

from pydantic import BaseModel, Field

from jiuwen_atm import config
from jiuwen_atm.rails.base_compat import (
    DeepAgentRail, AgentCallbackContext,
    tool_name, exception_type, exception_summary, tool_args,
    agent_id, set_corrected_args, mark_repair_applied, is_repair_applied,
    request_retry, exception_status_name,
)
from jiuwen_atm.rails.failure_taxonomy import classify as _classify_impl
from jiuwen_atm.llm_client import LLMClient, LLMClientError
from jiuwen_atm.monitoring.event_log import EventLog, InMemoryEventLog

logger = logging.getLogger(__name__)

REPAIR_THRESHOLD = config.REPAIR_CONFIDENCE_THRESHOLD
REPAIR_UNKNOWN_THRESHOLD = config.REPAIR_UNKNOWN_THRESHOLD
REPAIR_MAX_TOKENS = config.REPAIR_BUDGET_TOKENS
REPAIR_MAX_ATTEMPTS_PER_CALL_SITE = config.REPAIR_MAX_ATTEMPTS_PER_CALL_SITE

# Tiers this rail declines and leaves entirely to ReferenceRepairRail, which
# has the grounded-candidate-list logic those failures actually need. Guessing
# corrected *arguments* against a bare schema can't fix "this name doesn't
# exist" or "this call was refused by policy" -- attempting to here would
# just burn an LLM call to (at best) rediscover that it can't help.
_DEFERRED_TIERS = frozenset({"registry_miss", "permission_denied"})


def _classify(exc_type: str, exc_summary: str, status_name: str = "") -> str:
    """Backward-compatible wrapper around the shared taxonomy classifier
    (jiuwen_atm.rails.failure_taxonomy). Kept here, under the original name
    and 2-arg call shape, because existing callers/tests import `_classify`
    from this module directly."""
    return _classify_impl(exc_type, exc_summary, status_name)


class _RepairResponse(BaseModel):
    corrected_args: dict[str, Any] = Field(description="Corrected args matching the schema")
    confidence: float = Field(ge=0.0, le=1.0)
    explanation: str = Field(description="One sentence: what was wrong and what was fixed")


_REPAIR_SYS = """You are a tool-call repair specialist. Given a tool schema,
failed arguments, and the error, produce corrected arguments.
Rules: Output ONLY JSON. No markdown. If confidence < 0.75, say so.
Do not invent values. Do not add fields not in the schema."""

_REPAIR_USER = """Tool schema: {schema}
Failed args: {failed}
Exception: {exc_type}
Summary: {exc_summary}{examples}
Produce corrected arguments."""

_SEMANTIC_SYS = """You verify that a corrected tool call still serves the
original intent. Output ONLY JSON: {"preserves_intent": bool, "why": str}."""

_SEMANTIC_USER = """Original (failed) args: {failed}
Corrected args: {corrected}
Tool: {tool}
Does the correction preserve the original intent (same goal, just fixed
formatting/values), or does it change what the call is trying to do?"""


class ToolRepairRail(DeepAgentRail):
    """Feature A: intercepts HARD tool failures and repairs them in isolation."""

    priority = 60

    def __init__(self, llm_client: LLMClient, event_log: EventLog | None = None,
                 repair_threshold: float = REPAIR_THRESHOLD,
                 max_tokens: int = REPAIR_MAX_TOKENS):
        super().__init__()
        self._llm = llm_client
        self._log = event_log or InMemoryEventLog()
        self._threshold = repair_threshold
        self._unknown_threshold = REPAIR_UNKNOWN_THRESHOLD
        self._max_tokens = max_tokens
        self._semantic_check = config.REPAIR_SEMANTIC_CHECK
        self._ctx_examples_max = config.REPAIR_CONTEXT_EXAMPLES_MAX
        # context-aware repair: per-(agent,tool) ring of recent successful args
        self._recent_success: dict[tuple, list[dict]] = {}
        # anti-oscillation: caps how many times the same call site can be
        # "repaired" and retried before we stop trying and just escalate.
        # Without this, a repair that keeps producing a different-but-still-
        # wrong result could retry indefinitely.
        self._repair_attempts: dict[tuple, int] = {}
        self._max_attempts_per_call_site = REPAIR_MAX_ATTEMPTS_PER_CALL_SITE

    async def before_tool_call(self, ctx) -> None:
        """Test-mode entry point: stub tests set exception_type directly on
        ctx.tool_inputs to simulate a prior failure. In live mode ctx.exception
        is never set here (the tool hasn't run yet), so this is a no-op and
        on_tool_exception below is the real integration point."""
        if not exception_type(ctx):
            return
        await self._handle_failure(ctx)

    async def on_tool_exception(self, ctx) -> None:
        """Live integration point: fires when a tool call raises."""
        await self._handle_failure(ctx)

    async def _handle_failure(self, ctx) -> None:
        exc_t = exception_type(ctx)
        if not exc_t:
            return  # no failure, nothing to repair

        tname = tool_name(ctx)
        tier = _classify(exc_t, exception_summary(ctx), exception_status_name(ctx))
        aid = agent_id(ctx)

        if tier == "soft":
            self._log.record("tool_repair_skipped", agent_id=aid,
                             reason="soft_failure", tool=tname)
            return

        if tier in _DEFERRED_TIERS:
            # Not an argument-shape problem -- ReferenceRepairRail owns this
            # tier (it has the grounded candidate list this needs; guessing
            # against a bare schema can't fix "this name doesn't exist").
            self._log.record("tool_repair_deferred", agent_id=aid,
                             tool=tname, tier=tier)
            return

        site = (aid, tname)
        attempts = self._repair_attempts.get(site, 0) + 1
        self._repair_attempts[site] = attempts
        if attempts > self._max_attempts_per_call_site:
            self._log.record("tool_repair_budget_exhausted", agent_id=aid,
                             tool=tname, attempts=attempts)
            return

        # UNKNOWN exceptions: still attempt repair, but demand stronger
        # evidence (higher confidence) since we cannot prove they are
        # arg-fixable. Worst case remains fail-equal-to-baseline.
        gate = self._unknown_threshold if tier == "unknown" else self._threshold

        self._log.record("tool_repair_attempt", agent_id=aid,
                         tool=tname, exc=exc_t, tier=tier, gate=gate, attempt=attempts)

        args = tool_args(ctx)
        schema = args.pop("_schema", {}) if "_schema" in args else {}
        examples = self._recent_success.get((aid, tool_name(ctx)), [])
        repaired = await self._repair(tool_name(ctx), schema, args,
                                      exc_t, exception_summary(ctx),
                                      gate=gate, examples=examples)
        if repaired:
            set_corrected_args(ctx, repaired["args"])
            request_retry(ctx)
            self._log.record("tool_repair_success", agent_id=aid,
                             tool=tool_name(ctx), confidence=repaired["confidence"])
        else:
            self._log.record("tool_repair_escalate", agent_id=aid,
                             tool=tool_name(ctx))

    async def after_tool_call(self, ctx) -> None:
        """Record outcome for telemetry + remember successful arg shapes so
        future repairs on the same (agent, tool) can be context-aware."""
        succeeded = not exception_type(ctx)
        if succeeded:
            key = (agent_id(ctx), tool_name(ctx))
            ring = self._recent_success.setdefault(key, [])
            args = tool_args(ctx)
            if isinstance(args, dict):
                ring.append({k: v for k, v in args.items() if k != "_schema"})
                if len(ring) > self._ctx_examples_max:
                    ring.pop(0)
            # Call site is healthy again -- clear its repair-attempt budget.
            self._repair_attempts.pop(key, None)
        self._log.record("tool_call_outcome", agent_id=agent_id(ctx),
                         tool=tool_name(ctx), success=succeeded,
                         repair_applied=is_repair_applied(ctx))

    async def _repair(self, tname, schema, failed, exc_t, exc_s,
                      gate: float | None = None,
                      examples: list[dict] | None = None) -> dict | None:
        gate = gate if gate is not None else self._threshold
        ex_block = ""
        if examples:
            ex_block = ("\nRecent SUCCESSFUL calls to this tool (use as a guide "
                        "for valid arg shapes):\n"
                        + json.dumps(examples[-self._ctx_examples_max:], indent=2))
        user = _REPAIR_USER.format(
            schema=json.dumps(schema, indent=2),
            failed=json.dumps(failed, indent=2),
            exc_type=exc_t, exc_summary=exc_s[:300], examples=ex_block)
        try:
            resp: _RepairResponse = self._llm.complete_structured(
                _REPAIR_SYS, user, _RepairResponse, self._max_tokens)
        except LLMClientError as e:
            logger.warning("Repair LLM call failed: %s", e)
            return None
        if resp.confidence < gate:
            return None
        # Structural validation (schema)
        try:
            import jsonschema
            if schema:
                jsonschema.validate(instance=resp.corrected_args, schema=schema)
        except Exception as e:
            logger.warning("Repaired args failed schema validation: %s", e)
            return None
        # Optional semantic-preservation gate
        if self._semantic_check:
            if not self._preserves_intent(tname, failed, resp.corrected_args):
                logger.info("Repair rejected: does not preserve intent")
                return None
        return {"args": resp.corrected_args, "confidence": resp.confidence}

    def _preserves_intent(self, tname, failed, corrected) -> bool:
        """Optional 2nd gate: does the corrected call still serve the original
        intent? Best-effort; on any error we fail OPEN (allow), because the
        structural + confidence gates already passed."""
        try:
            user = _SEMANTIC_USER.format(
                failed=json.dumps(failed), corrected=json.dumps(corrected), tool=tname)
            resp = self._llm.complete_text(_SEMANTIC_SYS, user, max_tokens=200)
            import json as _json
            data = _json.loads(resp.strip().strip("`"))
            return bool(data.get("preserves_intent", True))
        except Exception as e:
            logger.debug("Semantic check inconclusive (%s); allowing", e)
            return True
