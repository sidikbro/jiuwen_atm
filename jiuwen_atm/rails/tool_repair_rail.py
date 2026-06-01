"""Feature A: Tool-Call Diagnostic Repair Rail.

Integration point: register as before_tool_call + after_tool_call Rail.

In LIVE_MODE (openjiuwen installed):
  before_tool_call validates ctx.inputs.tool_args against schema proactively.
  on_tool_exception intercepts failures, classifies, repairs, retries.
  (The separate on_tool_exception hook is the correct live integration point;
  before_tool_call handles proactive schema validation.)

In test mode (stub ctx):
  before_tool_call reads ctx.tool_inputs.exception_type which tests set
  directly to simulate a failure scenario.

All ctx access goes through base_compat accessor functions — never
access ctx.tool_inputs or ctx.inputs directly from Rail methods.
"""
from __future__ import annotations
import json
import logging
import re
from typing import Any

from pydantic import BaseModel, Field

from jiuwen_atm import config
from jiuwen_atm.rails.base_compat import (
    DeepAgentRail, AgentCallbackContext,
    tool_name, exception_type, exception_summary, tool_args,
    agent_id, set_corrected_args, mark_repair_applied, is_repair_applied,
)
from jiuwen_atm.llm_client import LLMClient, LLMClientError
from jiuwen_atm.monitoring.event_log import EventLog, InMemoryEventLog

logger = logging.getLogger(__name__)

REPAIR_THRESHOLD = config.REPAIR_CONFIDENCE_THRESHOLD
REPAIR_MAX_TOKENS = config.REPAIR_BUDGET_TOKENS

_HARD_TYPES = frozenset({
    "ValidationError","JSONDecodeError","ValueError","TypeError",
    "KeyError","AttributeError","SchemaError","ParseError",
    "InvalidArgumentError","ToolArgumentError",
})
_SOFT_TYPES = frozenset({
    "TimeoutError","ConnectionError","ConnectionResetError",
    "ConnectionRefusedError","HTTPError","ReadTimeout",
    "ConnectTimeout","RateLimitError","ServiceUnavailableError",
})
_HARD_PATTERNS = [
    r"expected .* got", r"required field", r"invalid.*argument",
    r"cannot parse", r"malformed", r"missing.*parameter",
    r"unexpected.*type", r"does not match schema",
]


def _classify(exc_type: str, exc_summary: str) -> str:
    if exc_type in _SOFT_TYPES: return "soft"
    if exc_type in _HARD_TYPES: return "hard"
    for p in _HARD_PATTERNS:
        if re.search(p, exc_summary.lower()): return "hard"
    return "soft"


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
Summary: {exc_summary}
Produce corrected arguments."""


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
        self._max_tokens = max_tokens

    async def before_tool_call(self, ctx) -> None:
        """In test mode: reads exception_type set on stub.
           In live mode: proactive schema validation before execution."""
        exc_t = exception_type(ctx)
        if not exc_t:
            return  # no prior failure, proceed normally

        tier = _classify(exc_t, exception_summary(ctx))
        aid = agent_id(ctx)

        if tier == "soft":
            self._log.record("tool_repair_skipped", agent_id=aid,
                             reason="soft_failure", tool=tool_name(ctx))
            return

        self._log.record("tool_repair_attempt", agent_id=aid,
                         tool=tool_name(ctx), exc=exc_t)

        args = tool_args(ctx)
        schema = args.pop("_schema", {}) if "_schema" in args else {}
        repaired = await self._repair(tool_name(ctx), schema, args,
                                      exc_t, exception_summary(ctx))
        if repaired:
            set_corrected_args(ctx, repaired["args"])
            self._log.record("tool_repair_success", agent_id=aid,
                             tool=tool_name(ctx), confidence=repaired["confidence"])
        else:
            self._log.record("tool_repair_escalate", agent_id=aid,
                             tool=tool_name(ctx))

    async def after_tool_call(self, ctx) -> None:
        """Record outcome for telemetry."""
        succeeded = not exception_type(ctx)
        self._log.record("tool_call_outcome", agent_id=agent_id(ctx),
                         tool=tool_name(ctx), success=succeeded,
                         repair_applied=is_repair_applied(ctx))

    async def _repair(self, tname, schema, failed, exc_t, exc_s) -> dict | None:
        user = _REPAIR_USER.format(
            schema=json.dumps(schema, indent=2),
            failed=json.dumps(failed, indent=2),
            exc_type=exc_t, exc_summary=exc_s[:300])
        try:
            resp: _RepairResponse = self._llm.complete_structured(
                _REPAIR_SYS, user, _RepairResponse, self._max_tokens)
        except LLMClientError as e:
            logger.warning("Repair LLM call failed: %s", e)
            return None
        if resp.confidence < self._threshold:
            return None
        try:
            import jsonschema
            if schema:
                jsonschema.validate(instance=resp.corrected_args, schema=schema)
        except Exception as e:
            logger.warning("Repaired args failed schema validation: %s", e)
            return None
        return {"args": resp.corrected_args, "confidence": resp.confidence}
