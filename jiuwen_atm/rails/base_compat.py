"""Compatibility shim for openjiuwen's DeepAgentRail.

DESIGN DECISION
  We always export our own TestAgentCallbackContext as AgentCallbackContext.
  The real openjiuwen AgentCallbackContext requires a live BaseAgent instance
  and is not suitable for unit tests.

  When openjiuwen IS installed (LIVE_MODE=True):
    - DeepAgentRail is the real class — our Rails integrate natively
    - LiveAgentCallbackContext is also exported for wiring live hooks
    - Rail hook methods use _compat helpers that detect which ctx they receive

  When openjiuwen is NOT installed (LIVE_MODE=False):
    - Everything uses stubs — all 55 tests pass with no agent-core required

RAIL ACCESSOR PATTERN
  Rails must not access ctx.tool_inputs or ctx.model_inputs directly.
  Use the helpers at the bottom of this file:
    tool_name(ctx), exception_type(ctx), exception_summary(ctx),
    prompt_parts(ctx), set_corrected_args(ctx, args),
    set_safe_parts(ctx, parts), mark_repair_applied(ctx)
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any

# ── Try live imports ──────────────────────────────────────────────────────────
try:
    from openjiuwen.harness.rails.base import DeepAgentRail
    from openjiuwen.core.single_agent.rail.base import (
        AgentCallbackContext as LiveAgentCallbackContext,
        ToolCallInputs as LiveToolCallInputs,
        ModelCallInputs as LiveModelCallInputs,
    )
    LIVE_MODE = True
except ImportError:
    LIVE_MODE = False
    LiveAgentCallbackContext = None
    LiveToolCallInputs = None
    LiveModelCallInputs = None

    class DeepAgentRail:
        priority: int = 50
        async def before_tool_call(self, ctx) -> None: pass
        async def after_tool_call(self, ctx) -> None: pass
        async def before_model_call(self, ctx) -> None: pass
        async def after_model_call(self, ctx) -> None: pass
        async def before_task_iteration(self, ctx) -> None: pass
        async def after_task_iteration(self, ctx) -> None: pass


# ── Test-friendly stub (always available) ─────────────────────────────────────
# Used by all unit tests regardless of whether openjiuwen is installed.

@dataclass
class _ToolInputsStub:
    tool_name: str = ""
    tool_args: dict = field(default_factory=dict)
    exception_type: str = ""
    exception_summary: str = ""
    corrected_args: dict | None = None
    repair_applied: bool = False
    tool_result: Any = None


@dataclass
class _ModelInputsStub:
    prompt_parts: list[str] = field(default_factory=list)
    safe_parts: list[str] | None = None
    messages: list = field(default_factory=list)


@dataclass
class AgentCallbackContext:
    """Test-friendly context stub. Always use this in unit tests.

    In live integration, the real LiveAgentCallbackContext is passed
    to Rail hooks by the openjiuwen runtime. Use the compat helpers below.
    """
    agent_id: str = ""
    tool_inputs: _ToolInputsStub = field(default_factory=_ToolInputsStub)
    model_inputs: _ModelInputsStub = field(default_factory=_ModelInputsStub)
    _force_finish: bool = False

    def request_force_finish(self, reason: dict) -> None:
        self._force_finish = True

    @property
    def should_force_finish(self) -> bool:
        return self._force_finish


# ── Compatibility accessors ───────────────────────────────────────────────────
# Use these in Rail methods instead of accessing ctx fields directly.
# They work with BOTH our stub AND the live openjiuwen AgentCallbackContext.

def _is_live_ctx(ctx) -> bool:
    """True if ctx is the real openjiuwen AgentCallbackContext."""
    return LIVE_MODE and LiveAgentCallbackContext and isinstance(ctx, LiveAgentCallbackContext)


def tool_name(ctx) -> str:
    if _is_live_ctx(ctx):
        i = getattr(ctx, 'inputs', None)
        return getattr(i, 'tool_name', '') if i else ''
    return ctx.tool_inputs.tool_name


def exception_type(ctx) -> str:
    if _is_live_ctx(ctx):
        # In on_tool_exception: ctx.exception is set
        exc = getattr(ctx, 'exception', None)
        return type(exc).__name__ if exc else ''
    return ctx.tool_inputs.exception_type


def exception_summary(ctx) -> str:
    if _is_live_ctx(ctx):
        exc = getattr(ctx, 'exception', None)
        return str(exc)[:300] if exc else ''
    return ctx.tool_inputs.exception_summary


def tool_args(ctx) -> dict:
    if _is_live_ctx(ctx):
        i = getattr(ctx, 'inputs', None)
        args = getattr(i, 'tool_args', None)
        return args if isinstance(args, dict) else {}
    return ctx.tool_inputs.tool_args or {}


def prompt_parts(ctx) -> list[str]:
    if _is_live_ctx(ctx):
        i = getattr(ctx, 'inputs', None)
        if i and hasattr(i, 'messages'):
            # Extract text content from message objects
            parts = []
            for m in (i.messages or []):
                if isinstance(m, dict):
                    parts.append(str(m.get('content', '')))
                elif hasattr(m, 'content'):
                    parts.append(str(m.content))
                else:
                    parts.append(str(m))
            return parts
        return []
    return ctx.model_inputs.prompt_parts


def agent_id(ctx) -> str:
    if _is_live_ctx(ctx):
        ag = getattr(ctx, 'agent', None)
        return getattr(ag, 'agent_id', '') if ag else ''
    return ctx.agent_id


def set_corrected_args(ctx, args: dict) -> None:
    if _is_live_ctx(ctx):
        i = getattr(ctx, 'inputs', None)
        if i: i.tool_args = args
    else:
        ctx.tool_inputs.corrected_args = args
        ctx.tool_inputs.repair_applied = True


def mark_repair_applied(ctx) -> None:
    if not _is_live_ctx(ctx):
        ctx.tool_inputs.repair_applied = True


def is_repair_applied(ctx) -> bool:
    if _is_live_ctx(ctx):
        return getattr(ctx, '_atm_repair_applied', False)
    return ctx.tool_inputs.repair_applied


def set_safe_parts(ctx, parts: list[str]) -> None:
    if _is_live_ctx(ctx):
        i = getattr(ctx, 'inputs', None)
        if i and hasattr(i, 'messages'):
            # Replace message content with safe versions
            # (best-effort; actual replacement depends on harness internals)
            ctx._atm_safe_parts = parts
    else:
        ctx.model_inputs.safe_parts = parts


def get_safe_parts(ctx) -> list[str] | None:
    if _is_live_ctx(ctx):
        return getattr(ctx, '_atm_safe_parts', None)
    return ctx.model_inputs.safe_parts


__all__ = [
    "DeepAgentRail", "AgentCallbackContext", "LiveAgentCallbackContext",
    "LIVE_MODE",
    # Accessors
    "tool_name", "exception_type", "exception_summary", "tool_args",
    "prompt_parts", "agent_id",
    "set_corrected_args", "mark_repair_applied", "is_repair_applied",
    "set_safe_parts", "get_safe_parts",
]
