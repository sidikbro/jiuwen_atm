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
    exception_status: str = ""
    corrected_args: dict | None = None
    repair_applied: bool = False
    tool_result: Any = None


@dataclass
class _ModelInputsStub:
    prompt_parts: list[str] = field(default_factory=list)
    safe_parts: list[str] | None = None
    messages: list = field(default_factory=list)
    exception_type: str = ""
    exception_summary: str = ""


@dataclass
class _IterationInputsStub:
    iteration: int = 0
    query: str = ""
    recent_tool_signatures: list[str] = field(default_factory=list)


@dataclass
class _AgentRefStub:
    """Minimal stand-in for ``ctx.agent`` in test mode.

    Real code must never assume this shape beyond what the accessors below
    read defensively — it exists only so tests can set
    ``ctx.agent_ref.subagent_names`` / ``.tool_names`` without a live
    openjiuwen BaseAgent.
    """
    subagent_names: list[str] = field(default_factory=list)
    tool_names: list[str] = field(default_factory=list)


@dataclass
class AgentCallbackContext:
    """Test-friendly context stub. Always use this in unit tests.

    In live integration, the real LiveAgentCallbackContext is passed
    to Rail hooks by the openjiuwen runtime. Use the compat helpers below.
    """
    agent_id: str = ""
    tool_inputs: _ToolInputsStub = field(default_factory=_ToolInputsStub)
    model_inputs: _ModelInputsStub = field(default_factory=_ModelInputsStub)
    iteration_inputs: _IterationInputsStub = field(default_factory=_IterationInputsStub)
    agent_ref: _AgentRefStub = field(default_factory=_AgentRefStub)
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


def tool_result(ctx) -> Any:
    if _is_live_ctx(ctx):
        i = getattr(ctx, 'inputs', None)
        return getattr(i, 'tool_result', None) if i else None
    return ctx.tool_inputs.tool_result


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


def request_retry(ctx, delay_seconds: float = 0.0) -> None:
    """Ask the harness to re-run the tool call with the corrected args.

    Live-mode only: the openjiuwen AgentCallbackContext exposes
    request_retry(); the test stub does not model the retry loop, so this
    is a no-op there.
    """
    if _is_live_ctx(ctx) and hasattr(ctx, 'request_retry'):
        ctx.request_retry(delay_seconds)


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


# ── Extended accessors: structured error identity, model-call, iteration ──────
# Added for the wider failure-taxonomy (registry-miss, permission-denied,
# context-overflow, loop, outcome) rails. Same rule as above: never touch
# ctx fields directly outside this module, and never raise — every accessor
# here degrades to an empty/neutral value on any shape mismatch so a rail
# using them can't crash the host turn.

def exception_status_name(ctx) -> str:
    """The framework's structured status-code name (e.g. 'DEEPAGENT_CREATE_
    SUBAGENT_NOT_FOUND'), when the exception carries one. Empty string if the
    exception is a plain Python exception with no such attribute, or in test
    mode unless the stub field was set explicitly."""
    if _is_live_ctx(ctx):
        exc = getattr(ctx, 'exception', None)
        status = getattr(exc, 'status', None)
        return getattr(status, 'name', '') or ''
    return ctx.tool_inputs.exception_status


def model_exception_type(ctx) -> str:
    if _is_live_ctx(ctx):
        exc = getattr(ctx, 'exception', None)
        return type(exc).__name__ if exc else ''
    return ctx.model_inputs.exception_type


def model_exception_summary(ctx) -> str:
    if _is_live_ctx(ctx):
        exc = getattr(ctx, 'exception', None)
        return str(exc)[:300] if exc else ''
    return ctx.model_inputs.exception_summary


def model_exception_status_name(ctx) -> str:
    if _is_live_ctx(ctx):
        exc = getattr(ctx, 'exception', None)
        status = getattr(exc, 'status', None)
        return getattr(status, 'name', '') or ''
    return ''


def model_messages(ctx) -> list:
    """Best-effort message list for the pending/failed model call."""
    if _is_live_ctx(ctx):
        i = getattr(ctx, 'inputs', None)
        return list(getattr(i, 'messages', None) or [])
    return list(ctx.model_inputs.messages)


def set_model_messages(ctx, messages: list) -> bool:
    """Replace the message list for a retry. Returns False (no-op) if the
    live inputs object doesn't expose a mutable ``messages`` field."""
    if _is_live_ctx(ctx):
        i = getattr(ctx, 'inputs', None)
        if i is None or not hasattr(i, 'messages'):
            return False
        i.messages = messages
        return True
    ctx.model_inputs.messages = messages
    return True


def iteration_index(ctx) -> int:
    if _is_live_ctx(ctx):
        i = getattr(ctx, 'inputs', None)
        return int(getattr(i, 'iteration', 0) or 0)
    return ctx.iteration_inputs.iteration


def agent_ref(ctx) -> Any:
    """The live BaseAgent/DeepAgent instance (or the test stub standing in
    for it). Callers must treat the result as read-only and access it only
    through the helpers below, or defensively via getattr."""
    if _is_live_ctx(ctx):
        return getattr(ctx, 'agent', None)
    return ctx.agent_ref


def agent_subagent_names(ctx) -> list[str]:
    """Best-effort list of subagent_type names currently registered on the
    live agent (i.e. what the Task tool could actually dispatch to right
    now). Empty list on any shape mismatch -- never raises."""
    agent = agent_ref(ctx)
    if agent is None:
        return []
    if not _is_live_ctx(ctx):
        return list(getattr(agent, 'subagent_names', []) or [])
    try:
        names: list[str] = []
        deep_config = getattr(agent, 'deep_config', None)
        for spec in (getattr(deep_config, 'subagents', None) or []):
            card = getattr(spec, 'agent_card', None) or getattr(spec, 'card', None)
            name = getattr(card, 'name', None)
            if name:
                names.append(name)
        return names
    except Exception:
        return []


def agent_tool_names(ctx) -> list[str]:
    """Best-effort list of tool names currently registered on the live
    agent. Empty list on any shape mismatch -- never raises."""
    agent = agent_ref(ctx)
    if agent is None:
        return []
    if not _is_live_ctx(ctx):
        return list(getattr(agent, 'tool_names', []) or [])
    try:
        deep_config = getattr(agent, 'deep_config', None)
        tools = getattr(deep_config, 'tools', None) or []
        names = [getattr(t, 'name', None) or getattr(getattr(t, 'card', None), 'name', None)
                 for t in tools]
        names = [n for n in names if n]
        if names:
            return names
    except Exception:
        pass
    # Fallback: some harness versions expose tools via an ability manager
    # rather than deep_config.tools.
    try:
        ability_manager = getattr(agent, 'ability_manager', None) or \
            getattr(agent, '_ability_manager', None)
        if ability_manager and hasattr(ability_manager, 'list'):
            return [getattr(c, 'name', str(c)) for c in (ability_manager.list() or [])]
    except Exception:
        pass
    return []


__all__ = [
    "DeepAgentRail", "AgentCallbackContext", "LiveAgentCallbackContext",
    "LIVE_MODE",
    # Accessors
    "tool_name", "exception_type", "exception_summary", "tool_args", "tool_result",
    "prompt_parts", "agent_id",
    "set_corrected_args", "mark_repair_applied", "is_repair_applied", "request_retry",
    "set_safe_parts", "get_safe_parts",
    # Extended accessors
    "exception_status_name", "model_exception_type", "model_exception_summary",
    "model_exception_status_name", "model_messages", "set_model_messages",
    "iteration_index", "agent_ref", "agent_subagent_names", "agent_tool_names",
]
