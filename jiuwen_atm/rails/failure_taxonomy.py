"""Shared failure classification, used by every repair/guard rail.

Five tiers, in order of how confidently they can be told apart:

  hard              -- malformed/wrong-shaped tool-call arguments
  soft              -- transient (timeout, connection, rate-limit)
  registry_miss     -- caller referenced a named resource (subagent, tool,
                       model, retriever, ...) that isn't registered anywhere
                       reachable right now. Detected primarily via openjiuwen's
                       own structured status-code family (any StatusCode whose
                       name ends in "_NOT_FOUND"), which is far more reliable
                       than matching on message text -- falls back to a
                       message regex only when no status code is available
                       (e.g. a plain, non-framework exception).
  permission_denied -- the call was refused by a policy/permission boundary.
                       This tier must NEVER be treated as something to
                       "repair" by loosening the boundary -- the only
                       legitimate response is a clearer explanation.
  unknown           -- neither provably transient nor a recognised shape;
                       still repair-eligible but at a stricter confidence gate.

registry_miss and permission_denied are new tiers on top of the original
hard/soft/unknown classifier (tool_repair_rail.py, pre-existing). Splitting
them out lets each tier get a response suited to its actual cause instead of
funnelling everything into "ask an LLM to guess corrected arguments."
"""
from __future__ import annotations
import re

_HARD_TYPES = frozenset({
    "ValidationError", "JSONDecodeError", "ValueError", "TypeError",
    "KeyError", "AttributeError", "SchemaError", "ParseError",
    "InvalidArgumentError", "ToolArgumentError",
})
_SOFT_TYPES = frozenset({
    "TimeoutError", "ConnectionError", "ConnectionResetError",
    "ConnectionRefusedError", "HTTPError", "ReadTimeout",
    "ConnectTimeout", "RateLimitError", "ServiceUnavailableError",
})
_HARD_PATTERNS = [
    r"expected .* got", r"required field", r"invalid.*argument",
    r"cannot parse", r"malformed", r"missing.*parameter",
    r"unexpected.*type", r"does not match schema",
]

# Fallback only: used when the exception carries no structured status name
# (e.g. a plain, non-framework exception). Framework errors are identified
# via _is_registry_miss_status() instead, which is a much sturdier signal.
_REGISTRY_MISS_PATTERNS = [
    r"not found", r"not registered", r"not enabled", r"not available",
    r"unknown (agent|tool|subagent|model|skill) type",
    r"no such (agent|tool|subagent|model|skill)",
]

_PERMISSION_DENIED_TYPES = frozenset({
    "PermissionError", "PermissionDeniedError", "ForbiddenError",
    "AuthorizationError", "AccessDeniedError",
})
_PERMISSION_DENIED_PATTERNS = [
    r"permission denied", r"not (allowed|permitted|authorized)",
    r"\bforbidden\b", r"access denied", r"requires approval",
]


def _is_registry_miss_status(status_name: str) -> bool:
    """True for any openjiuwen StatusCode whose name follows the framework's
    own "<THING>_NOT_FOUND" naming convention (AGENT_TOOL_NOT_FOUND,
    DEEPAGENT_CREATE_SUBAGENT_NOT_FOUND, AGENT_TEAM_AGENT_NOT_FOUND, ...).
    This generalises past subagents to every "asked for a named resource
    that isn't registered" failure the framework raises."""
    return bool(status_name) and status_name.endswith("NOT_FOUND")


def _is_permission_denied_status(status_name: str) -> bool:
    upper = status_name.upper()
    return "PERMISSION" in upper or "FORBIDDEN" in upper or "DENIED" in upper


def classify(exc_type: str, exc_summary: str, status_name: str = "") -> str:
    """Five-way classification. ``status_name`` is the framework's structured
    status-code name when available (empty string otherwise); it takes
    priority over type-name/regex matching because it's a sturdier signal.

    Precedence note: the registry_miss/permission_denied message-regex
    fallback only fires for exception types NOT already claimed by the
    original hard/soft type sets (e.g. a "not found" message raised as a
    plain KeyError still classifies as hard -- KeyError already has
    documented hard-tier precedent). This only matters for non-framework
    exceptions with no status_name; anything using openjiuwen's own error
    types is identified correctly via status_name regardless of exc_type.
    """
    if _is_permission_denied_status(status_name):
        return "permission_denied"
    if _is_registry_miss_status(status_name):
        return "registry_miss"

    if exc_type in _PERMISSION_DENIED_TYPES:
        return "permission_denied"
    summary_l = (exc_summary or "").lower()
    for p in _PERMISSION_DENIED_PATTERNS:
        if re.search(p, summary_l):
            return "permission_denied"

    if exc_type in _SOFT_TYPES:
        return "soft"
    if exc_type in _HARD_TYPES:
        return "hard"
    for p in _HARD_PATTERNS:
        if re.search(p, summary_l):
            return "hard"

    for p in _REGISTRY_MISS_PATTERNS:
        if re.search(p, summary_l):
            return "registry_miss"

    return "unknown"
