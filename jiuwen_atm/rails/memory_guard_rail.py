"""Feature B: Role-Conditioned Memory Guard Rail.

Integration point: register as before_model_call Rail.

In LIVE_MODE: scans ctx.inputs.messages text content.
In test mode: scans ctx.model_inputs.prompt_parts.

All ctx access goes through base_compat accessor functions.
"""
from __future__ import annotations
import re
import logging

from jiuwen_atm.rails.base_compat import (
    DeepAgentRail,
    agent_id, prompt_parts, set_safe_parts, get_safe_parts,
)
from jiuwen_atm.models import PLLevel, MemorySpan
from jiuwen_atm.monitoring.event_log import EventLog, InMemoryEventLog

logger = logging.getLogger(__name__)

_PL_PATTERNS: list[tuple[PLLevel, list[str]]] = [
    (PLLevel.RESTRICTED, [
        r"api[_\s]?key", r"\bpassword\b", r"\bsecret\b",
        r"\btoken\b", r"\bcredential\b", r"private[_\s]?key", r"ssh[_\s]?key",
    ]),
    (PLLevel.SESSION_HIGH, [
        r"\bemail\b", r"@[a-z]+\.", r"\bphone\b", r"\baddress\b",
        r"\bssn\b", r"\bpassport\b", r"national\s+id", r"bank\s+account",
        r"credit\s+card", r"\/home\/\w+", r"C:\\\\Users\\\\", r"\.ssh",
    ]),
    (PLLevel.SESSION_MID, [
        r"task\s+history", r"previous\s+session", r"search\s+history",
        r"past\s+conversation", r"intermediate\s+result",
    ]),
    (PLLevel.SESSION_LOW, [r"prefer", r"favorite", r"\btheme\b", r"\bsetting\b"]),
]

_TRUST_MAX_PL: dict[str, PLLevel] = {
    "cloud_public": PLLevel.SESSION_LOW, "cloud_trusted": PLLevel.SESSION_MID,
    "local": PLLevel.RESTRICTED, "standard": PLLevel.SESSION_LOW,
}

_SPAN_TYPE_MAP = [
    ("credential",    [r"api[_\s]?key", r"password", r"secret", r"token"]),
    ("email_address", [r"\bemail\b", r"@"]),
    ("file_path",     [r"\/home\/", r"C:\\Users\\", r"\.txt\b", r"\.ssh"]),
    ("phone_number",  [r"\bphone\b"]),
    ("personal_id",   [r"\bssn\b", r"passport"]),
]


def classify_span(span: MemorySpan) -> PLLevel:
    cl = span.content.lower()
    for pl, patterns in _PL_PATTERNS:
        for p in patterns:
            if re.search(p, cl):
                if span.source == "web" and pl > PLLevel.SESSION_MID:
                    return PLLevel.SESSION_MID
                return pl
    return PLLevel.PUBLIC


def max_pl_for_trust(trust: str) -> PLLevel:
    return _TRUST_MAX_PL.get(trust, PLLevel.SESSION_LOW)


from abc import ABC, abstractmethod


class PLClassifier(ABC):
    """Pluggable privacy-level classifier (extensibility Layer 2).

    Layer 1 (config-driven regex patterns) covers the common case via
    RegexPLClassifier. Advanced users implement this ABC to plug in a
    fundamentally different classifier (e.g. a fine-tuned small model,
    a multi-stage or context-aware classifier) and pass it to
    MemoryGuardRail(classifier=...)."""

    @abstractmethod
    def classify(self, span: "MemorySpan") -> PLLevel: ...


class RegexPLClassifier(PLClassifier):
    """Default classifier: regex patterns from the module tables (which can be
    sourced from config/defaults.json). Wraps the existing classify_span."""

    def classify(self, span: "MemorySpan") -> PLLevel:
        return classify_span(span)


def _infer_type(content: str) -> str:
    cl = content.lower()
    for t, ps in _SPAN_TYPE_MAP:
        for p in ps:
            if re.search(p, cl): return t
    return "private_data"


def _placeholder(span_type: str, pl: int) -> str:
    hints = {
        "credential":"access credential","email_address":"user email address",
        "file_path":"local file path","phone_number":"user phone number",
        "personal_id":"government ID number","private_data":"private data",
    }
    return f"[REDACTED:{span_type} pl={pl} hint='{hints.get(span_type,'private data')}']"


class MemoryGuardRail(DeepAgentRail):
    """Feature B: redacts high-PL memory spans before every LLM call.

    MEMTIER compatibility: MEMTIER patches MemoryIndexManager.search()
    inside MemoryRail, before this hook fires. By the time before_model_call
    runs, MEMTIER episodic content is already assembled into prompt_parts /
    messages. We classify by text content only — MEMTIER metadata (CW,
    checksum) is irrelevant to privacy classification.
    """

    priority = 70

    def __init__(self, trust_level: str = "cloud_public",
                 event_log: EventLog | None = None,
                 classifier: "PLClassifier | None" = None):
        super().__init__()
        self._trust = trust_level
        self._log = event_log or InMemoryEventLog()
        self._classifier = classifier or RegexPLClassifier()

    async def before_model_call(self, ctx) -> None:
        parts = prompt_parts(ctx)
        if not parts:
            return

        max_allowed = max_pl_for_trust(self._trust)
        safe: list[str] = []
        any_redacted = False

        for part in parts:
            span = MemorySpan(content=part)
            pl = self._classifier.classify(span)
            if pl <= max_allowed:
                safe.append(part)
            else:
                st = _infer_type(part)
                safe.append(_placeholder(st, int(pl)))
                any_redacted = True
                self._log.record("memory_redaction", agent_id=agent_id(ctx),
                                 span_type=st, pl_detected=int(pl),
                                 max_allowed=int(max_allowed), trust=self._trust)

        if any_redacted:
            set_safe_parts(ctx, safe)

    def guard_span(self, content: str, source: str = "local") -> str:
        """Standalone guard for a single span (tests + pipelines)."""
        span = MemorySpan(content=content, source=source)
        pl = classify_span(span)
        max_allowed = max_pl_for_trust(self._trust)
        if pl <= max_allowed:
            return content
        st = _infer_type(content)
        self._log.record("memory_redaction", span_type=st,
                         pl_detected=int(pl), max_allowed=int(max_allowed),
                         trust=self._trust)
        return _placeholder(st, int(pl))
