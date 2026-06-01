"""State atoms — minimal addressable units of agent context."""
from __future__ import annotations
import re, uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class AtomType(str, Enum):
    USER_GOAL="user_goal"; CONSTRAINT="constraint"; INTERMEDIATE_PLAN="intermediate_plan"
    TOOL_RESULT="tool_result"; URL="url"; FILE_PATH="file_path"
    ERROR_TRACE="error_trace"; PARTIAL_ANSWER="partial_answer"; OPEN_QUESTION="open_question"
    FORMAT_REQUIREMENT="format_requirement"; PENDING_STEPS="pending_steps"
    EXTERNAL_UNTRUSTED="external_untrusted"; LOCAL_PRIVATE="local_private"
    CREDENTIAL="credential"


class SecurityLabel(str, Enum):
    PUBLIC="public"; WEB_UNTRUSTED="web_untrusted"
    LOCAL_PRIVATE="local_private"; CREDENTIAL="credential"


SHARED_TYPES = {AtomType.USER_GOAL, AtomType.CONSTRAINT,
                AtomType.PENDING_STEPS, AtomType.FORMAT_REQUIREMENT}
ALWAYS_QUARANTINE = {AtomType.CREDENTIAL, AtomType.ERROR_TRACE}


@dataclass
class StateAtom:
    atom_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    type: AtomType = AtomType.PARTIAL_ANSWER
    content: str = ""
    source_step: int = 0
    dependencies: list[str] = field(default_factory=list)
    security_label: SecurityLabel = SecurityLabel.PUBLIC
    pl_level: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


_URL_RE   = re.compile(r"https?://[^\s\"'<>]+")
_PATH_RE  = re.compile(r"(?:\/[\w\-\.\/]+|[A-Za-z]:\\[\w\\\-\.]+)")
_GOAL_KW  = {"goal","objective","task","please","i want","i need",
             "find","generate","write","create","explain"}
_CONST_KW = {"must","should not","avoid","do not","never","always",
             "deadline","limit","constraint","requirement"}

def _infer_type(text: str) -> AtomType:
    tl = text.lower().strip()
    # MEMTIER episodic entries may appear as raw JSON in test/debug contexts.
    # Detect by MEMTIER-specific keys and route as TOOL_RESULT.
    if tl.startswith("{") and any(k in tl for k in ("cognitive_weight","checksum","session_id")):
        return AtomType.TOOL_RESULT
    if _URL_RE.search(text): return AtomType.URL
    if _PATH_RE.search(text) and ("/" in text or "\\" in text): return AtomType.FILE_PATH
    if any(k in tl for k in _GOAL_KW): return AtomType.USER_GOAL
    if any(k in tl for k in _CONST_KW): return AtomType.CONSTRAINT
    if tl.startswith("error") or "traceback" in tl: return AtomType.ERROR_TRACE
    if "step" in tl and ("next" in tl or "pending" in tl): return AtomType.PENDING_STEPS
    if "?" in text: return AtomType.OPEN_QUESTION
    if "format" in tl or "output" in tl or "json" in tl: return AtomType.FORMAT_REQUIREMENT
    if any(k in tl for k in ("password","api_key","secret","token")): return AtomType.CREDENTIAL
    return AtomType.PARTIAL_ANSWER

def _infer_security(text: str, source: str) -> tuple[SecurityLabel, int]:
    tl = text.lower()
    if any(k in tl for k in ("password","api_key","secret","token","credential")):
        return SecurityLabel.CREDENTIAL, 4
    if source == "web": return SecurityLabel.WEB_UNTRUSTED, 1
    if any(k in tl for k in ("/home/","c:\\users\\",".ssh","id_rsa")):
        return SecurityLabel.LOCAL_PRIVATE, 3
    return SecurityLabel.PUBLIC, 0

def decompose_context(context: str, source: str = "local") -> list[StateAtom]:
    chunks = [c.strip() for c in context.split("\n\n") if c.strip()]
    atoms = []
    for i, chunk in enumerate(chunks):
        atype = _infer_type(chunk)
        sec, pl = _infer_security(chunk, source)
        atoms.append(StateAtom(type=atype, content=chunk,
                               source_step=i, security_label=sec, pl_level=pl))
    return atoms
