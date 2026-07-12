"""Shared data types used across all JiuwenSwarm ATM modules.

Design note: We keep our own types rather than importing from openjiuwen
so the package stays testable without a full openjiuwen installation.
In the live integration, these map 1-to-1 to their openjiuwen equivalents.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import Any
import time, uuid


# ── Agent ────────────────────────────────────────────────────────────────────

@dataclass
class Agent:
    agent_id: str
    system_prompt: str
    tools: list[str]
    memory_scope: list[str]
    trust_level: str = "standard"
    agent_type: str = "worker"   # "worker" | "coordinator_node"
    sub_agents: list[str] = field(default_factory=list)
    routing_policy: str | None = None


# ── Tool call ────────────────────────────────────────────────────────────────

class FailureTier(Enum):
    SOFT = "soft"   # transient (network, timeout) → standard retry
    HARD = "hard"   # semantic (bad args, parse fail) → repair rail


@dataclass
class ToolCallTrace:
    """Snapshot of one tool call passed through the repair rail."""
    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    agent_id: str = ""
    tool_name: str = ""
    tool_schema: dict[str, Any] = field(default_factory=dict)
    original_args: dict[str, Any] = field(default_factory=dict)
    exception_type: str = ""
    exception_summary: str = ""
    repaired_args: dict[str, Any] | None = None
    repair_confidence: float = 0.0
    timestamp: float = field(default_factory=time.time)


# ── Privacy ──────────────────────────────────────────────────────────────────

class PLLevel(IntEnum):
    PUBLIC       = 0
    SESSION_LOW  = 1   # user preferences, themes
    SESSION_MID  = 2   # task history, search history
    SESSION_HIGH = 3   # email, phone, file paths, PII
    RESTRICTED   = 4   # credentials, keys, passwords


@dataclass
class MemorySpan:
    span_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    content: str = ""
    pl_level: PLLevel = PLLevel.PUBLIC
    source: str = "local"   # "local" | "web" | "team_memory"


# ── Metrics ──────────────────────────────────────────────────────────────────

@dataclass
class AgentMetrics:
    agent_id: str
    queue_depth: float = 0.0
    context_thrash: float = 0.0
    tool_error_rate: float = 0.0
    role_entropy: float = 0.0
    retry_loop_rate: float = 0.0
    cross_agent_wait: float = 0.0
    # Split out of tool_error_rate so a registry-miss or a permission-denial
    # isn't scored the same as a genuinely overloaded worker. Default 0.0 and
    # BI_WEIGHTS eta/theta default 0.0 too -- additive, opt-in, zero behavior
    # change for anyone not explicitly recording/weighting them.
    registry_miss_rate: float = 0.0
    permission_denied_rate: float = 0.0
    tick: int = 0


@dataclass
class BottleneckReport:
    agent_id: str
    b_i: float
    tau: float
    dominant_signals: list[str]
    consecutive_ticks_above_tau: int
    should_mutate: bool

    def summary(self) -> str:
        return (f"agent={self.agent_id} B_i={self.b_i:.3f} tau={self.tau:.3f} "
                f"signals={self.dominant_signals} k={self.consecutive_ticks_above_tau}")


# ── Shadow mode ───────────────────────────────────────────────────────────────

class ShadowMode(Enum):
    OBSERVE_ONLY  = "observe_only"
    SHADOW_MUTATE = "shadow_mutate"
    LIVE_MUTATE   = "live_mutate"
