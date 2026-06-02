"""Bounded Isolated Repair (BIR) — a general safety contract for online healing.

A BIR operation attempts to fix a localised failure *within the current task*,
without a shadow-validation window. It is safe to run online because it
satisfies four properties:

  1. Isolated context  — the repair sees only a minimal, local context
                          (the failed operation + its spec + the error),
                          never the full agent session. This bounds both the
                          token cost and the prompt-injection surface.
  2. Bounded cost      — capped tokens, capped retries (no unbounded loops).
  3. Confidence-gated  — the proposed fix is applied only if the model's
                          self-reported confidence clears a threshold AND any
                          structural validator (e.g. JSON schema) passes.
  4. Fail-equal-to-baseline — if the gate fails, the operation fails exactly
                          as it would have without the rail. A bad repair
                          never makes things worse than no repair.

ToolRepairRail is the canonical instance (repairing tool-call arguments).
Other candidate instances: structured-output repair, routing repair,
plan-step repair. Each inherits this contract.

This module defines the abstract contract; concrete rails implement
`build_isolated_context`, `propose`, and `validate`.
"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

logger = logging.getLogger(__name__)

TProposal = TypeVar("TProposal")


@dataclass
class RepairContext:
    """The minimal, isolated context for a repair attempt. Deliberately does
    NOT include the agent session — only the local failure."""
    operation: str                      # e.g. tool name, or "structured_output"
    spec: dict[str, Any] = field(default_factory=dict)   # schema / contract
    failed_input: Any = None            # the input that failed
    error_type: str = ""
    error_summary: str = ""
    examples: list[dict] = field(default_factory=list)   # recent successes (context-aware)


@dataclass
class RepairOutcome(Generic[TProposal]):
    applied: bool
    proposal: TProposal | None = None
    confidence: float = 0.0
    reason: str = ""


class BoundedIsolatedRepair(ABC, Generic[TProposal]):
    """Abstract BIR operation. Subclasses implement the three hooks; this base
    enforces the confidence-gate + fail-safe contract in `attempt()`."""

    def __init__(self, confidence_threshold: float, max_tokens: int):
        self._threshold = confidence_threshold
        self._max_tokens = max_tokens

    @abstractmethod
    def build_isolated_context(self, *args, **kwargs) -> RepairContext:
        """Assemble the minimal local context. MUST NOT include session state."""

    @abstractmethod
    def propose(self, rc: RepairContext) -> tuple[TProposal | None, float, str]:
        """Bounded model call. Returns (proposal, confidence, explanation)."""

    @abstractmethod
    def validate(self, rc: RepairContext, proposal: TProposal) -> bool:
        """Structural validation (e.g. schema). Returns True if the proposal
        is structurally acceptable."""

    def attempt(self, rc: RepairContext,
                threshold: float | None = None) -> RepairOutcome[TProposal]:
        """Run the full BIR contract. `threshold` overrides the instance
        default (used to demand stronger evidence for UNKNOWN failures)."""
        gate = threshold if threshold is not None else self._threshold
        proposal, confidence, explanation = self.propose(rc)
        if proposal is None:
            return RepairOutcome(applied=False, reason="no_proposal")
        if confidence < gate:
            return RepairOutcome(applied=False, confidence=confidence,
                                 reason=f"confidence {confidence:.2f} < {gate:.2f}")
        if not self.validate(rc, proposal):
            return RepairOutcome(applied=False, confidence=confidence,
                                 reason="failed_structural_validation")
        return RepairOutcome(applied=True, proposal=proposal,
                             confidence=confidence, reason=explanation)
