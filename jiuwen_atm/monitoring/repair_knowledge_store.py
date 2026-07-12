"""Durable, cross-session (failure-signature -> confirmed fix) store.

ToolRepairRail's ``_recent_success`` ring (tool_repair_rail.py) is in-memory
only -- every process restart forgets every fix ATM ever learned, so repair
quality never compounds over time and every occurrence of the same failure
re-derives its fix from scratch via an LLM call. This store persists that
knowledge to a JSON file so it survives restarts, and lets a repair rail
check "have I already solved exactly this before?" before spending an LLM
call on it.

Signature is deliberately coarse (tool name + failure tier + sorted arg
keys, or tool name + tier + requested name for reference-miss lookups) --
it is meant to catch "the same shape of failure happened again", not to
paper over genuinely different problems.

Safety notes:
  - All I/O is wrapped so a corrupt/missing/unwritable file degrades to
    "empty store" rather than raising into the caller's hook.
  - Writes are atomic (write to a temp file, then os.replace) so a crash
    mid-write can't corrupt the store for the next run.
"""
from __future__ import annotations
import json
import logging
import os
import tempfile
import threading
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

from jiuwen_atm import config

logger = logging.getLogger(__name__)


@dataclass
class KnowledgeEntry:
    fix: dict[str, Any]
    confidence: float
    uses: int = 1
    last_used: float = field(default_factory=time.time)


def make_signature(tool_name: str, tier: str, *parts: str) -> str:
    """Build a stable signature string. ``parts`` are extra distinguishing
    tokens (e.g. sorted arg keys, or the originally-requested reference
    name) -- callers decide what makes two failures "the same shape"."""
    return "|".join([tool_name or "", tier or "", *[p or "" for p in parts]])


class RepairKnowledgeStore:
    """JSON-file-backed. Safe to construct even if the path is unwritable --
    every method degrades to a no-op/empty result rather than raising."""

    def __init__(self, path: str | Path | None = None,
                 max_entries_per_signature: int | None = None):
        self._path = Path(path or config.REPAIR_KNOWLEDGE_STORE_PATH)
        self._max_per_sig = (max_entries_per_signature
                             if max_entries_per_signature is not None
                             else config.REPAIR_KNOWLEDGE_STORE_MAX_ENTRIES_PER_SIGNATURE)
        self._lock = threading.Lock()
        self._data: dict[str, list[dict]] = self._load()

    def _load(self) -> dict[str, list[dict]]:
        try:
            if self._path.exists():
                with self._path.open("r", encoding="utf-8") as f:
                    raw = json.load(f)
                if isinstance(raw, dict):
                    return raw
        except Exception as e:
            logger.warning("[ATM] repair knowledge store unreadable (%s); "
                           "starting empty: %s", self._path, e)
        return {}

    def _save(self) -> None:
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_path = tempfile.mkstemp(
                dir=str(self._path.parent) or ".", prefix=".atm_rks_", suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(self._data, f)
                os.replace(tmp_path, self._path)
            finally:
                if os.path.exists(tmp_path):
                    try:
                        os.remove(tmp_path)
                    except OSError:
                        pass
        except Exception as e:
            logger.warning("[ATM] repair knowledge store write failed "
                           "(continuing without persistence): %s", e)

    def remember(self, signature: str, fix: dict[str, Any], confidence: float) -> None:
        with self._lock:
            entries = self._data.setdefault(signature, [])
            entries.insert(0, asdict(KnowledgeEntry(fix=fix, confidence=confidence)))
            del entries[self._max_per_sig:]
            self._save()

    def recall(self, signature: str) -> KnowledgeEntry | None:
        """Best (highest-confidence, most-recently-used) known fix for this
        signature, or None if nothing is known yet."""
        with self._lock:
            entries = self._data.get(signature) or []
        if not entries:
            return None
        best = max(entries, key=lambda e: (e.get("confidence", 0.0), e.get("uses", 0)))
        return KnowledgeEntry(**best)

    def record_use(self, signature: str) -> None:
        """Bump usage count on the recalled entry (call after a recalled fix
        is applied and the retry succeeds)."""
        with self._lock:
            entries = self._data.get(signature) or []
            if entries:
                entries[0]["uses"] = entries[0].get("uses", 1) + 1
                entries[0]["last_used"] = time.time()
                self._save()

    @property
    def signature_count(self) -> int:
        return len(self._data)
