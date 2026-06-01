"""Append-only structured event log.

Maps to openjiuwen's logging pattern but is self-contained.
In production, replace InMemoryEventLog with a JSONL-backed or DB-backed
implementation to persist records across sessions.
"""
from __future__ import annotations
import json, time, threading, uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any


@dataclass
class LogEntry:
    event_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    event_type: str = ""
    timestamp: float = field(default_factory=time.time)
    agent_id: str = ""
    data: dict[str, Any] = field(default_factory=dict)


class EventLog(ABC):
    @abstractmethod
    def record(self, event_type: str, agent_id: str = "", **data) -> LogEntry: ...
    @abstractmethod
    def query(self, agent_id: str = "", event_type: str = "",
              since: float = 0.0) -> list[LogEntry]: ...


class InMemoryEventLog(EventLog):
    def __init__(self):
        self._entries: list[LogEntry] = []
        self._lock = threading.Lock()

    def record(self, event_type, agent_id="", **data):
        e = LogEntry(event_type=event_type, agent_id=agent_id, data=data)
        with self._lock: self._entries.append(e)
        return e

    def query(self, agent_id="", event_type="", since=0.0):
        with self._lock: entries = list(self._entries)
        return [e for e in entries
                if (not agent_id or e.agent_id == agent_id)
                and (not event_type or e.event_type == event_type)
                and e.timestamp >= since]

    def clear(self): 
        with self._lock: self._entries.clear()

    @property
    def count(self): return len(self._entries)


class FileEventLog(EventLog):
    """JSONL-backed log — one JSON object per line. Thread-safe."""
    def __init__(self, path: str | Path):
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def record(self, event_type, agent_id="", **data):
        e = LogEntry(event_type=event_type, agent_id=agent_id, data=data)
        with self._lock:
            with self._path.open("a") as f:
                f.write(json.dumps(asdict(e)) + "\n")
        return e

    def query(self, agent_id="", event_type="", since=0.0):
        if not self._path.exists(): return []
        results = []
        with self._lock:
            with self._path.open() as f:
                for line in f:
                    try:
                        d = json.loads(line); e = LogEntry(**d)
                        if ((not agent_id or e.agent_id == agent_id)
                                and (not event_type or e.event_type == event_type)
                                and e.timestamp >= since):
                            results.append(e)
                    except Exception: continue
        return results
