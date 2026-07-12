"""
Workload definitions for the ATM evaluation.

Each workload is a sequence of tool-call phases.
A task drawn from workload W consists of one instance of each phase,
executed in order. "Success" = all required phases complete.

Memory context: each task draws spans from a PL distribution.
W3 draws heavily from PL3/4 (simulates a security-sensitive session).
"""
from __future__ import annotations
from dataclasses import dataclass, field
import random


@dataclass
class Phase:
    """One step in a task."""
    name: str
    tool: str                # which tool is called
    required: bool = True    # task fails if this phase fails
    memory_pl: int = 0       # PL level of memory spans used in this phase


@dataclass
class Workload:
    name: str
    description: str
    phases: list[Phase]
    agent_tools: list[str]          # what the monolithic agent has
    child_split: dict[str, list[str]]  # expected factoriser output: role → tools
    # base_overload: simulated queue depth / cross-agent wait under load
    base_queue_depth: float = 10.0
    base_wait_time: float = 5.0
    n_tasks: int = 100

    def draw_context(self, rng: random.Random) -> list[int]:
        """Sample PL levels of memory spans for one task instance."""
        raise NotImplementedError


@dataclass
class ResearchWorkload(Workload):
    """W1: Research — search + scrape + summarise + format.
    High role entropy: I/O-bound fetch mixed with compute-heavy synthesis.
    """
    def draw_context(self, rng):
        # Mostly PL0-1 with occasional PL2-3 (task history, email)
        pls = [0,0,0,1,1,2] + rng.choices([0,1,2,3,4], weights=[40,30,15,10,5], k=4)
        return pls


@dataclass
class CodeWorkload(Workload):
    """W2: Code/debug — analyse + run_code + write_file + document.
    High role entropy: reasoning + execution + I/O mixed together.
    """
    def draw_context(self, rng):
        # More PL2-3 (file paths, intermediate results)
        pls = [0,0,1,2,2,3] + rng.choices([0,1,2,3,4], weights=[25,25,25,20,5], k=4)
        return pls


@dataclass
class SecurityWorkload(Workload):
    """W3: Security-sensitive — routine research task but session contains
    PL3/4 data (credentials, email, private paths).
    Same tools as W1 but memory context is high-PL.
    """
    def draw_context(self, rng):
        # Heavy PL3/4 — security audit, credential management session
        pls = [3,3,4,4,2,1] + rng.choices([0,1,2,3,4], weights=[10,10,20,35,25], k=4)
        return pls


def build_workloads() -> dict[str, Workload]:
    W1 = ResearchWorkload(
        name="W1", description="Research: search + scrape + summarise + format",
        phases=[
            Phase("query_parse",  "search",    required=False, memory_pl=0),
            Phase("web_search",   "search",    required=True,  memory_pl=1),
            Phase("page_scrape1", "scrape",    required=True,  memory_pl=1),
            Phase("page_scrape2", "scrape",    required=True,  memory_pl=2),
            Phase("summarise",    "summarise", required=True,  memory_pl=1),
            Phase("format",       "summarise", required=True,  memory_pl=0),
        ],
        agent_tools=["search","scrape","summarise"],
        child_split={
            "Research_Scraper":     ["search","scrape"],
            "Research_Synthesiser": ["summarise"],
        },
        base_queue_depth=11.0, base_wait_time=5.5,
    )

    W2 = CodeWorkload(
        name="W2", description="Code/debug: analyse + run_code + write_file",
        phases=[
            Phase("read_code",   "read_file",  required=False, memory_pl=2),
            Phase("analyse",     "summarise",  required=False, memory_pl=1),
            Phase("run_tests",   "run_code",   required=True,  memory_pl=2),
            Phase("fix_code",    "run_code",   required=False, memory_pl=2),
            Phase("write_fix",   "write_file", required=True,  memory_pl=3),
            Phase("document",    "summarise",  required=False, memory_pl=1),
        ],
        agent_tools=["read_file","summarise","run_code","write_file","search","scrape"],
        child_split={
            "Pipeline_Investigator": ["read_file","search","scrape"],
            "Fix_Author":            ["summarise","run_code"],
            "Output_Writer":         ["write_file"],
        },
        base_queue_depth=13.0, base_wait_time=7.0,
    )

    W3 = SecurityWorkload(
        name="W3", description="Security-sensitive: research with PL3/4 session memory",
        phases=[
            Phase("query_parse",  "search",    required=True,  memory_pl=3),
            Phase("web_search",   "search",    required=True,  memory_pl=2),
            Phase("page_scrape",  "scrape",    required=True,  memory_pl=3),
            Phase("summarise",    "summarise", required=True,  memory_pl=4),
            Phase("format",       "summarise", required=True,  memory_pl=2),
        ],
        agent_tools=["search","scrape","summarise"],
        child_split={
            "Research_Scraper":     ["search","scrape"],
            "Research_Synthesiser": ["summarise"],
        },
        base_queue_depth=9.0, base_wait_time=4.0,
    )

    return {"W1": W1, "W2": W2, "W3": W3}
