"""Monte Carlo topology selection.

Single-shot factorisation is not reliably better than a random split (see the
A1-vs-A2 ablation). Monte Carlo selection sidesteps that: instead of trusting
one proposal, generate a diverse pool of K candidate topologies, shadow-evaluate
each on the same held-out tasks (paired comparison), and commit the empirical
winner.

Property: best-of-K is >= any single candidate in expectation. If the candidate
pool contains *any* good topology, paired selection finds it. The random split
is included as a candidate on purpose — the ablation shows it is competitive,
so an honest selector lets it win when it does.

This module is policy-agnostic: candidates are (label, split) pairs and the
caller supplies a `score_fn(split) -> float`. In production the score_fn runs
the candidate in shadow over W tasks; in tests it can be a deterministic mock.
"""
from __future__ import annotations

import logging
import random
from dataclasses import dataclass, field
from typing import Callable

logger = logging.getLogger(__name__)

# A split maps a role name to the list of tools that role owns.
Split = dict[str, list[str]]


@dataclass
class Candidate:
    label: str
    split: Split
    score: float = 0.0
    diversity: float = 0.0


@dataclass
class SelectionResult:
    winner: Candidate
    candidates: list[Candidate] = field(default_factory=list)
    pool_diversity: float = 0.0          # mean pairwise distance of the pool
    beat_incumbent: bool = False
    reason: str = ""


def _random_split(tools: list[str], rng: random.Random, label: str) -> Split:
    tl = list(tools)
    rng.shuffle(tl)
    mid = max(1, len(tl) // 2)
    return {f"{label}_1": tl[:mid], f"{label}_2": tl[mid:]}


def _split_signature(split: Split) -> frozenset[frozenset[str]]:
    """Order-independent signature of a split, for diversity measurement."""
    return frozenset(frozenset(tools) for tools in split.values())


def _pairwise_distance(a: Split, b: Split) -> float:
    """Jaccard distance between two splits' tool-grouping signatures (0..1)."""
    sa, sb = _split_signature(a), _split_signature(b)
    inter = len(sa & sb)
    union = len(sa | sb)
    return 1.0 - (inter / union if union else 1.0)


class MonteCarloTopologySelector:
    """Generates a diverse candidate pool and selects the empirical best.

    num_candidates bounds the pool size (caps shadow-evaluation cost).
    include_random forces a random split into the pool (honest baseline).
    """

    def __init__(self, num_candidates: int = 4, include_random: bool = True,
                 rng_seed: int | None = None):
        self.k = max(1, num_candidates)
        self.include_random = include_random
        self._rng = random.Random(rng_seed)

    def generate_candidates(self, tools: list[str],
                            factoriser_splits: list[Split] | None = None,
                            heuristic_split: Split | None = None) -> list[Candidate]:
        """Assemble up to k diverse candidates from the supplied sources plus
        random fills. `factoriser_splits` are stochastic proposals (e.g. the
        factoriser sampled at temperature); `heuristic_split` is an optional
        rule-based split."""
        cands: list[Candidate] = []
        seen: set = set()

        def _add(label: str, split: Split) -> None:
            sig = _split_signature(split)
            if sig in seen:
                return                       # dedupe identical splits
            seen.add(sig)
            cands.append(Candidate(label=label, split=split))

        for i, fs in enumerate(factoriser_splits or []):
            _add(f"factoriser_{i}", fs)
        if heuristic_split:
            _add("heuristic", heuristic_split)
        if self.include_random:
            _add("random", _random_split(tools, self._rng, "rand"))
        # Fill remaining slots with additional random splits (diversity).
        attempts = 0
        while len(cands) < self.k and attempts < self.k * 4:
            _add(f"random_{len(cands)}", _random_split(tools, self._rng, "rand"))
            attempts += 1

        cands = cands[: self.k]
        self._annotate_diversity(cands)
        return cands

    @staticmethod
    def _annotate_diversity(cands: list[Candidate]) -> None:
        for c in cands:
            others = [o for o in cands if o is not c]
            c.diversity = (sum(_pairwise_distance(c.split, o.split) for o in others)
                           / len(others)) if others else 0.0

    def select(self, candidates: list[Candidate],
               score_fn: Callable[[Split], float],
               incumbent_score: float | None = None) -> SelectionResult:
        """Score every candidate (paired evaluation is the caller's job inside
        score_fn) and return the argmax. Commit only if the winner beats the
        incumbent (when provided)."""
        if not candidates:
            raise ValueError("no candidates to select from")
        for c in candidates:
            c.score = score_fn(c.split)
        winner = max(candidates, key=lambda c: c.score)
        pool_div = (sum(c.diversity for c in candidates) / len(candidates))

        beat = True
        reason = f"selected {winner.label} (score={winner.score:.3f})"
        if incumbent_score is not None and winner.score <= incumbent_score:
            beat = False
            reason = (f"best candidate {winner.label} score={winner.score:.3f} "
                      f"<= incumbent {incumbent_score:.3f}; keep incumbent")

        if pool_div < 0.05:
            logger.warning("Candidate pool diversity is low (%.3f); best-of-K "
                           "collapses toward single-shot. Increase temperature "
                           "or candidate count.", pool_div)

        return SelectionResult(winner=winner, candidates=candidates,
                               pool_diversity=pool_div, beat_incumbent=beat,
                               reason=reason)
