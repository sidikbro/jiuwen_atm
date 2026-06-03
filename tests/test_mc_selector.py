"""Tests for Monte Carlo topology selection — the best-of-K property,
candidate diversity, dedup, and incumbent gating. No LLM required."""
import random

from jiuwen_atm.topology.mc_selector import (
    MonteCarloTopologySelector, Candidate, _pairwise_distance,
)

TOOLS = ["search", "scrape", "summarise", "run_code", "write_file", "analyse"]


class TestCandidateGeneration:
    def test_generates_k_candidates(self):
        sel = MonteCarloTopologySelector(num_candidates=4, rng_seed=0)
        cands = sel.generate_candidates(TOOLS)
        assert len(cands) == 4

    def test_includes_random_when_asked(self):
        sel = MonteCarloTopologySelector(num_candidates=3, include_random=True, rng_seed=0)
        cands = sel.generate_candidates(TOOLS)
        assert any(c.label.startswith("random") for c in cands)

    def test_dedupes_identical_splits(self):
        sel = MonteCarloTopologySelector(num_candidates=5, include_random=False, rng_seed=0)
        same = {"a": ["search", "scrape"], "b": ["run_code"]}
        cands = sel.generate_candidates(TOOLS, factoriser_splits=[same, same, same])
        # three identical factoriser splits collapse to one; rest are random fills
        fac = [c for c in cands if c.label.startswith("factoriser")]
        assert len(fac) == 1

    def test_factoriser_split_is_included(self):
        sel = MonteCarloTopologySelector(num_candidates=4, rng_seed=0)
        fs = {"reader": ["search", "scrape"], "writer": ["write_file", "run_code"]}
        cands = sel.generate_candidates(TOOLS, factoriser_splits=[fs])
        sigs = [frozenset(frozenset(t) for t in c.split.values()) for c in cands]
        target = frozenset(frozenset(t) for t in fs.values())
        assert target in sigs


class TestBestOfK:
    """The core property: best-of-K >= any single candidate."""

    def test_selects_argmax(self):
        sel = MonteCarloTopologySelector(num_candidates=3, rng_seed=1)
        cands = [
            Candidate(label="a", split={"x": ["search"]}),
            Candidate(label="b", split={"y": ["scrape"]}),
            Candidate(label="c", split={"z": ["run_code"]}),
        ]
        scores = {"a": 0.4, "b": 0.9, "c": 0.6}
        res = sel.select(cands, score_fn=lambda s: scores[
            "a" if "search" in str(s) else "b" if "scrape" in str(s) else "c"])
        assert res.winner.label == "b"
        assert res.winner.score == 0.9

    def test_best_of_k_ge_single_shot(self):
        """Over many random score draws, best-of-K's selected score is always
        >= the score of any fixed single candidate (here: the first)."""
        rng = random.Random(7)
        wins, single_better = 0, 0
        for _ in range(200):
            sel = MonteCarloTopologySelector(num_candidates=4, rng_seed=rng.randint(0, 1<<30))
            cands = sel.generate_candidates(TOOLS)
            draw = {c.label: rng.random() for c in cands}
            res = sel.select(cands, score_fn=lambda s, _d=draw, _c=cands:
                             _d[next(c.label for c in _c if c.split == s)])
            single = cands[0].score  # a fixed "single-shot" choice
            if res.winner.score >= single:
                wins += 1
            if single > res.winner.score:
                single_better += 1
        assert single_better == 0, "single-shot beat best-of-K — impossible"
        assert wins == 200

    def test_incumbent_gating(self):
        sel = MonteCarloTopologySelector(num_candidates=2, rng_seed=2)
        cands = [Candidate(label="a", split={"x": ["search"]}),
                 Candidate(label="b", split={"y": ["scrape"]})]
        # best candidate scores 0.5; incumbent is 0.8 → keep incumbent
        res = sel.select(cands, score_fn=lambda s: 0.5, incumbent_score=0.8)
        assert res.beat_incumbent is False
        # best candidate scores 0.9; incumbent 0.8 → commit
        res2 = sel.select(cands, score_fn=lambda s: 0.9, incumbent_score=0.8)
        assert res2.beat_incumbent is True


class TestDiversity:
    def test_identical_splits_zero_distance(self):
        s = {"a": ["search", "scrape"]}
        assert _pairwise_distance(s, s) == 0.0

    def test_disjoint_splits_high_distance(self):
        a = {"r": ["search", "scrape"], "w": ["run_code"]}
        b = {"r": ["analyse"], "w": ["write_file", "summarise"]}
        assert _pairwise_distance(a, b) > 0.5

    def test_low_diversity_pool_warns(self, caplog):
        import logging
        sel = MonteCarloTopologySelector(num_candidates=2, include_random=False, rng_seed=3)
        same = {"a": ["search"], "b": ["scrape"]}
        cands = [Candidate(label="x", split=same), Candidate(label="y", split=same)]
        sel._annotate_diversity(cands)
        with caplog.at_level(logging.WARNING):
            sel.select(cands, score_fn=lambda s: 0.5)
        assert any("diversity" in r.message for r in caplog.records)
