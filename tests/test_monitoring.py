"""Tests for bottleneck index and telemetry."""
import pytest
from jiuwen_atm.monitoring.bottleneck_index import BottleneckIndex
from jiuwen_atm.monitoring.telemetry import AgentTelemetry
from jiuwen_atm.monitoring.event_log import InMemoryEventLog
from jiuwen_atm.models import AgentMetrics


def overloaded() -> AgentMetrics:
    return AgentMetrics("a", queue_depth=15, context_thrash=0.6,
                        tool_error_rate=0.35, role_entropy=1.8,
                        retry_loop_rate=0.4, cross_agent_wait=6.0)


class TestBottleneckIndex:
    def test_compute_bounded(self):
        bi = BottleneckIndex()
        assert 0.0 <= bi.compute(overloaded()) <= 1.5

    def test_warmup_prevents_mutation(self):
        bi = BottleneckIndex(warmup_tasks=5, trigger_k=1)
        m = overloaded()
        for i in range(4):
            bi.record("a", bi.compute(m))
        assert not bi.warmup_done("a")
        report = bi.report("a", 0.9, 0.5, m)
        assert not report.should_mutate

    def test_mutation_fires_after_k_consecutive_ticks(self):
        bi = BottleneckIndex(warmup_tasks=3, trigger_k=2)
        m = overloaded()
        for _ in range(3):
            b = bi.compute(m); bi.record("a", b)
        assert bi.warmup_done("a")
        tau = bi.tau("a")
        for _ in range(2):
            bi.record("a", tau + 0.1)
            report = bi.report("a", tau + 0.1, tau, m)
        assert report.should_mutate

    def test_reset_stops_mutation(self):
        bi = BottleneckIndex(warmup_tasks=3, trigger_k=2)
        m = overloaded()
        for _ in range(3): b = bi.compute(m); bi.record("a", b)
        tau = bi.tau("a")
        for _ in range(2): bi.record("a", tau+0.1); bi.report("a", tau+0.1, tau)
        bi.reset_consecutive("a")
        report = bi.report("a", tau+0.1, tau)
        assert not report.should_mutate

    def test_high_role_entropy_in_dominant_signals(self):
        bi = BottleneckIndex(warmup_tasks=3, trigger_k=1)
        m = AgentMetrics("a", role_entropy=2.0)
        for _ in range(3): b = bi.compute(m); bi.record("a", b)
        report = bi.report("a", bi.compute(m), bi.tau("a"), m)
        assert "high_role_entropy" in report.dominant_signals


class TestTelemetry:
    def test_record_and_snapshot(self):
        t = AgentTelemetry()
        for _ in range(5):
            t.record_tool_call("a", "search", success=False)
        m = t.snapshot("a")
        assert m.tool_error_rate == 1.0

    def test_role_entropy_increases_with_diversity(self):
        t = AgentTelemetry()
        t.record_tool_call("a", "search", success=True)
        m1 = t.snapshot("a")
        t.record_tool_call("a", "run_code", success=True)
        t.record_tool_call("a", "write_file", success=True)
        m2 = t.snapshot("a")
        assert m2.role_entropy > m1.role_entropy


class TestSignalCoverage:
    """Regression tests: every one of the six BI signals must contribute.
    Guards against the operator-precedence bug that silently dropped the
    retry (eps) and cross_agent_wait (zeta) terms."""

    def _metric(self, **kw):
        from jiuwen_atm.models import AgentMetrics
        base = dict(agent_id="a", queue_depth=0, context_thrash=0.0,
                    tool_error_rate=0.0, role_entropy=0.0,
                    retry_loop_rate=0.0, cross_agent_wait=0.0, tick=0)
        base.update(kw)
        return AgentMetrics(**base)

    def test_queue_signal_contributes(self):
        from jiuwen_atm.monitoring.bottleneck_index import BottleneckIndex
        bi = BottleneckIndex()
        assert bi.compute(self._metric(queue_depth=20)) > 0

    def test_context_thrash_signal_contributes(self):
        from jiuwen_atm.monitoring.bottleneck_index import BottleneckIndex
        bi = BottleneckIndex()
        assert bi.compute(self._metric(context_thrash=1.0)) > 0

    def test_tool_error_signal_contributes(self):
        from jiuwen_atm.monitoring.bottleneck_index import BottleneckIndex
        bi = BottleneckIndex()
        assert bi.compute(self._metric(tool_error_rate=1.0)) > 0

    def test_role_entropy_signal_contributes(self):
        from jiuwen_atm.monitoring.bottleneck_index import BottleneckIndex
        bi = BottleneckIndex()
        assert bi.compute(self._metric(role_entropy=2.0)) > 0

    def test_retry_signal_contributes(self):
        """Regression: eps term was dropped by ternary precedence bug."""
        from jiuwen_atm.monitoring.bottleneck_index import BottleneckIndex
        bi = BottleneckIndex()
        assert bi.compute(self._metric(retry_loop_rate=1.0)) > 0

    def test_cross_agent_wait_signal_contributes(self):
        """Regression: zeta term was dropped by ternary precedence bug."""
        from jiuwen_atm.monitoring.bottleneck_index import BottleneckIndex
        bi = BottleneckIndex()
        assert bi.compute(self._metric(cross_agent_wait=10.0)) > 0

    def test_new_signals_default_to_zero_weight_no_behavior_change(self):
        """registry_miss_rate/permission_denied_rate must contribute nothing
        to B_i unless an operator explicitly raises eta/theta -- otherwise
        every existing deployment's behavior would silently change."""
        from jiuwen_atm.monitoring.bottleneck_index import BottleneckIndex
        bi = BottleneckIndex()
        assert bi.w.eta == 0.0
        assert bi.w.theta == 0.0
        baseline = bi.compute(self._metric())
        with_new_signals = bi.compute(self._metric(registry_miss_rate=1.0,
                                                    permission_denied_rate=1.0))
        assert with_new_signals == baseline

    def test_registry_miss_signal_contributes_once_weighted(self):
        from jiuwen_atm.monitoring.bottleneck_index import BottleneckIndex, IndexWeights
        bi = BottleneckIndex(weights=IndexWeights(eta=0.2))
        assert bi.compute(self._metric(registry_miss_rate=1.0)) > 0

    def test_permission_denied_signal_contributes_once_weighted(self):
        from jiuwen_atm.monitoring.bottleneck_index import BottleneckIndex, IndexWeights
        bi = BottleneckIndex(weights=IndexWeights(theta=0.2))
        assert bi.compute(self._metric(permission_denied_rate=1.0)) > 0

    def test_all_six_signals_sum(self):
        """Full-overload metric should sum close to the total weight mass."""
        from jiuwen_atm.monitoring.bottleneck_index import BottleneckIndex
        bi = BottleneckIndex()
        m = self._metric(queue_depth=20, context_thrash=1.0, tool_error_rate=1.0,
                         role_entropy=bi._MAX_H, retry_loop_rate=1.0,
                         cross_agent_wait=10.0)
        b = bi.compute(m)
        w = bi.w
        expected = w.alpha + w.beta + w.gamma + w.delta + w.eps + w.zeta
        assert abs(b - expected) < 1e-9, f"got {b}, expected {expected}"


class TestFalsePositiveRate:
    """Closes the FP-rate gap: normal (non-overload) load must not trigger,
    even after warmup calibrates tau. Complements the existing tests that
    only verify triggering UNDER overload."""

    def _bi(self):
        from jiuwen_atm.monitoring.bottleneck_index import BottleneckIndex
        return BottleneckIndex(warmup_tasks=20, trigger_k=3)

    def _metric(self, **kw):
        from jiuwen_atm.models import AgentMetrics
        base = dict(agent_id="a", queue_depth=2, context_thrash=0.05,
                    tool_error_rate=0.02, role_entropy=0.5,
                    retry_loop_rate=0.02, cross_agent_wait=0.5, tick=0)
        base.update(kw)
        return AgentMetrics(**base)

    def test_steady_normal_load_does_not_trigger(self):
        import random
        bi = self._bi()
        rng = random.Random(0)
        # Warmup with mild, realistic variance (not a flat baseline)
        for _ in range(20):
            m = self._metric(queue_depth=2 + rng.randint(0, 2),
                             tool_error_rate=0.02 + rng.random() * 0.05)
            bi.record("a", bi.compute(m))
        tau = bi.tau("a")
        # Now feed 30 ticks of the SAME normal load — should never sustain-trigger
        triggers = 0
        for _ in range(30):
            m = self._metric(queue_depth=2 + rng.randint(0, 2),
                             tool_error_rate=0.02 + rng.random() * 0.05)
            b = bi.compute(m)
            bi.record("a", b)
            r = bi.report("a", b, tau, m)
            if r.should_mutate:
                triggers += 1
        assert triggers == 0, f"normal load falsely triggered {triggers} times (tau={tau:.4f})"

    def test_single_spike_does_not_trigger(self):
        """One overload tick surrounded by normal load must not trigger
        (K=3 sustain rejects transients)."""
        bi = self._bi()
        for _ in range(20):
            bi.record("a", bi.compute(self._metric()))
        tau = bi.tau("a")
        # normal, normal, SPIKE, normal — consecutive should never reach 3
        seq = [self._metric(), self._metric(),
               self._metric(queue_depth=20, tool_error_rate=0.9, role_entropy=2.5),
               self._metric(), self._metric()]
        fired = False
        for m in seq:
            b = bi.compute(m)
            r = bi.report("a", b, tau, m)
            fired = fired or r.should_mutate
        assert not fired, "a single transient spike should not trigger mutation"
