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
