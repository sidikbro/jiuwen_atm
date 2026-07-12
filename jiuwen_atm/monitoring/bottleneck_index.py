
"""Bottleneck Index: B_i = α·Q + β·C + γ·E + δ·H + ε·R + ζ·W

τ is calibrated as p95 of the first 50-task warmup window.
Mutation fires only after K=3 consecutive ticks above τ.
This prevents transient spikes from triggering unnecessary restructuring.
"""
from __future__ import annotations
import logging
import math
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Deque
import numpy as np

from jiuwen_atm import config
from jiuwen_atm.models import AgentMetrics, BottleneckReport


@dataclass
class IndexWeights:
    """Bottleneck Index signal weights. Defaults pulled from config/defaults.json
    (alpha=queue, beta=ctx thrash, gamma=tool err, delta=role entropy,
    eps=retry, zeta=cross-agent wait, eta=registry-miss, theta=permission-
    denied). eta/theta default to 0.0 -- they exist so an operator can opt in
    to weighting them, but contribute nothing until they do."""
    alpha: float = config.BI_WEIGHTS["alpha"]
    beta:  float = config.BI_WEIGHTS["beta"]
    gamma: float = config.BI_WEIGHTS["gamma"]
    delta: float = config.BI_WEIGHTS["delta"]
    eps:   float = config.BI_WEIGHTS["eps"]
    zeta:  float = config.BI_WEIGHTS["zeta"]
    eta:   float = field(default_factory=lambda: config.BI_WEIGHTS.get("eta", 0.0))
    theta: float = field(default_factory=lambda: config.BI_WEIGHTS.get("theta", 0.0))


@dataclass
class _AgentHistory:
    b_values: Deque[float] = field(default_factory=lambda: deque(maxlen=500))
    consecutive: int = 0
    warmup_done: bool = False
    tau_snapshot: float = 0.9      # baseline threshold, frozen at warmup completion


logger = logging.getLogger(__name__)


class BottleneckIndex:
    _MAX_Q = 20.0; _MAX_W = 10.0
    WARMUP_CV_MIN = 0.05   # min coeff-of-variation for a trustworthy warmup
    _MAX_H = math.log2(len({"io_fetch","compute","reasoning","file_op","code_exec","other"}))

    def __init__(self, weights: IndexWeights | None = None,
                 warmup_tasks: int = config.BI_WARMUP_TICKS,
                 trigger_k: int = config.BI_TRIGGER_K,
                 tau_pct: float = config.BI_TAU_PERCENTILE):
        self.w = weights or IndexWeights()
        self.warmup_tasks = warmup_tasks
        self.trigger_k = trigger_k
        self.tau_pct = tau_pct
        self._hist: dict[str, _AgentHistory] = defaultdict(_AgentHistory)

    def compute(self, m: AgentMetrics) -> float:
        w = self.w
        role_term = (w.delta * min(m.role_entropy / self._MAX_H, 1.0)
                     if self._MAX_H else 0.0)
        return (w.alpha * min(m.queue_depth / self._MAX_Q, 1.0)
                + w.beta  * min(m.context_thrash, 1.0)
                + w.gamma * m.tool_error_rate
                + role_term
                + w.eps   * m.retry_loop_rate
                + w.zeta  * min(m.cross_agent_wait / self._MAX_W, 1.0)
                + w.eta   * min(m.registry_miss_rate, 1.0)
                + w.theta * min(m.permission_denied_rate, 1.0))

    def record(self, agent_id: str, b: float) -> None:
        h = self._hist[agent_id]
        h.b_values.append(b)
        if len(h.b_values) >= self.warmup_tasks and not h.warmup_done:
            h.warmup_done = True
            # Freeze tau at p95 of warmup window. Sustained overload would
            # otherwise re-calibrate tau upward and prevent triggering.
            warm = list(h.b_values)
            h.tau_snapshot = float(np.percentile(warm, self.tau_pct))
            # Warmup-representativeness check: if the warmup window had almost
            # no variance, tau is calibrated against an unrealistically calm
            # baseline and will over-trigger under normal production load.
            warm_std = float(np.std(warm))
            warm_mean = float(np.mean(warm)) or 1e-9
            if warm_std / warm_mean < self.WARMUP_CV_MIN:
                logger.warning(
                    "Agent %s: warmup B_i had very low variance "
                    "(cv=%.3f < %.2f); tau=%.4f may be calibrated against an "
                    "unrealistically calm baseline and over-trigger under "
                    "normal load. Consider a longer or more representative "
                    "warmup.", agent_id, warm_std / warm_mean,
                    self.WARMUP_CV_MIN, h.tau_snapshot)

    def warmup_done(self, agent_id: str) -> bool:
        return self._hist[agent_id].warmup_done

    def tau(self, agent_id: str) -> float:
        return self._hist[agent_id].tau_snapshot

    def report(self, agent_id: str, b: float, tau: float,
               metrics: AgentMetrics | None = None) -> BottleneckReport:
        h = self._hist[agent_id]
        h.consecutive = h.consecutive + 1 if b > tau else 0
        should = h.warmup_done and h.consecutive >= self.trigger_k
        signals = []
        if metrics:
            if metrics.queue_depth/self._MAX_Q > 0.5: signals.append("high_queue_depth")
            if metrics.tool_error_rate > 0.3: signals.append("high_tool_error_rate")
            if metrics.role_entropy/self._MAX_H > 0.6: signals.append("high_role_entropy")
            if metrics.context_thrash > 0.5: signals.append("context_truncation")
            if metrics.retry_loop_rate > 0.3: signals.append("retry_loops")
            if metrics.cross_agent_wait/self._MAX_W > 0.5: signals.append("high_wait_time")
            if metrics.registry_miss_rate > 0.3: signals.append("high_registry_miss_rate")
            if metrics.permission_denied_rate > 0.3: signals.append("high_permission_denied_rate")
        return BottleneckReport(agent_id=agent_id, b_i=b, tau=tau,
                                dominant_signals=signals or ["unknown"],
                                consecutive_ticks_above_tau=h.consecutive,
                                should_mutate=should)

    def reset_consecutive(self, agent_id: str) -> None:
        self._hist[agent_id].consecutive = 0
