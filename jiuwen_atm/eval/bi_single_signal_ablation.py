"""Single-signal ablation: which BI signal is load-bearing?

The standard overload trace drives all six signals at once, so it proves the
trigger fires under broad overload but says nothing about which signal carries
the weight. This script drives each signal in isolation (everything else at
clean baseline) and reports the resulting B_i and how far it clears a
representative tau.

Run:  python -m jiuwen_atm.eval.bi_single_signal_ablation
"""
from __future__ import annotations

import json

from jiuwen_atm.monitoring.bottleneck_index import BottleneckIndex
from jiuwen_atm.models import AgentMetrics


def _clean(**kw):
    base = dict(agent_id="a", queue_depth=2, context_thrash=0.02,
                tool_error_rate=0.0, role_entropy=0.3,
                retry_loop_rate=0.0, cross_agent_wait=0.5, tick=0)
    base.update(kw)
    return AgentMetrics(**base)


# Each signal driven to its high end, one at a time.
SIGNALS = {
    "queue_depth":      dict(queue_depth=20),
    "context_thrash":   dict(context_thrash=1.0),
    "tool_error_rate":  dict(tool_error_rate=1.0),
    "role_entropy":     dict(role_entropy=2.585),     # ~ log2(6)
    "retry_loop_rate":  dict(retry_loop_rate=1.0),
    "cross_agent_wait": dict(cross_agent_wait=10.0),
}


def main() -> None:
    bi = BottleneckIndex(warmup_tasks=20, trigger_k=3)

    # Calibrate tau on clean load.
    for _ in range(20):
        bi.record("a", bi.compute(_clean()))
    tau = bi.tau("a")

    baseline = bi.compute(_clean())
    rows = []
    for name, kw in SIGNALS.items():
        b = bi.compute(_clean(**kw))
        rows.append({
            "signal": name,
            "b_i": round(b, 4),
            "delta_over_baseline": round(b - baseline, 4),
            "x_over_tau": round(b / tau, 2) if tau else float("inf"),
            "crosses_tau": b > tau,
        })

    rows.sort(key=lambda r: r["b_i"], reverse=True)

    print(f"baseline B_i (clean): {baseline:.4f}   tau: {tau:.4f}\n")
    print(f"{'signal':<18}{'B_i':>8}{'Δ base':>9}{'×tau':>8}  crosses_tau")
    print("-" * 55)
    for r in rows:
        print(f"{r['signal']:<18}{r['b_i']:>8.4f}{r['delta_over_baseline']:>9.4f}"
              f"{r['x_over_tau']:>8.2f}  {r['crosses_tau']}")

    out = {"baseline": round(baseline, 4), "tau": round(tau, 4), "signals": rows}
    print("\n" + json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
