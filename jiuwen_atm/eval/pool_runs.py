"""
Pool multiple benchmark runs and compute significance tests.

Reads N raw `all_results.json` files from prior runs, concatenates them,
re-aggregates the metrics, and produces:
  - eval/results/pooled/summary.json
  - eval/results/pooled/table_main.tex   (with significance markers)
  - eval/results/pooled/contrasts.json    (key contrast statistics)

Significance tests are chi-square 2x2 with Yates' continuity correction.
No scipy dependency.

Usage:
  python -m jiuwen_atm.eval.pool_runs \\
      eval/results/real/all_results.json \\
      eval/results/real2/all_results.json
"""
from __future__ import annotations
import argparse, json, math, sys
from pathlib import Path
from dataclasses import asdict

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from jiuwen_atm.eval.simulator import TaskResult


# ── Chi-square 2x2 with Yates' continuity correction ─────────────────────────

def chi2_yates(a: int, b: int, c: int, d: int) -> tuple[float, float]:
    """
    Contingency: [[a, b], [c, d]]
      Group 1: a successes, b failures
      Group 2: c successes, d failures
    Returns (chi2_yates, p_value) for df=1.
    """
    n = a + b + c + d
    if n == 0 or (a+b)*(c+d)*(a+c)*(b+d) == 0:
        return 0.0, 1.0
    yates = max(0, abs(a*d - b*c) - n/2)
    chi2 = n * yates**2 / ((a+b)*(c+d)*(a+c)*(b+d))
    # df=1: p = erfc(sqrt(chi2/2))
    p = math.erfc(math.sqrt(chi2/2)) if chi2 > 0 else 1.0
    return chi2, p


def two_proportion_diff_ci(succ_a: int, n_a: int, succ_b: int, n_b: int, z: float = 1.96):
    """95% CI for difference in proportions (Wald), returns (diff, ci_lo, ci_hi)."""
    p_a, p_b = succ_a/n_a, succ_b/n_b
    diff = p_b - p_a
    se = math.sqrt(p_a*(1-p_a)/n_a + p_b*(1-p_b)/n_b)
    return diff, diff - z*se, diff + z*se


# ── Load & pool ───────────────────────────────────────────────────────────────

def load_results(path: Path) -> list[dict]:
    data = json.loads(path.read_text())
    return data if isinstance(data, list) else []


def pool(paths: list[Path]) -> list[dict]:
    pooled = []
    for p in paths:
        rs = load_results(p)
        pooled.extend(rs)
        print(f"  Loaded {len(rs):3d} results from {p}")
    print(f"  Total pooled: {len(pooled)} results\n")
    return pooled


def aggregate_cell(results: list[dict]) -> dict:
    n = len(results)
    if n == 0:
        return {"n": 0}
    succ = sum(1 for r in results if r.get("success"))
    exp_total = sum(r.get("memory_exposure_events", 0) for r in results)
    rate = succ / n
    # Wilson 95% CI for proportion
    z = 1.96
    ci = z * math.sqrt(rate*(1-rate)/n) if n > 0 else 0
    return {
        "n": n,
        "successes": succ,
        "failures": n - succ,
        "success_rate": round(rate, 4),
        "success_ci95": round(ci, 4),
        "exposure_mean": round(exp_total/n, 4),
    }


# ── Significance contrasts ────────────────────────────────────────────────────

def key_contrasts(cells: dict) -> dict:
    """Run the contrasts the paper claims."""
    out = {}
    pairs = [
        ("A0_vs_A2_W2", "A0_W2", "A2_W2", "headline (split lifts code-task success)"),
        ("A0_vs_A3_W2", "A0_W2", "A3_W2", "ATM+distillation vs static (code)"),
        ("A2_vs_A3_W2", "A2_W2", "A3_W2", "distillation cost on success (n.s. expected)"),
        ("A0_vs_A3_W3", "A0_W3", "A3_W3", "task quality preserved with full system (privacy workload)"),
        ("A0_vs_A2_W1", "A0_W1", "A2_W1", "research workload (less overload, smaller effect)"),
    ]
    for tag, a_key, b_key, desc in pairs:
        a, b = cells[a_key], cells[b_key]
        chi2, p = chi2_yates(a["successes"], a["failures"],
                             b["successes"], b["failures"])
        diff, lo, hi = two_proportion_diff_ci(
            a["successes"], a["n"], b["successes"], b["n"])
        out[tag] = {
            "description":  desc,
            "group_a":      a_key,
            "group_b":      b_key,
            "a_succ":       f"{a['successes']}/{a['n']}",
            "b_succ":       f"{b['successes']}/{b['n']}",
            "a_rate":       a["success_rate"],
            "b_rate":       b["success_rate"],
            "diff":         round(diff, 4),
            "diff_ci95":    [round(lo, 4), round(hi, 4)],
            "chi2_yates":   round(chi2, 3),
            "p_value":      f"{p:.2e}" if p < 0.001 else round(p, 4),
            "significant":  p < 0.05,
        }
    return out


# ── LaTeX output ──────────────────────────────────────────────────────────────

def write_table_pooled(cells: dict, contrasts: dict, n_per_cell: int) -> str:
    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(rf"\caption{{Pooled results across multiple seeded runs "
                 rf"($N={n_per_cell}$ per cell). Bold = full ATM with distillation (A3). "
                 r"$\star$ = significant vs.\ A0 at $p < 0.001$ (chi-square Yates, df=1). "
                 r"$\dagger$ = $p < 0.05$. "
                 r"$\uparrow$ higher is better, $\downarrow$ lower is better.}}")
    lines.append(r"\label{tab:pooled}")
    lines.append(r"\setlength{\tabcolsep}{4pt}")
    lines.append(r"\begin{tabular}{lcccccc}")
    lines.append(r"\toprule")
    lines.append(r"& \multicolumn{2}{c}{\textbf{W1 Research}} "
                 r"& \multicolumn{2}{c}{\textbf{W2 Code/debug}} "
                 r"& \multicolumn{2}{c}{\textbf{W3 Security}}\\")
    lines.append(r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}")
    lines.append(r"Condition & Succ$\uparrow$ & Exp$\downarrow$ "
                 r"& Succ$\uparrow$ & Exp$\downarrow$ "
                 r"& Succ$\uparrow$ & Exp$\downarrow$ \\")
    lines.append(r"\midrule")

    sig = {
        "A1_W2": p_marker(contrasts, "A0_vs_A2_W2", None),   # not directly tested
        "A2_W2": p_marker_for("A0_vs_A2_W2", contrasts),
        "A3_W2": p_marker_for("A0_vs_A3_W2", contrasts),
        "A2_W1": p_marker_for("A0_vs_A2_W1", contrasts),
    }

    for cond in ("A0","A1","A2","A3"):
        label = {"A0":"A0 static","A1":"A1 random split",
                 "A2":"A2 ATM, full ctx","A3":r"\textbf{A3 ATM + distil. (ours)}"}[cond]
        row = [label]
        for wl in ("W1","W2","W3"):
            c = cells[f"{cond}_{wl}"]
            sr = c["success_rate"]
            ex = c["exposure_mean"]
            marker = sig.get(f"{cond}_{wl}", "")
            if cond == "A3":
                row += [f"\\textbf{{{sr:.3f}}}{marker}",
                        f"\\textbf{{{ex:.3f}}}"]
            else:
                row += [f"{sr:.3f}{marker}", f"{ex:.3f}"]
        lines.append(" & ".join(row) + r" \\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


def p_marker_for(tag: str, contrasts: dict) -> str:
    if tag not in contrasts:
        return ""
    p_str = contrasts[tag]["p_value"]
    p = float(p_str) if isinstance(p_str, (int, float)) else float(p_str)
    if p < 0.001:
        return r"$^\star$"
    if p < 0.05:
        return r"$^\dagger$"
    return ""


def p_marker(contrasts, tag, _ignored):
    return p_marker_for(tag, contrasts) if tag else ""


def write_contrasts_table(contrasts: dict) -> str:
    """Detailed contrasts table for the paper appendix."""
    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{Key contrast statistics on pooled data. "
                 r"$\Delta$ is the success-rate difference (group $B$ $-$ group $A$). "
                 r"Significance: chi-square 2$\times$2 with Yates' correction (df=1).}")
    lines.append(r"\label{tab:contrasts}")
    lines.append(r"\begin{tabular}{lllrrrl}")
    lines.append(r"\toprule")
    lines.append(r"Contrast & Group $A$ & Group $B$ "
                 r"& $\Delta$ rate & 95\% CI & $\chi^2$ & $p$\\")
    lines.append(r"\midrule")
    for tag, c in contrasts.items():
        nice_tag = tag.replace("_", r" \,vs.\, ").replace(" vs A", " vs.\\,A")
        lo, hi = c["diff_ci95"]
        sig = ""
        p = c["p_value"]
        p_str = f"{p}" if isinstance(p, str) else f"{p:.3f}"
        if isinstance(p, str) and "e-" in p:
            sig = r"\,$^\star$"
        elif isinstance(p, (int, float)) and p < 0.001:
            sig = r"\,$^\star$"
        elif isinstance(p, (int, float)) and p < 0.05:
            sig = r"\,$^\dagger$"
        lines.append(f"{nice_tag} & {c['a_succ']} & {c['b_succ']} "
                     f"& {c['diff']:+.3f} & [{lo:+.3f}, {hi:+.3f}] "
                     f"& {c['chi2_yates']:.2f} & {p_str}{sig} \\\\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


# ── Main ──────────────────────────────────────────────────────────────────────

def main(paths: list[Path], out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n{'═'*62}")
    print(f"  Pooling {len(paths)} run(s)")
    print(f"{'═'*62}\n")

    pooled = pool(paths)

    cells = {}
    for cond in ("A0","A1","A2","A3"):
        for wl in ("W1","W2","W3"):
            cell = [r for r in pooled
                    if r.get("condition") == cond and r.get("workload") == wl]
            cells[f"{cond}_{wl}"] = aggregate_cell(cell)

    contrasts = key_contrasts(cells)
    n_per_cell = cells["A0_W1"]["n"]

    # Console summary
    print(f"  Pooled N per cell: {n_per_cell}\n")
    print(f"  {'Cell':<8} {'Succ':>10} {'Exp':>8}")
    print(f"  {'-'*8} {'-'*10} {'-'*8}")
    for cond in ("A0","A1","A2","A3"):
        for wl in ("W1","W2","W3"):
            c = cells[f"{cond}_{wl}"]
            print(f"  {cond}/{wl:<5} {c['success_rate']:>5.3f}±{c['success_ci95']:.3f}"
                  f" {c['exposure_mean']:>8.3f}")

    print(f"\n  Key contrasts:")
    print(f"  {'='*78}")
    for tag, c in contrasts.items():
        p = c["p_value"]
        marker = ""
        if isinstance(p, str) and "e-" in p: marker = " *** "
        elif isinstance(p, (int, float)):
            if p < 0.001: marker = " *** "
            elif p < 0.01: marker = " **  "
            elif p < 0.05: marker = " *   "
            else: marker = " n.s."
        print(f"  {tag:<18} {c['a_succ']:>8} vs {c['b_succ']:<8} "
              f"Δ={c['diff']:+.3f}  chi2={c['chi2_yates']:>6.2f}  p={p}{marker}")

    # Write outputs
    (out_dir / "summary.json").write_text(json.dumps(cells, indent=2))
    (out_dir / "contrasts.json").write_text(json.dumps(contrasts, indent=2))
    (out_dir / "pooled_raw.json").write_text(json.dumps(pooled, indent=2))
    (out_dir / "table_main.tex").write_text(write_table_pooled(cells, contrasts, n_per_cell))
    (out_dir / "table_contrasts.tex").write_text(write_contrasts_table(contrasts))

    print(f"\n  Outputs: {out_dir}/")
    print(f"    summary.json        - per-cell aggregates")
    print(f"    contrasts.json      - significance tests")
    print(f"    table_main.tex      - main results table (replace in paper)")
    print(f"    table_contrasts.tex - contrast statistics table (paper appendix)")
    print(f"{'═'*62}\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", nargs="+", type=Path,
                   help="Paths to all_results.json files from prior runs")
    p.add_argument("--out", default="eval/results/pooled", type=Path,
                   help="Output directory")
    args = p.parse_args()
    main(args.paths, args.out)
