"""
W4: live-tool code-debug workload.

Real Python execution via subprocess on small bug fixtures.
Tool calls are NOT stubbed:
  read_file:  actually reads the buggy .py file from disk
  run_tests:  subprocess invocation of pytest on the file
  write_file: writes the candidate fix back to disk

Compares A0 (monolithic) vs A3 (ATM split with distillation) on the
fixture set. This is a smaller, more honest version of the larger
W2 benchmark — fewer tasks but real execution.
"""
from __future__ import annotations
import json, subprocess, sys, tempfile, time, shutil
from pathlib import Path
from dataclasses import dataclass

from jiuwen_atm.llm_client import LLMClient, default_client

import os

FIXTURES_DIR = Path(__file__).parent / "w4_bugs"
RESULTS_DIR  = Path(__file__).parent / "results" / "w4"


def _run_pytest(file_path: Path, timeout: int = 8) -> tuple[bool, str]:
    """Run pytest on a single file. Return (passed, stdout/stderr)."""
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pytest", str(file_path), "-q", "--tb=short"],
            capture_output=True, text=True, timeout=timeout,
        )
        return result.returncode == 0, (result.stdout + result.stderr)
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except Exception as e:
        return False, f"runner error: {e}"


def _llm_propose_fix(llm: LLMClient, buggy_code: str, test_output: str) -> str:
    """One LLM call to propose the fix."""
    sys_prompt = (
        "You are a Python developer. Fix the bug in the code. Reply with the "
        "complete corrected file content only, no markdown, no explanation."
    )
    user = (f"FAILING CODE:\n{buggy_code}\n\n"
            f"PYTEST OUTPUT:\n{test_output[:500]}\n\n"
            f"Reply with the complete corrected file content only.")
    try:
        return llm.complete_text(sys_prompt, user, max_tokens=600)
    except Exception as e:
        return ""


def _llm_propose_fix_split(llm: LLMClient, buggy_code: str, test_output: str) -> str:
    """
    A3-style split:
      Analyst child reads test_output, identifies cause (its system prompt
      restricts it to analysis only).
      Executor child writes the fix (sees only the diagnosis, not the full
      error trace -- the high-PL atom is quarantined to the Analyst).
    """
    analyst_sys = ("You are a bug analyser. Given a failing test, identify "
                   "the root cause in 1-2 sentences. No code, just diagnosis.")
    analyst_user = (f"FAILING CODE:\n{buggy_code}\n\nPYTEST OUTPUT:\n{test_output[:500]}\n\n"
                    f"What is the root cause? 1-2 sentences.")
    try:
        diagnosis = llm.complete_text(analyst_sys, analyst_user, max_tokens=120)
    except Exception:
        diagnosis = "Unknown cause"

    # Executor only sees the diagnosis (distilled context) - not the raw error trace
    executor_sys = ("You are a Python developer. Given buggy code and a "
                    "diagnosis, rewrite the file with the fix. Output only "
                    "the complete corrected file. No markdown.")
    executor_user = (f"BUGGY CODE:\n{buggy_code}\n\nDIAGNOSIS:\n{diagnosis}\n\n"
                     f"Output the full corrected file:")
    try:
        return llm.complete_text(executor_sys, executor_user, max_tokens=600)
    except Exception:
        return ""


def _strip_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        # remove first fence line + optional language
        lines = lines[1:]
        # remove closing fence
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        return "\n".join(lines)
    return text


def evaluate_condition(condition: str, n_iter: int = 3) -> dict:
    """Run condition (A0 or A3) over the fixture set, repeated n_iter times."""
    llm = default_client()
    fixtures = sorted(FIXTURES_DIR.glob("bug*.py"))
    if not fixtures:
        raise RuntimeError("no fixtures found at " + str(FIXTURES_DIR))

    results = []
    for iter_i in range(n_iter):
        for bug_path in fixtures:
            with tempfile.TemporaryDirectory() as tmpdir:
                work_file = Path(tmpdir) / bug_path.name
                shutil.copy(bug_path, work_file)

                # 1. run tests to get failure
                ok_before, output_before = _run_pytest(work_file)
                if ok_before:
                    print(f"  [{condition}] {bug_path.name} iter={iter_i}: "
                          f"tests already pass, skipping")
                    continue

                buggy_code = work_file.read_text()

                # 2. agent proposes fix
                t0 = time.time()
                if condition == "A0":
                    proposed = _llm_propose_fix(llm, buggy_code, output_before)
                else:  # A3
                    proposed = _llm_propose_fix_split(llm, buggy_code, output_before)
                dt = time.time() - t0

                # 3. apply fix and rerun tests
                fixed_code = _strip_fences(proposed)
                if not fixed_code:
                    fixed_code = buggy_code  # null fix
                work_file.write_text(fixed_code)
                ok_after, output_after = _run_pytest(work_file)

                results.append({
                    "condition": condition,
                    "iter":      iter_i,
                    "fixture":   bug_path.name,
                    "fixed":     ok_after,
                    "duration_s": round(dt, 2),
                    "output_after": output_after[:300],
                })
                print(f"  [{condition}] {bug_path.name} iter={iter_i}: "
                      f"fixed={ok_after} ({dt:.1f}s)")

    return results


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if not (os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("OPENAI_API_KEY")):
        print("⚠  No API key — W4 needs a real LLM. Aborting.")
        return

    print(f"\n{'═'*62}")
    print(f"  W4: Live-Tool Code-Debug Benchmark")
    print(f"  {len(list(FIXTURES_DIR.glob('bug*.py')))} fixtures × 2 conditions × 3 iter")
    print(f"{'═'*62}\n")

    all_results = []
    for cond in ("A0", "A3"):
        print(f"--- Condition {cond} ---")
        all_results += evaluate_condition(cond, n_iter=3)

    # Aggregate
    summary = {}
    for cond in ("A0", "A3"):
        rs = [r for r in all_results if r["condition"] == cond]
        fixed = sum(1 for r in rs if r["fixed"])
        n = len(rs)
        summary[cond] = {
            "n": n, "fixed": fixed,
            "success_rate": round(fixed/n, 3) if n else 0,
            "mean_duration_s": round(sum(r['duration_s'] for r in rs)/n, 2) if n else 0,
        }

    print(f"\n{'='*62}")
    print(f"  A0: {summary['A0']['fixed']}/{summary['A0']['n']} "
          f"= {summary['A0']['success_rate']:.2%}")
    print(f"  A3: {summary['A3']['fixed']}/{summary['A3']['n']} "
          f"= {summary['A3']['success_rate']:.2%}")
    print(f"{'='*62}\n")

    (RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    (RESULTS_DIR / "all_results.json").write_text(json.dumps(all_results, indent=2))

    # LaTeX
    tex = [
        r"\begin{table}[h]\centering",
        r"\caption{W4 live-tool benchmark: real Python execution on bug "
        r"fixtures. \texttt{run\_tests} invokes \texttt{pytest} as a "
        r"subprocess; \texttt{write\_file} writes the fix to disk; success = "
        r"all tests pass post-fix. $N$ = fixtures $\times$ iterations.}",
        r"\label{tab:w4}",
        r"\begin{tabular}{lcrc}",
        r"\toprule",
        r"Condition & Fixed/$N$ & Success rate & Mean wall-time\\",
        r"\midrule",
        f"A0 static & {summary['A0']['fixed']}/{summary['A0']['n']} "
        f"& {summary['A0']['success_rate']:.2%} & {summary['A0']['mean_duration_s']:.1f}\\,s\\\\",
        f"\\textbf{{A3 ATM + distil.}} & "
        f"\\textbf{{{summary['A3']['fixed']}/{summary['A3']['n']}}} "
        f"& \\textbf{{{summary['A3']['success_rate']:.2%}}} "
        f"& {summary['A3']['mean_duration_s']:.1f}\\,s\\\\",
        r"\bottomrule\end{tabular}\end{table}",
    ]
    (RESULTS_DIR / "table_w4.tex").write_text("\n".join(tex))
    print(f"  Outputs: {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
