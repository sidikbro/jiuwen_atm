#!/usr/bin/env python3
"""install.py — one-command setup for JiuwenATM.

Installs the package, runs the test suite, copies extensions to the
jiuwenswarm agent workspace, and runs the showcast demo to verify everything.

Usage:
    cd <jiuwen_atm repo root>
    python install.py              # full install + extensions + demo
    python install.py --test-only  # just reinstall + test (no extensions)
    python install.py --ext-only   # just copy extensions to workspace
    python install.py --demo-only  # just run the showcast demo
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent
EXT_SRC = REPO / "extensions"
EXT_FOLDERS = ["atm_memory_guard", "atm_monitor", "atm_tool_repair"]
EXT_CONFIG = "extensions_config.json"


def banner(msg: str) -> None:
    print(f"\n{'─'*66}\n  {msg}\n{'─'*66}")


def run(cmd: list[str], **kw) -> int:
    print(f"  $ {' '.join(cmd)}")
    return subprocess.call(cmd, **kw)


def step_install() -> bool:
    banner("Step 1 — pip install -e . (editable)")
    rc = run([sys.executable, "-m", "pip", "install", "-e", str(REPO),
              "--quiet", "--quiet"])
    if rc != 0:
        print("  ✗ pip install failed")
        return False
    print("  ✓ jiuwen_atm installed")
    return True


def step_test() -> bool:
    banner("Step 2 — pytest (expect 81 passed)")
    rc = run([sys.executable, "-m", "pytest", str(REPO / "tests"), "-q",
              "--tb=line"])
    if rc != 0:
        print("  ✗ some tests failed (see above)")
        return False
    print("  ✓ all tests passed")
    return True


def step_extensions() -> bool:
    banner("Step 3 — copy extensions to jiuwenswarm agent workspace")
    try:
        from jiuwenswarm.common.utils import get_agent_workspace_dir
        ws = Path(get_agent_workspace_dir()) / "extensions"
    except Exception:
        # fallback: common default on Windows
        ws = Path.home() / ".jiuwenswarm" / "agent" / "workspace" / "extensions"
        print(f"  (jiuwenswarm not importable; using default path: {ws})")

    ws.mkdir(parents=True, exist_ok=True)
    print(f"  target: {ws}")

    if not EXT_SRC.is_dir():
        print(f"  ✗ extensions source not found: {EXT_SRC}")
        return False

    for folder in EXT_FOLDERS:
        src = EXT_SRC / folder
        dst = ws / folder
        if src.is_dir():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
            print(f"  ✓ {folder}/ → {dst}")
        else:
            print(f"  ✗ {folder}/ not found in {EXT_SRC}")

    cfg_src = EXT_SRC / EXT_CONFIG
    cfg_dst = ws / EXT_CONFIG
    if cfg_src.exists():
        # Merge: if target config exists, merge our entries into it
        import json
        existing = {}
        if cfg_dst.exists():
            try:
                existing = json.loads(cfg_dst.read_text(encoding="utf-8"))
            except Exception:
                pass
        ours = json.loads(cfg_src.read_text(encoding="utf-8"))
        existing.update(ours)
        cfg_dst.write_text(json.dumps(existing, indent=2, ensure_ascii=False),
                           encoding="utf-8")
        print(f"  ✓ {EXT_CONFIG} merged → {cfg_dst}")
    else:
        print(f"  ✗ {EXT_CONFIG} not found in {EXT_SRC}")

    print(f"\n  Extensions installed. On next agent init, load_user_rails()")
    print(f"  registers: MemoryGuardRail, ToolRepairRail, ATMMonitorRail.")
    return True


def step_demo() -> bool:
    banner("Step 4 — run the ATM showcast demo")
    rc = run([sys.executable, "-m", "jiuwen_atm.demo.atm_showcase"])
    if rc != 0:
        print("  ✗ demo failed")
        return False
    trace = Path("atm_showcast_trace.json")
    if trace.exists():
        print(f"  ✓ trace artifact: {trace.resolve()}")
    return True


def step_summary(results: dict[str, bool]) -> None:
    banner("Summary")
    all_ok = True
    for name, ok in results.items():
        mark = "✓" if ok else "✗"
        print(f"  {mark} {name}")
        if not ok:
            all_ok = False

    if all_ok:
        print(f"\n  All steps passed. You're ready to:")
        print(f"  • Record the showcast:  python -m jiuwen_atm.demo.atm_showcase")
        print(f"  • Run the benchmark:    python -m jiuwen_atm.eval.real_task_runner")
        print(f"  • Run the ablation:     python -m jiuwen_atm.eval.bi_single_signal_ablation")
        print(f"\n  Docs:  ARCHITECTURE.md  INTEGRATION.md  SHOWCAST.md  IDEAS.md")
        print(f"         extensions/README.md  INSTALL.md  DEVELOPER_GUIDE.md")
    else:
        print(f"\n  Some steps failed — check the output above.")

    print()


def main():
    os.chdir(REPO)

    p = argparse.ArgumentParser(description="JiuwenATM all-in-one installer")
    p.add_argument("--test-only", action="store_true",
                   help="only reinstall + test (skip extensions + demo)")
    p.add_argument("--ext-only", action="store_true",
                   help="only copy extensions to agent workspace")
    p.add_argument("--demo-only", action="store_true",
                   help="only run the showcast demo")
    args = p.parse_args()

    results = {}

    if args.ext_only:
        results["extensions"] = step_extensions()
    elif args.demo_only:
        results["demo"] = step_demo()
    elif args.test_only:
        results["install"] = step_install()
        results["tests"] = step_test()
    else:
        # full install
        results["install"] = step_install()
        results["tests"] = step_test()
        results["extensions"] = step_extensions()
        results["demo"] = step_demo()

    step_summary(results)


if __name__ == "__main__":
    main()
