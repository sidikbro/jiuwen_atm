# JiuwenSwarm ATM

**Autonomous Topology Mutation** for multi-agent LLM systems — runtime
restructuring of an agent team under telemetry-driven overload detection,
gated by three formal safety invariants (capability monotonicity,
state-routing completeness, shadow-before-live).

The arXiv preprint:
*Autonomous Topology Mutation: Safe Runtime Restructuring for Multi-Agent
LLM Systems with Capability, State, and Shadow Invariants*
(Sidik, Levi, Kimhi 2026 — see `atm_acm/` for the LaTeX source).

This project was originally forked from: [sidikbro/jiuwen_atm](https://github.com/sidikbro/jiuwen_atm).

## Quick start

```bash
git clone https://github.com/sidikbro/jiuwen_atm.git
cd jiuwen_atm

conda create -n jiuwen-atm python=3.11 -y
conda activate jiuwen-atm

pip install -e ".[dev]"
python -m pytest tests/ -q   # expect: 55 passed
```

After this, `python -m jiuwen_atm.X` works from any directory.

For real-LLM benchmarks (DeepSeek-V3) and live integration with the
openjiuwen runtime, see [INSTALL.md](INSTALL.md).

## Repository layout

```
jiuwen_atm/
├── pyproject.toml               # build + dependencies
├── README.md                    # this file
├── INSTALL.md                   # install + JiuwenSwarm integration
├── RUNBOOK.md                   # daily commands, PyCharm debug recipes
├── DEVELOPER_GUIDE.md           # architecture
├── FEATURES_DEFINITION.md       # three rails: ToolRepair, MemoryGuard, ATMPipeline
├── SELF_METHODS_SURVEY.md       # comparative survey of self-* methods
├── requirements.txt             # quick install reference (subset of pyproject.toml)
├── .gitignore
│
├── jiuwen_atm/                  # the package
│   ├── __init__.py
│   ├── config.py                # typed loader for config/defaults.json
│   ├── models.py
│   ├── llm_client.py
│   ├── config/
│   │   └── defaults.json        # single source of truth for all constants
│   ├── monitoring/              # BottleneckIndex, telemetry, event log
│   ├── rails/                   # ToolRepairRail, MemoryGuardRail
│   ├── safety/                  # CapabilityPolicy, MutationContract (I1, I2, I3)
│   ├── topology/                # ATMPipeline, factoriser, distiller, etc.
│   ├── eval/                    # benchmark scripts
│   └── demo/                    # showcase.py
│
├── tests/                       # 55 unit tests
├── paper/                       # workshop draft (LaTeX)
└── atm_acm/                     # arXiv ACM-format submission (LaTeX)
```

## Three rails

| Rail | Purpose | Safety regime |
|---|---|---|
| `ToolRepairRail` | Bounded LLM repair of failed tool-call arguments | **Online healing** — applies in the same task, fail-equal-to-baseline |
| `MemoryGuardRail` | Per-span PL classification + per-endpoint trust enforcement | **Online filtering** |
| `ATMPipeline` | Telemetry → factorise → distil → shadow-validate → hot-swap | **Shadow-validated mutation** — user sees incumbent until commit |

See `FEATURES_DEFINITION.md` for the full spec and `DEVELOPER_GUIDE.md` for
the integration points.

## Citation

```bibtex
@misc{sidik2026atm,
  title  = {Autonomous Topology Mutation: Safe Runtime Restructuring
            for Multi-Agent LLM Systems with Capability, State, and
            Shadow Invariants},
  author = {Sidik, Bronislav and Levi, Chaya and Kimhi, Nizzan},
  year   = {2026},
  eprint = {TBD},
  archivePrefix = {arXiv},
}
```

## License

MIT. See `LICENSE`.
