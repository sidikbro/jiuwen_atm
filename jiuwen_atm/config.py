"""Centralised configuration for jiuwen_atm.

Single source of truth: every constant lives in config/defaults.json. This
module loads that JSON once at import and exposes typed module-level
constants. Other modules import only what they need:

    from config import BI_WEIGHTS, BI_TRIGGER_K, REPAIR_CONFIDENCE_THRESHOLD

Environment variables override JSON values for LLM-related settings only
(LLM_MODEL, LLM_BASE_URL, LLM_TEMPERATURE, DEEPSEEK_API_KEY, OPENAI_API_KEY).

For experiments that need to override other defaults, call:

    import config
    config.load_overrides("./my_overrides.json")

before any other jiuwen_atm imports.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping

_HERE = Path(__file__).parent
_DEFAULTS_PATH = _HERE / "config" / "defaults.json"


def _load(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


_DEFAULTS: dict = _load(_DEFAULTS_PATH)


# ──────────────────────────────────────────────────────────────────────────────
# Bottleneck Index
# ──────────────────────────────────────────────────────────────────────────────
_bi = _DEFAULTS["bottleneck_index"]
BI_WEIGHTS: dict = {k: v for k, v in _bi["weights"].items() if not k.startswith("_")}
BI_WARMUP_TICKS: int = _bi["warmup_ticks"]
BI_TRIGGER_K: int = _bi["trigger_k"]
BI_TAU_PERCENTILE: float = float(_bi["tau_percentile"])
BI_MAX_QUEUE_DEPTH: int = _bi["max_queue_depth"]
BI_MAX_CROSS_AGENT_WAIT: int = _bi["max_cross_agent_wait"]
BI_DEQUE_MAXLEN: int = _bi["b_values_deque_maxlen"]


# ──────────────────────────────────────────────────────────────────────────────
# ATM pipeline
# ──────────────────────────────────────────────────────────────────────────────
_atm = _DEFAULTS["atm_pipeline"]
VALIDATION_WINDOW_W: int = _atm["validation_window_w"]
COOLDOWN_BASE_TASKS: int = _atm["cooldown_base_tasks"]
COOLDOWN_MAX_TASKS: int = _atm["cooldown_max_tasks"]
COOLDOWN_DOUBLING: bool = _atm["cooldown_doubling"]


# ──────────────────────────────────────────────────────────────────────────────
# Rails
# ──────────────────────────────────────────────────────────────────────────────
_trr = _DEFAULTS["tool_repair_rail"]
REPAIR_CONFIDENCE_THRESHOLD: float = _trr["confidence_threshold"]
REPAIR_BUDGET_TOKENS: int = _trr["repair_budget_tokens"]
REPAIR_ISOLATED_CONTEXT_TOKENS: int = _trr["isolated_context_tokens"]
REPAIR_UNKNOWN_THRESHOLD: float = _trr.get("unknown_confidence_threshold", 0.90)
REPAIR_SEMANTIC_CHECK: bool = _trr.get("semantic_check_enabled", False)
REPAIR_CONTEXT_EXAMPLES_MAX: int = _trr.get("context_examples_max", 5)
REPAIR_MAX_ATTEMPTS_PER_CALL_SITE: int = _trr.get("max_repair_attempts_per_call_site", 3)

_mgr = _DEFAULTS["memory_guard_rail"]
TRUST_CAPS: dict[str, int] = {k: v for k, v in _mgr["trust_caps"].items()
                              if not k.startswith("_")}
PL_LEVELS: list[int] = list(_mgr["pl_levels"])

# ──────────────────────────────────────────────────────────────────────────────
# Reference-repair / model-call / loop / outcome guard rails
# ──────────────────────────────────────────────────────────────────────────────
_rrr = _DEFAULTS.get("reference_repair_rail", {})
REFERENCE_REPAIR_CONFIDENCE_THRESHOLD: float = _rrr.get("confidence_threshold", 0.8)
REFERENCE_REPAIR_BUDGET_TOKENS: int = _rrr.get("repair_budget_tokens", 512)
REFERENCE_REPAIR_MAX_ATTEMPTS_PER_CALL_SITE: int = _rrr.get("max_repair_attempts_per_call_site", 3)

_mcgr = _DEFAULTS.get("model_call_guard_rail", {})
MODEL_GUARD_MAX_DROP_FRACTION: float = _mcgr.get("max_drop_fraction", 0.5)
MODEL_GUARD_MIN_MESSAGES_KEPT: int = _mcgr.get("min_messages_kept", 2)

_lgr = _DEFAULTS.get("loop_guard_rail", {})
LOOP_GUARD_WINDOW_SIZE: int = _lgr.get("window_size", 6)
LOOP_GUARD_REPEAT_THRESHOLD: int = _lgr.get("repeat_threshold", 3)

_ogr = _DEFAULTS.get("outcome_guard_rail", {})
OUTCOME_GUARD_MIN_BASELINE_SAMPLES: int = _ogr.get("min_baseline_samples", 5)
OUTCOME_GUARD_EMPTY_RATE_BASELINE_MAX: float = _ogr.get("empty_rate_baseline_max", 0.2)
OUTCOME_GUARD_ANOMALY_ZSCORE_THRESHOLD: float = _ogr.get("anomaly_zscore_threshold", 2.5)

_rks = _DEFAULTS.get("repair_knowledge_store", {})
REPAIR_KNOWLEDGE_STORE_PATH: str = _rks.get("path", "./atm_repair_knowledge.json")
REPAIR_KNOWLEDGE_STORE_MAX_ENTRIES_PER_SIGNATURE: int = _rks.get("max_entries_per_signature", 3)


# ──────────────────────────────────────────────────────────────────────────────
# LLM (environment variables override JSON)
# ──────────────────────────────────────────────────────────────────────────────
_llm = _DEFAULTS["llm"]
LLM_MODEL: str = os.environ.get("LLM_MODEL") or _llm["model"]
LLM_BASE_URL: str = os.environ.get("LLM_BASE_URL") or _llm["base_url"]
LLM_TEMPERATURE: float = float(os.environ.get("LLM_TEMPERATURE") or _llm["temperature"])
LLM_JUDGE_TEMPERATURE: float = float(_llm["judge_temperature"])
LLM_MAX_TOKENS_DEFAULT: int = _llm["max_tokens_default"]
LLM_REQUEST_TIMEOUT_S: int = _llm["request_timeout_s"]


# ──────────────────────────────────────────────────────────────────────────────
# Benchmark
# ──────────────────────────────────────────────────────────────────────────────
_bm = _DEFAULTS["benchmark"]
_tel = _DEFAULTS.get("telemetry", {})
TELEMETRY_WINDOW_SIZE: int = _tel.get("window_size", 100)

_mc = _DEFAULTS.get("mc_selector", {})
MC_NUM_CANDIDATES: int = _mc.get("num_candidates", 4)
MC_INCLUDE_RANDOM: bool = _mc.get("include_random", True)
MC_SHADOW_WINDOW: int = _mc.get("shadow_window", 5)

BENCHMARK_DEFAULT_N: int = _bm["default_n"]
BENCHMARK_DEFAULT_SEED: int = _bm["default_seed"]
BENCHMARK_ALT_SEED: int = _bm["alt_seed"]
WORKLOADS: list[str] = list(_bm["workloads"])
CONDITIONS: list[str] = list(_bm["conditions"])


# ──────────────────────────────────────────────────────────────────────────────
# Paths (relative to the jiuwen_atm package root)
# ──────────────────────────────────────────────────────────────────────────────
_paths = _DEFAULTS["paths"]
_PKG_ROOT = _HERE
RESULTS_DIR: Path = _PKG_ROOT / _paths["results_dir"]
RESULTS_REAL_DIR: Path = _PKG_ROOT / _paths["results_real_dir"]
RESULTS_POOLED_DIR: Path = _PKG_ROOT / _paths["results_pooled_dir"]
RESULTS_BI_ABLATION_DIR: Path = _PKG_ROOT / _paths["results_bi_ablation_dir"]
RESULTS_A4_DIR: Path = _PKG_ROOT / _paths["results_a4_dir"]
RESULTS_W4_DIR: Path = _PKG_ROOT / _paths["results_w4_dir"]
TOPOLOGY_PROFILES_DIR: Path = _PKG_ROOT / _paths["topology_profiles_dir"]


# ──────────────────────────────────────────────────────────────────────────────
# Override hook
# ──────────────────────────────────────────────────────────────────────────────
def load_overrides(path: str | Path) -> None:
    """Reload constants from a user-supplied JSON file.

    Useful for sweep experiments where you want to ablate a default. The file
    must be a JSON object with the same shape as `config/defaults.json`;
    missing keys retain their built-in defaults. Must be called before any
    other jiuwen_atm modules are imported, otherwise already-bound constants
    will not be updated in the importing modules.
    """
    overrides = _load(Path(path))
    _deep_merge(_DEFAULTS, overrides)
    # Re-run the module-level bindings by re-executing this file's namespace.
    # We call _rebind() to refresh the module-level globals from the new
    # _DEFAULTS dict.
    _rebind()


def _deep_merge(base: dict, override: Mapping[str, Any]) -> None:
    """In-place recursive update."""
    for k, v in override.items():
        if k in base and isinstance(base[k], dict) and isinstance(v, Mapping):
            _deep_merge(base[k], v)
        else:
            base[k] = v


def _rebind() -> None:
    """Re-derive all module-level constants from the current _DEFAULTS dict.
    Called by load_overrides(). Mirrors the top-of-file bindings."""
    g = globals()
    _bi = _DEFAULTS["bottleneck_index"]
    g["BI_WEIGHTS"] = {k: v for k, v in _bi["weights"].items() if not k.startswith("_")}
    g["BI_WARMUP_TICKS"] = _bi["warmup_ticks"]
    g["BI_TRIGGER_K"] = _bi["trigger_k"]
    g["BI_TAU_PERCENTILE"] = float(_bi["tau_percentile"])
    g["BI_MAX_QUEUE_DEPTH"] = _bi["max_queue_depth"]
    g["BI_MAX_CROSS_AGENT_WAIT"] = _bi["max_cross_agent_wait"]
    g["BI_DEQUE_MAXLEN"] = _bi["b_values_deque_maxlen"]
    _atm = _DEFAULTS["atm_pipeline"]
    g["VALIDATION_WINDOW_W"] = _atm["validation_window_w"]
    g["COOLDOWN_BASE_TASKS"] = _atm["cooldown_base_tasks"]
    g["COOLDOWN_MAX_TASKS"] = _atm["cooldown_max_tasks"]
    g["COOLDOWN_DOUBLING"] = _atm["cooldown_doubling"]
    _trr = _DEFAULTS["tool_repair_rail"]
    g["REPAIR_CONFIDENCE_THRESHOLD"] = _trr["confidence_threshold"]
    g["REPAIR_BUDGET_TOKENS"] = _trr["repair_budget_tokens"]
    g["REPAIR_ISOLATED_CONTEXT_TOKENS"] = _trr["isolated_context_tokens"]
    g["REPAIR_MAX_ATTEMPTS_PER_CALL_SITE"] = _trr.get("max_repair_attempts_per_call_site", 3)
    _mgr = _DEFAULTS["memory_guard_rail"]
    g["TRUST_CAPS"] = {k: v for k, v in _mgr["trust_caps"].items() if not k.startswith("_")}
    g["PL_LEVELS"] = list(_mgr["pl_levels"])
    _rrr = _DEFAULTS.get("reference_repair_rail", {})
    g["REFERENCE_REPAIR_CONFIDENCE_THRESHOLD"] = _rrr.get("confidence_threshold", 0.8)
    g["REFERENCE_REPAIR_BUDGET_TOKENS"] = _rrr.get("repair_budget_tokens", 512)
    g["REFERENCE_REPAIR_MAX_ATTEMPTS_PER_CALL_SITE"] = _rrr.get("max_repair_attempts_per_call_site", 3)
    _mcgr = _DEFAULTS.get("model_call_guard_rail", {})
    g["MODEL_GUARD_MAX_DROP_FRACTION"] = _mcgr.get("max_drop_fraction", 0.5)
    g["MODEL_GUARD_MIN_MESSAGES_KEPT"] = _mcgr.get("min_messages_kept", 2)
    _lgr = _DEFAULTS.get("loop_guard_rail", {})
    g["LOOP_GUARD_WINDOW_SIZE"] = _lgr.get("window_size", 6)
    g["LOOP_GUARD_REPEAT_THRESHOLD"] = _lgr.get("repeat_threshold", 3)
    _ogr = _DEFAULTS.get("outcome_guard_rail", {})
    g["OUTCOME_GUARD_MIN_BASELINE_SAMPLES"] = _ogr.get("min_baseline_samples", 5)
    g["OUTCOME_GUARD_EMPTY_RATE_BASELINE_MAX"] = _ogr.get("empty_rate_baseline_max", 0.2)
    g["OUTCOME_GUARD_ANOMALY_ZSCORE_THRESHOLD"] = _ogr.get("anomaly_zscore_threshold", 2.5)
    _rks = _DEFAULTS.get("repair_knowledge_store", {})
    g["REPAIR_KNOWLEDGE_STORE_PATH"] = _rks.get("path", "./atm_repair_knowledge.json")
    g["REPAIR_KNOWLEDGE_STORE_MAX_ENTRIES_PER_SIGNATURE"] = _rks.get("max_entries_per_signature", 3)


def as_dict() -> dict:
    """Return a deep copy of the current loaded config (for logging / asdict
    serialization at experiment startup)."""
    import copy
    return copy.deepcopy(_DEFAULTS)
