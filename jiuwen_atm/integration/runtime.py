"""Runtime bridge between jiuwenswarm and ATM.

The RailManager extension loader instantiates rails with NO arguments
(`rail_class()`). ATM rails that need the LLM (ToolRepairRail, the Monte Carlo
selector) therefore cannot receive it via __init__. This module holds a
process-wide handle that the jiuwenswarm adapter registers once at startup, so
the no-arg extension wrappers can resolve it lazily.

Integration (one block in interface_deep.py, see INTEGRATION.md):

    try:
        from jiuwen_atm.integration import register_model
        register_model(self._model, self._resolve_model_name())
    except Exception:
        pass
"""
from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

_MODEL: Any = None
_MODEL_NAME: str = "unknown"
_LLM_CLIENT: Any = None


def register_model(model: Any, model_name: str = "unknown") -> None:
    """Called once by the jiuwenswarm adapter with the openjiuwen Model."""
    global _MODEL, _MODEL_NAME, _LLM_CLIENT
    _MODEL = model
    _MODEL_NAME = model_name or "unknown"
    _LLM_CLIENT = None  # rebuilt lazily on next get_llm_client()
    logger.info("[ATM] model registered (%s)", _MODEL_NAME)


def get_llm_client():
    """Return an ATM LLMClient backed by the registered openjiuwen Model, or
    None if no model has been registered yet (rails degrade gracefully)."""
    global _LLM_CLIENT
    if _LLM_CLIENT is not None:
        return _LLM_CLIENT
    if _MODEL is None:
        return None
    from jiuwen_atm.integration.llm_adapter import OpenJiuwenModelLLMClient
    _LLM_CLIENT = OpenJiuwenModelLLMClient(_MODEL, _MODEL_NAME)
    return _LLM_CLIENT


def is_ready() -> bool:
    return _MODEL is not None
