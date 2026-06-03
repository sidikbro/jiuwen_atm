"""Adapter: openjiuwen Model -> ATM LLMClient.

ATM rails expect a synchronous LLMClient (complete_text / complete_structured).
openjiuwen's Model.invoke is async. This adapter bridges async->sync so the
rails work unchanged, even when called from inside a running event loop (it
offloads the coroutine to a worker thread in that case).

⚠ ADJUST `_ainvoke` to match your openjiuwen Model.invoke signature. The rest
of the adapter is signature-agnostic. Confirm with:
    Select-String -Path <site-packages>/openjiuwen/**/*.py -Pattern "async def invoke"
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import json
import logging
from typing import Any, Type, TypeVar

from pydantic import BaseModel

from jiuwen_atm.llm_client import LLMClient, LLMClientError

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


def _run_async(coro):
    """Run an async coroutine from sync code, even inside a running loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)        # no loop running
    # A loop is already running (we're inside an async rail hook): offload.
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
        return ex.submit(lambda: asyncio.run(coro)).result()


class OpenJiuwenModelLLMClient(LLMClient):
    def __init__(self, model: Any, model_name: str = "unknown"):
        self._model = model
        self._model_name = model_name

    # ── the ONE method to adjust to your Model API ────────────────────────────
    async def _ainvoke(self, system: str, user: str, max_tokens: int) -> str:
        """Call the openjiuwen Model and return raw text.

        Default assumes a chat-style `invoke(messages=[...])`. Adjust to the
        real signature if it differs (e.g. invoke(prompt=...) or .generate())."""
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        result = await self._model.invoke(messages=messages)
        # Extract text from common response shapes:
        if isinstance(result, str):
            return result
        for attr in ("content", "text", "output_text"):
            v = getattr(result, attr, None)
            if isinstance(v, str):
                return v
        msg = getattr(result, "message", None)
        if msg is not None and isinstance(getattr(msg, "content", None), str):
            return msg.content
        if isinstance(result, dict):
            for k in ("content", "text", "output"):
                if isinstance(result.get(k), str):
                    return result[k]
        return str(result)
    # ──────────────────────────────────────────────────────────────────────────

    def complete_text(self, system: str, user: str, max_tokens: int = 512) -> str:
        try:
            return _run_async(self._ainvoke(system, user, max_tokens))
        except Exception as e:
            logger.warning("[ATM] model invoke failed: %s", e)
            raise LLMClientError(str(e)) from e

    def complete_structured(self, system: str, user: str,
                            model: Type[T], max_tokens: int = 1024) -> T:
        schema_hint = json.dumps(model.model_json_schema())
        sys2 = (f"{system}\nReturn ONLY JSON matching this schema, no markdown, "
                f"no prose:\n{schema_hint}")
        raw = self.complete_text(sys2, user, max_tokens)
        cleaned = raw.strip().strip("`").strip()
        if cleaned.startswith("json"):
            cleaned = cleaned[4:].strip()
        try:
            return model.model_validate_json(cleaned)
        except Exception:
            # last resort: find the first {...} block
            import re
            m = re.search(r"\{.*\}", cleaned, re.DOTALL)
            if m:
                return model.model_validate_json(m.group(0))
            raise LLMClientError(f"could not parse structured output: {raw[:200]}")
