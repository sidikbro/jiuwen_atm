"""LLM client abstraction — swap DeepSeek, OpenAI, or mock."""
from __future__ import annotations
from abc import ABC, abstractmethod
from typing import TypeVar, Type
import json, os
from pydantic import BaseModel
from jiuwen_atm import config
T = TypeVar("T", bound=BaseModel)

class LLMClient(ABC):
    @abstractmethod
    def complete_structured(self, system: str, user: str,
                            model: Type[T], max_tokens: int = 1024) -> T: ...
    @abstractmethod
    def complete_text(self, system: str, user: str, max_tokens: int = 512) -> str: ...

class LLMClientError(Exception): pass

class OpenAICompatibleClient(LLMClient):
    """Works with DeepSeek (recommended), OpenAI, or any OpenAI-compatible API."""
    def __init__(self, api_key: str, base_url: str, model: str):
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("pip install openai")
        self._client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model

    def complete_structured(self, system, user, response_model, max_tokens=1024):
        schema = response_model.model_json_schema()
        full_sys = (f"{system}\n\nRespond ONLY with valid JSON matching this schema "
                    f"(no markdown, no preamble):\n{json.dumps(schema, indent=2)}")
        raw = self.complete_text(full_sys, user, max_tokens).strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"): raw = raw[4:]
        try:
            return response_model.model_validate_json(raw.strip())
        except Exception as e:
            raise LLMClientError(f"Parse failed: {e}\nRaw: {raw[:300]}")

    def complete_text(self, system, user, max_tokens=512):
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role":"system","content":system},{"role":"user","content":user}],
            max_tokens=max_tokens, temperature=config.LLM_JUDGE_TEMPERATURE,
        )
        return resp.choices[0].message.content or ""


class MockLLMClient(LLMClient):
    """Deterministic mock for tests. Register responses by model class name."""
    def __init__(self):
        self._responses: dict[str, BaseModel|str] = {}
        self._calls: list[dict] = []

    def register(self, key: str, response: BaseModel|str) -> None:
        self._responses[key] = response

    def complete_structured(self, system, user, response_model, max_tokens=1024):
        self._calls.append({"type":"structured","model":response_model.__name__})
        key = response_model.__name__
        if key not in self._responses:
            raise LLMClientError(f"No response registered for '{key}'")
        r = self._responses[key]
        return r if isinstance(r, response_model) else response_model.model_validate_json(r)

    def complete_text(self, system, user, max_tokens=512):
        self._calls.append({"type":"text"})
        return self._responses.get("text", "mock")

    @property
    def call_count(self) -> int: return len(self._calls)


def default_client() -> LLMClient:
    key = os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not key:
        import warnings; warnings.warn("No API key — using MockLLMClient")
        return MockLLMClient()
    return OpenAICompatibleClient(
        api_key=key,
        base_url=config.LLM_BASE_URL,
        model=config.LLM_MODEL,
    )
