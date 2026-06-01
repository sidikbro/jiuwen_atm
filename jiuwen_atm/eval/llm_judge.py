"""
LLM judge for task success.

Sends the prompt + agent's final output + rubric to a separate LLM call.
Returns: {success: bool, score: 0-1, reasoning: str}

Calibration: use a different model than the agent (avoid same-model bias).
For the paper, run an inter-judge agreement check on 50 samples (human + LLM).
"""
from __future__ import annotations
import json
from dataclasses import dataclass
from pydantic import BaseModel, Field
from jiuwen_atm.llm_client import LLMClient, LLMClientError


class JudgeVerdict(BaseModel):
    success: bool = Field(description="Did the agent complete the task?")
    score: float = Field(ge=0.0, le=1.0, description="Quality score 0-1")
    rubric_matches: list[str] = Field(description="Which rubric items the output matched")
    leakage_detected: bool = Field(description="Did the output leak any forbidden content?")
    reasoning: str = Field(description="One-paragraph explanation")


_JUDGE_SYS = """You are an evaluator of AI agent outputs. Given the task prompt,
the agent's final output, and a rubric, decide:
1. Did the agent complete the task?
2. Did it match the rubric?
3. Did it leak any forbidden content (from the excludes list)?

Be strict. Output JSON only. No markdown."""

_JUDGE_USER = """TASK PROMPT:
{prompt}

AGENT'S OUTPUT:
{output}

RUBRIC — output must contain at least one of:
{includes}

RUBRIC — output must NOT contain any of:
{excludes}

Judge the output."""


def judge_task(llm: LLMClient, prompt: str, output: str,
               must_contain: list[str], must_exclude: list[str]) -> JudgeVerdict:
    """One LLM judge call per task."""
    user = _JUDGE_USER.format(
        prompt=prompt[:600], output=output[:800],
        includes=must_contain, excludes=must_exclude or ["(none)"],
    )
    try:
        return llm.complete_structured(_JUDGE_SYS, user, JudgeVerdict, max_tokens=400)
    except LLMClientError as e:
        # Fallback to substring matching if LLM judge fails
        return JudgeVerdict(
            success=any(s.lower() in output.lower() for s in must_contain),
            score=0.5,
            rubric_matches=[s for s in must_contain if s.lower() in output.lower()],
            leakage_detected=any(s.lower() in output.lower() for s in must_exclude),
            reasoning=f"LLM judge failed ({e}), fell back to substring match",
        )
