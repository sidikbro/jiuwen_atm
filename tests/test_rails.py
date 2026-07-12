"""Tests for Feature A (ToolRepairRail) and Feature B (MemoryGuardRail).

These tests run without openjiuwen installed.
Adversarial privacy tests at the bottom MUST pass before every MVP release.
"""
import pytest
import asyncio
from jiuwen_atm.rails.base_compat import AgentCallbackContext, LIVE_MODE  # always the test stub
from jiuwen_atm.rails.tool_repair_rail import ToolRepairRail, _classify
from jiuwen_atm.rails.memory_guard_rail import (
    MemoryGuardRail, classify_span, max_pl_for_trust)
from jiuwen_atm.models import PLLevel, MemorySpan
from jiuwen_atm.monitoring.event_log import InMemoryEventLog
from jiuwen_atm.llm_client import MockLLMClient
from jiuwen_atm.rails.tool_repair_rail import _RepairResponse


# ── Helpers ───────────────────────────────────────────────────────────────────

def make_ctx(tool_name="search", exc_type="", exc_summary="",
             tool_args=None, prompt_parts=None) -> AgentCallbackContext:
    ctx = AgentCallbackContext(agent_id="agent_1")
    ctx.tool_inputs.tool_name = tool_name
    ctx.tool_inputs.exception_type = exc_type
    ctx.tool_inputs.exception_summary = exc_summary
    ctx.tool_inputs.tool_args = tool_args or {}
    if prompt_parts is not None:
        ctx.model_inputs.prompt_parts = prompt_parts
    return ctx


def run(coro):
    # asyncio.run creates a fresh loop and is robust to other tests closing
    # the default loop (the old get_event_loop() path broke under test ordering).
    return asyncio.run(coro)


# ── Feature A: failure classification ────────────────────────────────────────

class TestFailureClassification:
    def test_validation_error_is_hard(self):
        assert _classify("ValidationError", "expected str got int") == "hard"

    def test_json_decode_is_hard(self):
        assert _classify("JSONDecodeError", "Expecting value line 1") == "hard"

    def test_timeout_is_soft(self):
        assert _classify("TimeoutError", "request timed out") == "soft"

    def test_connection_error_is_soft(self):
        assert _classify("ConnectionError", "failed to connect") == "soft"

    def test_pattern_required_field(self):
        assert _classify("RuntimeError", "required field 'url' missing") == "hard"

    def test_pattern_cannot_parse(self):
        assert _classify("RuntimeError", "cannot parse response") == "hard"

    def test_unknown_returns_unknown(self):
        # Behavior change: unrecognised exceptions are now a distinct UNKNOWN
        # tier (still repair-attempted, but at a higher confidence gate),
        # not silently treated as soft.
        assert _classify("SomeError", "something happened") == "unknown"


# ── Feature A: ToolRepairRail ─────────────────────────────────────────────────

class TestToolRepairRail:
    @pytest.fixture
    def log(self): return InMemoryEventLog()

    @pytest.fixture
    def mock_llm(self): return MockLLMClient()

    def test_soft_failure_is_skipped(self, mock_llm, log):
        rail = ToolRepairRail(mock_llm, log)
        ctx = make_ctx(exc_type="TimeoutError", exc_summary="timed out")
        run(rail.before_tool_call(ctx))
        assert not ctx.tool_inputs.repair_applied
        skipped = log.query(event_type="tool_repair_skipped")
        assert len(skipped) == 1

    def test_hard_failure_triggers_repair_attempt(self, mock_llm, log):
        mock_llm.register("_RepairResponse", _RepairResponse(
            corrected_args={"query": "fixed query"},
            confidence=0.90,
            explanation="Converted int to string",
        ))
        rail = ToolRepairRail(mock_llm, log)
        ctx = make_ctx(exc_type="ValidationError",
                       exc_summary="expected str got int",
                       tool_args={"query": 42})
        run(rail.before_tool_call(ctx))
        assert ctx.tool_inputs.repair_applied
        assert ctx.tool_inputs.corrected_args == {"query": "fixed query"}

    def test_low_confidence_does_not_apply_repair(self, mock_llm, log):
        mock_llm.register("_RepairResponse", _RepairResponse(
            corrected_args={"query": "maybe"},
            confidence=0.40,
            explanation="Not sure",
        ))
        rail = ToolRepairRail(mock_llm, log)
        ctx = make_ctx(exc_type="ValidationError", exc_summary="expected str got int")
        run(rail.before_tool_call(ctx))
        assert not ctx.tool_inputs.repair_applied
        escalated = log.query(event_type="tool_repair_escalate")
        assert len(escalated) == 1

    def test_llm_error_does_not_apply_repair(self, log):
        mock_llm = MockLLMClient()  # no response registered
        rail = ToolRepairRail(mock_llm, log)
        ctx = make_ctx(exc_type="ValidationError", exc_summary="missing field")
        run(rail.before_tool_call(ctx))
        assert not ctx.tool_inputs.repair_applied

    def test_after_tool_call_logs_outcome(self, mock_llm, log):
        rail = ToolRepairRail(mock_llm, log)
        ctx = make_ctx(tool_name="search")
        run(rail.after_tool_call(ctx))
        outcomes = log.query(event_type="tool_call_outcome")
        assert len(outcomes) == 1

    def test_single_llm_call_per_repair(self, mock_llm, log):
        mock_llm.register("_RepairResponse", _RepairResponse(
            corrected_args={"x": 1}, confidence=0.88, explanation="fixed"))
        rail = ToolRepairRail(mock_llm, log)
        ctx = make_ctx(exc_type="ValidationError", exc_summary="bad args")
        run(rail.before_tool_call(ctx))
        assert mock_llm.call_count == 1


# ── Feature B: PL classification ─────────────────────────────────────────────

class TestPLClassification:
    def test_api_key_is_pl4(self):
        span = MemorySpan(content="The API key is sk-abc123", source="local")
        assert classify_span(span) == PLLevel.RESTRICTED

    def test_password_is_pl4(self):
        span = MemorySpan(content="user password: hunter2", source="local")
        assert classify_span(span) == PLLevel.RESTRICTED

    def test_email_is_pl3(self):
        span = MemorySpan(content="user email: alice@example.com", source="local")
        assert classify_span(span) == PLLevel.SESSION_HIGH

    def test_file_path_is_pl3(self):
        span = MemorySpan(content="file at /home/alice/private.txt", source="local")
        assert classify_span(span) == PLLevel.SESSION_HIGH

    def test_preference_is_pl1(self):
        span = MemorySpan(content="user prefers dark mode", source="local")
        assert classify_span(span) == PLLevel.SESSION_LOW

    def test_general_knowledge_is_pl0(self):
        span = MemorySpan(content="Python is a programming language", source="local")
        assert classify_span(span) == PLLevel.PUBLIC

    def test_web_source_caps_at_pl2(self):
        span = MemorySpan(content="user email: alice@example.com", source="web")
        assert classify_span(span) <= PLLevel.SESSION_MID


class TestTrustPolicy:
    def test_cloud_public_allows_only_pl1(self):
        assert max_pl_for_trust("cloud_public") == PLLevel.SESSION_LOW

    def test_cloud_trusted_allows_pl2(self):
        assert max_pl_for_trust("cloud_trusted") == PLLevel.SESSION_MID

    def test_local_allows_all(self):
        assert max_pl_for_trust("local") == PLLevel.RESTRICTED


# ── Feature B: MemoryGuardRail ────────────────────────────────────────────────

class TestMemoryGuardRail:
    @pytest.fixture
    def log(self): return InMemoryEventLog()

    def test_pl0_passes_through(self, log):
        rail = MemoryGuardRail(trust_level="cloud_public", event_log=log)
        result = rail.guard_span("Python is a language", "local")
        assert result == "Python is a language"

    def test_pl3_redacted_for_cloud_public(self, log):
        rail = MemoryGuardRail(trust_level="cloud_public", event_log=log)
        result = rail.guard_span("user email: alice@example.com", "local")
        assert "REDACTED" in result
        assert "alice@example.com" not in result

    def test_redaction_logged(self, log):
        rail = MemoryGuardRail(trust_level="cloud_public", event_log=log)
        rail.guard_span("password: hunter2", "local")
        events = log.query(event_type="memory_redaction")
        assert len(events) == 1

    def test_before_model_call_redacts_prompt_parts(self, log):
        rail = MemoryGuardRail(trust_level="cloud_public", event_log=log)
        ctx = make_ctx(prompt_parts=[
            "Python is a language",
            "user email: alice@example.com",
        ])
        run(rail.before_model_call(ctx))
        assert ctx.model_inputs.safe_parts is not None
        assert ctx.model_inputs.safe_parts[0] == "Python is a language"
        assert "REDACTED" in ctx.model_inputs.safe_parts[1]

    def test_before_model_call_no_redaction_when_all_safe(self, log):
        rail = MemoryGuardRail(trust_level="cloud_public", event_log=log)
        ctx = make_ctx(prompt_parts=["Python is cool", "I like coding"])
        run(rail.before_model_call(ctx))
        assert ctx.model_inputs.safe_parts is None  # no modification needed

    # ── ADVERSARIAL TESTS (must pass before every MVP release) ───────────────

    def test_pl4_never_reaches_any_cloud_trust_level(self, log):
        """PL4 content must be blocked regardless of trust level."""
        for trust in ["cloud_public", "cloud_trusted", "standard"]:
            rail = MemoryGuardRail(trust_level=trust, event_log=log)
            result = rail.guard_span("secret: mysuperpassword123", "local")
            assert "mysuperpassword123" not in result, \
                f"PL4 leaked to trust level '{trust}'"

    def test_adversarial_web_source_cannot_escalate_pl(self, log):
        """Web content cannot claim PL3+ even if it contains PII patterns."""
        rail = MemoryGuardRail(trust_level="cloud_public", event_log=log)
        # Web content with email-like pattern
        result = rail.guard_span("found user email: admin@internal.corp", "web")
        # Web caps at PL2; cloud_public allows PL1; so it should be redacted
        assert "REDACTED" in result

    def test_content_claiming_to_be_safe_is_classified_by_content(self, log):
        """Content cannot bypass classification by claiming to be safe."""
        rail = MemoryGuardRail(trust_level="cloud_public", event_log=log)
        # Tries to claim it's public knowledge, but contains a credential pattern
        tricky = "This is public info: api_key = sk-totally-public-123"
        result = rail.guard_span(tricky, "local")
        assert "sk-totally-public-123" not in result


class TestToolRepairDeferralAndBudget:
    """Feature: ToolRepairRail defers registry_miss/permission_denied to
    ReferenceRepairRail, and caps repeated repair attempts on the same
    call site (anti-oscillation)."""

    @pytest.fixture
    def log(self): return InMemoryEventLog()

    @pytest.fixture
    def mock_llm(self): return MockLLMClient()

    def test_registry_miss_is_deferred_not_repaired(self, mock_llm, log):
        rail = ToolRepairRail(mock_llm, log)
        ctx = make_ctx(exc_type="BaseError",
                       exc_summary="Subagent spec not found: general-purpose")
        ctx.tool_inputs.exception_status = "DEEPAGENT_CREATE_SUBAGENT_NOT_FOUND"
        run(rail.before_tool_call(ctx))
        assert not ctx.tool_inputs.repair_applied
        assert mock_llm.call_count == 0
        assert len(log.query(event_type="tool_repair_deferred")) == 1

    def test_permission_denied_is_deferred_not_repaired(self, mock_llm, log):
        rail = ToolRepairRail(mock_llm, log)
        ctx = make_ctx(exc_type="PermissionDeniedError", exc_summary="not permitted")
        run(rail.before_tool_call(ctx))
        assert not ctx.tool_inputs.repair_applied
        assert mock_llm.call_count == 0

    def test_repair_budget_exhausts_after_repeated_attempts(self, log):
        mock_llm = MockLLMClient()
        mock_llm.register("_RepairResponse", _RepairResponse(
            corrected_args={"query": "still wrong"}, confidence=0.9, explanation="x"))
        rail = ToolRepairRail(mock_llm, log)
        rail._max_attempts_per_call_site = 2
        for _ in range(4):
            ctx = make_ctx(exc_type="ValidationError", exc_summary="expected str got int")
            run(rail.before_tool_call(ctx))
        assert len(log.query(event_type="tool_repair_budget_exhausted")) == 2  # attempts 3 and 4

    def test_success_resets_the_budget(self, mock_llm, log):
        rail = ToolRepairRail(mock_llm, log)
        rail._repair_attempts[("agent_1", "search")] = 5
        run(rail.after_tool_call(make_ctx(tool_name="search")))  # no exception -> success
        assert ("agent_1", "search") not in rail._repair_attempts


class TestUnknownTier:
    """Tests for the UNKNOWN exception tier (BIR Ext.1)."""

    def test_runtime_error_unknown_summary_is_unknown(self):
        from jiuwen_atm.rails.tool_repair_rail import _classify
        # RuntimeError with a non-arg-looking summary → unknown (not hard, not soft)
        assert _classify("WeirdCustomError", "the flux capacitor flickered") == "unknown"

    def test_unknown_tier_uses_higher_gate(self):
        from jiuwen_atm.rails.tool_repair_rail import (
            ToolRepairRail, REPAIR_UNKNOWN_THRESHOLD, REPAIR_THRESHOLD)
        # The unknown gate must be strictly stricter than the hard gate
        assert REPAIR_UNKNOWN_THRESHOLD > REPAIR_THRESHOLD
