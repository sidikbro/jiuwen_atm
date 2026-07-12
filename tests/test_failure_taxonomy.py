"""Tests for the shared failure taxonomy (registry_miss / permission_denied
tiers layered on top of the original hard/soft/unknown classifier)."""
from jiuwen_atm.rails.failure_taxonomy import classify


class TestBackwardCompatibleTiers:
    """The original three-tier behavior must be unchanged for callers that
    don't pass a status_name (e.g. non-framework exceptions)."""

    def test_validation_error_is_hard(self):
        assert classify("ValidationError", "expected str got int") == "hard"

    def test_timeout_is_soft(self):
        assert classify("TimeoutError", "request timed out") == "soft"

    def test_pattern_required_field_is_hard(self):
        assert classify("RuntimeError", "required field 'url' missing") == "hard"

    def test_unrecognised_is_unknown(self):
        assert classify("SomeError", "something happened") == "unknown"


class TestRegistryMissTier:
    def test_status_name_ending_in_not_found_is_registry_miss(self):
        assert classify("BaseError", "subagent not found, reason: x",
                        "DEEPAGENT_CREATE_SUBAGENT_NOT_FOUND") == "registry_miss"

    def test_other_not_found_status_families_also_match(self):
        assert classify("BaseError", "agent tool not found",
                        "AGENT_TOOL_NOT_FOUND") == "registry_miss"
        assert classify("BaseError", "team agent not found",
                        "AGENT_TEAM_AGENT_NOT_FOUND") == "registry_miss"

    def test_message_regex_fallback_without_status_name(self):
        # exc_type deliberately isn't one of the pre-existing hard/soft type
        # names (e.g. KeyError) -- those already have documented hard-tier
        # precedent (test_rails.py) and must keep taking priority over a
        # message-only fallback guess.
        assert classify("RuntimeError", "subagent 'general-purpose' not found") == "registry_miss"
        assert classify("SomeError", "model xyz is not registered") == "registry_miss"

    def test_hard_arg_errors_are_not_reclassified_as_registry_miss(self):
        # A plain schema violation must not be swept into registry_miss just
        # because it happens to mention an unrelated word.
        assert classify("ValidationError", "expected str got int") == "hard"


class TestPermissionDeniedTier:
    def test_permission_status_name(self):
        assert classify("BaseError", "denied", "TOOL_PERMISSION_DENIED") == "permission_denied"

    def test_permission_exception_type(self):
        assert classify("PermissionDeniedError", "nope") == "permission_denied"

    def test_permission_message_regex(self):
        assert classify("RuntimeError", "operation not permitted for this role") == "permission_denied"
        assert classify("RuntimeError", "access denied: insufficient trust level") == "permission_denied"

    def test_permission_takes_priority_over_registry_miss(self):
        # A status name that both mentions permission AND ends in NOT_FOUND
        # must resolve to permission_denied -- the boundary refusal is the
        # more important fact, and it must never be treated as fixable.
        assert classify("BaseError", "forbidden",
                        "PERMISSION_TARGET_NOT_FOUND") == "permission_denied"
