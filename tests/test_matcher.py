"""Deterministic unit tests for the synthetic matcher adapter."""

from api.services.matcher import StubMatcher


def test_stub_returns_high_confidence_synthetic_fixture() -> None:
    results = StubMatcher().find_matches({"record_id": "SYN_QUERY_HIGH"}, 5)

    assert len(results) == 1
    assert results[0]["record_id"] == "SYN_REC_001"
    assert results[0]["score"] == 0.97


def test_stub_returns_ambiguous_candidates_in_descending_order() -> None:
    results = StubMatcher().find_matches({"record_id": "SYN_QUERY_AMBIGUOUS"}, 5)

    assert [item["record_id"] for item in results] == ["SYN_REC_010", "SYN_REC_011"]
    assert results[0]["score"] > results[1]["score"]


def test_stub_has_low_confidence_and_lookalike_scenarios() -> None:
    matcher = StubMatcher()

    low = matcher.find_matches({"record_id": "SYN_QUERY_LOW"}, 5)
    lookalikes = matcher.find_matches({"record_id": "SYN_QUERY_LOOKALIKE"}, 5)

    assert low[0]["score"] == 0.36
    assert len(lookalikes) == 2
    assert all(item["features"]["dob_match"] is False for item in lookalikes)


def test_stub_has_high_score_conflicting_identifier_scenario() -> None:
    result = StubMatcher().find_matches({"record_id": "SYN_QUERY_CONFLICT"}, 5)

    assert len(result) == 1
    assert result[0]["score"] == 0.98
    assert result[0]["features"]["identifier_conflict"] is True


def test_stub_supports_minimal_query_and_no_candidates() -> None:
    matcher = StubMatcher()

    minimal = matcher.find_matches({"record_id": "SYN_QUERY_MINIMAL"}, 5)
    no_matches = matcher.find_matches({"record_id": "SYN_QUERY_NONE"}, 5)

    assert len(minimal) == 1
    assert no_matches == ()


def test_stub_results_are_deterministic_and_candidate_limit_is_respected() -> None:
    matcher = StubMatcher()
    record = {"record_id": "SYN_QUERY_AMBIGUOUS"}

    first = matcher.find_matches(record, 1)
    second = matcher.find_matches(record, 1)

    assert first == second
    assert len(first) == 1
    assert matcher.mode == "stub"
    assert matcher.model_version is None
