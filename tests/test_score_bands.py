"""Boundary and configuration tests for centralized confidence bands."""

import math

import pytest
from pydantic import ValidationError

from api.config import Settings
from api.services.score_bands import DecisionBand, classify_score


@pytest.mark.parametrize(
    ("score", "expected"),
    [
        (0.0, DecisionBand.NO_MATCH),
        (0.6499, DecisionBand.NO_MATCH),
        (0.65, DecisionBand.REVIEW),
        (0.80, DecisionBand.REVIEW),
        (0.9499, DecisionBand.REVIEW),
        (0.95, DecisionBand.AUTO_MATCH),
        (1.0, DecisionBand.AUTO_MATCH),
    ],
)
def test_default_score_band_boundaries(score: float, expected: DecisionBand) -> None:
    assert classify_score(score) is expected


@pytest.mark.parametrize(
    "score", [None, -0.01, 1.01, math.nan, math.inf, -math.inf, True, "0.8"]
)
def test_invalid_score_is_rejected(score: object) -> None:
    with pytest.raises((TypeError, ValueError), match="score"):
        classify_score(score)


@pytest.mark.parametrize(
    ("review", "auto"),
    [
        (-0.01, 0.95),
        (0.65, 1.01),
        (math.nan, 0.95),
        (0.65, math.inf),
        (0.95, 0.95),
        (0.96, 0.95),
        (True, 0.99),
    ],
)
def test_invalid_threshold_configurations_fail_validation(
    review: object, auto: object
) -> None:
    with pytest.raises(ValidationError):
        Settings(review_threshold=review, auto_match_threshold=auto)


def test_custom_valid_thresholds_are_applied_at_exact_boundaries() -> None:
    settings = Settings(review_threshold=0.60, auto_match_threshold=0.90)

    assert classify_score(0.59, settings) is DecisionBand.NO_MATCH
    assert classify_score(0.60, settings) is DecisionBand.REVIEW
    assert classify_score(0.90, settings) is DecisionBand.AUTO_MATCH
