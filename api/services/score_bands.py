"""Centralized, configurable classification of matcher scores."""

from enum import StrEnum
from math import isfinite

from api.config import Settings, get_settings


class DecisionBand(StrEnum):
    """Score-only classification; this does not authorize a database merge."""

    AUTO_MATCH = "auto_match"
    REVIEW = "review"
    NO_MATCH = "no_match"


def classify_score(score: object, settings: Settings | None = None) -> DecisionBand:
    """Map a finite score to the active configured development/model thresholds.

    Threshold defaults are provisional settings (0.65 review, 0.95 auto match)
    until Person 2 supplies calibrated model policy. Environment overrides are
    validated by ``Settings`` and reported through configuration.
    """
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        raise TypeError("score must be a finite number between 0 and 1")
    numeric_score = float(score)
    if not isfinite(numeric_score) or not 0 <= numeric_score <= 1:
        raise ValueError("score must be a finite number between 0 and 1")

    active_settings = settings or get_settings()
    if numeric_score >= active_settings.auto_match_threshold:
        return DecisionBand.AUTO_MATCH
    if numeric_score >= active_settings.review_threshold:
        return DecisionBand.REVIEW
    return DecisionBand.NO_MATCH
