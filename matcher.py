"""Module 4 Inference & API Integration: ML Patient Matcher.

Implements :class:`MLMatchingEngine` (satisfying
:class:`api.services.matcher.MatchingEngine`) and :class:`PatientMatcher`
(satisfying :class:`api.services.matcher.Matcher`), bridging Person 2's
normalisation, blocking, 34-feature engineering, and trained classifier
artifact with Person 3's FastAPI matching and safety-recommendation contracts.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from api.config import Settings
from api.services.matcher import (
    CandidateOutput,
    MatcherMode,
    PatientInput,
    RealMatcher,
)
from api.services.score_bands import classify_score
from blocking import (
    STRATEGY_DOB_FIRST_INITIAL,
    STRATEGY_NAME_TRIGRAM,
    STRATEGY_PHONE_LAST_7,
    STRATEGY_PHONETIC_SURNAME_BIRTH_YEAR,
    STRATEGY_SORTED_NAME_TOKENS,
    BlockingConfig,
    extract_name_trigrams,
    keys_dob_first_initial,
    keys_phone_last_7,
    keys_phonetic_surname_birth_year,
    keys_sorted_name_tokens,
)
from classifier import (
    DEFAULT_ARTIFACT_PATH,
    FEATURE_NAMES,
    ModelArtifact,
    load_model_artifact,
    predict_probabilities,
    records_to_index,
)
from features import FeatureConfig, extract_pair_features

__all__ = [
    "MLMatchingEngine",
    "PatientMatcher",
    "load_ml_matcher",
]


def _first_present(record: Mapping[str, Any], *keys: str) -> Any:
    """Return the first non-None value among *keys* in *record*."""
    for key in keys:
        val = record.get(key)
        if val is not None:
            return val
    return None


def adapt_query_record(
    record: Mapping[str, Any],
    *,
    id_column: str = "source_record_id",
) -> tuple[str, dict[str, Any]]:
    """Adapt an API or dataset patient record into the canonical 9-column schema."""
    if not isinstance(record, Mapping):
        raise TypeError(f"record must be a mapping, got {type(record).__name__}.")

    raw_id = _first_present(record, id_column, "record_id")
    query_id = str(raw_id).strip() if raw_id is not None and str(raw_id).strip() else "__QUERY__"

    patient_name = _first_present(record, "patient_name", "full_name")
    if patient_name is None:
        name_parts = [
            str(part).strip()
            for part in (
                record.get("first_name"),
                record.get("middle_name"),
                record.get("last_name"),
            )
            if part is not None and str(part).strip()
        ]
        if name_parts:
            patient_name = " ".join(name_parts)

    date_of_birth = _first_present(record, "date_of_birth", "dob", "date_of_birth_raw")
    if date_of_birth is not None and not isinstance(date_of_birth, str):
        date_of_birth = date_of_birth.isoformat() if hasattr(date_of_birth, "isoformat") else str(date_of_birth)

    gender = _first_present(record, "gender", "sex", "gender_raw")
    phone_number = _first_present(record, "phone_number", "contact_phone", "phone_number_raw")
    address = _first_present(record, "address", "residential_address", "address_raw")
    postal_code = record.get("postal_code")
    if address is not None and postal_code is not None and str(postal_code).strip():
        address_str = f"{address} {postal_code}"
    else:
        address_str = address

    insurance_member_number = _first_present(
        record,
        "insurance_member_number",
        "insurance_member_number_raw",
        "insurance_member_partial",
        "insurance_partial_id",
    )

    adapted: dict[str, Any] = {
        id_column: query_id,
        "patient_name": patient_name,
        "date_of_birth": date_of_birth,
        "gender": gender,
        "phone_number": phone_number,
        "address": address_str,
        "insurance_member_number": insurance_member_number,
        "source_system": record.get("source_system"),
        "record_date": record.get("record_date"),
    }
    return query_id, adapted


class MLMatchingEngine:
    """Blocking-indexed ML inference engine implementing ``MatchingEngine``.

    Builds an in-memory multi-pass blocking index over *corpus_records* once at
    initialization, then retrieves and scores candidate matches for incoming
    query records using the trained :class:`classifier.ModelArtifact` and the
    34 similarity features from :mod:`features`.
    """

    def __init__(
        self,
        artifact: ModelArtifact,
        corpus_records: Iterable[Mapping[str, Any]] | pd.DataFrame,
        *,
        blocking_config: BlockingConfig | None = None,
        feature_config: FeatureConfig | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.artifact = artifact
        self.blocking_config = blocking_config or BlockingConfig()
        self.feature_config = feature_config or FeatureConfig()
        self._settings = settings

        self._corpus_index: dict[str, Mapping[str, Any]] = records_to_index(
            corpus_records, id_column=self.blocking_config.id_column
        )
        self._buckets: dict[str, dict[str, list[str]]] = {
            strategy: defaultdict(list)
            for strategy in self.blocking_config.strategies
            if strategy != STRATEGY_NAME_TRIGRAM
        }
        self._trigram_index: dict[str, list[str]] = defaultdict(list)
        self._trigrams_by_id: dict[str, frozenset[str]] = {}
        self._build_blocking_index()

    def _build_blocking_index(self) -> None:
        cfg = self.blocking_config
        bucket_fns = {
            STRATEGY_PHONETIC_SURNAME_BIRTH_YEAR: keys_phonetic_surname_birth_year,
            STRATEGY_DOB_FIRST_INITIAL: keys_dob_first_initial,
            STRATEGY_PHONE_LAST_7: keys_phone_last_7,
            STRATEGY_SORTED_NAME_TOKENS: keys_sorted_name_tokens,
        }
        use_trigram = STRATEGY_NAME_TRIGRAM in cfg.strategies

        for rec_id, rec in self._corpus_index.items():
            for strategy, key_fn in bucket_fns.items():
                if strategy not in self._buckets:
                    continue
                for key in dict.fromkeys(key_fn(rec, config=cfg)):
                    self._buckets[strategy][key].append(rec_id)
            if use_trigram:
                grams = extract_name_trigrams(
                    rec.get(cfg.name_column), n=cfg.trigram_size
                )
                self._trigrams_by_id[rec_id] = grams
                for gram in grams:
                    self._trigram_index[gram].append(rec_id)

    def _retrieve_candidate_ids(
        self, query_id: str, adapted_query: Mapping[str, Any]
    ) -> list[str]:
        cfg = self.blocking_config
        candidate_ids: set[str] = set()

        bucket_fns = {
            STRATEGY_PHONETIC_SURNAME_BIRTH_YEAR: keys_phonetic_surname_birth_year,
            STRATEGY_DOB_FIRST_INITIAL: keys_dob_first_initial,
            STRATEGY_PHONE_LAST_7: keys_phone_last_7,
            STRATEGY_SORTED_NAME_TOKENS: keys_sorted_name_tokens,
        }
        for strategy, key_fn in bucket_fns.items():
            if strategy not in self._buckets:
                continue
            strategy_buckets = self._buckets[strategy]
            for key in dict.fromkeys(key_fn(adapted_query, config=cfg)):
                bucket = strategy_buckets.get(key)
                if not bucket:
                    continue
                if cfg.max_block_size is not None and len(bucket) > cfg.max_block_size:
                    continue
                candidate_ids.update(bucket)

        if STRATEGY_NAME_TRIGRAM in cfg.strategies:
            query_grams = extract_name_trigrams(
                adapted_query.get(cfg.name_column), n=cfg.trigram_size
            )
            if query_grams:
                trigram_cap = (
                    cfg.max_trigram_df
                    if cfg.max_trigram_df is not None
                    else cfg.max_block_size
                )
                shared_counts: Counter[str] = Counter()
                for gram in query_grams:
                    bucket = self._trigram_index.get(gram)
                    if not bucket:
                        continue
                    if trigram_cap is not None and len(bucket) > trigram_cap:
                        continue
                    for cand_id in bucket:
                        shared_counts[cand_id] += 1
                len_q = len(query_grams)
                for cand_id, shared in shared_counts.items():
                    len_c = len(self._trigrams_by_id.get(cand_id, ()))
                    union = len_q + len_c - shared
                    jaccard = shared / union if union > 0 else 0.0
                    if jaccard >= cfg.trigram_threshold:
                        candidate_ids.add(cand_id)

        candidate_ids.discard(query_id)
        return sorted(candidate_ids)

    def find_matches(
        self,
        record: PatientInput,
        k: int,
        *,
        settings: Settings | None = None,
    ) -> Sequence[CandidateOutput]:
        """Retrieve, featurise, and score top-*k* candidate records."""
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError("k must be a positive integer.")

        active_settings = settings if settings is not None else self._settings
        query_id, adapted_query = adapt_query_record(
            record, id_column=self.blocking_config.id_column
        )
        candidate_ids = self._retrieve_candidate_ids(query_id, adapted_query)
        if not candidate_ids:
            return ()

        feature_dicts: list[dict[str, float | int]] = []
        X = np.empty((len(candidate_ids), len(FEATURE_NAMES)), dtype=np.float64)
        for idx, cand_id in enumerate(candidate_ids):
            feat = extract_pair_features(
                adapted_query,
                self._corpus_index[cand_id],
                config=self.feature_config,
            )
            feature_dicts.append(feat)
            X[idx] = [float(feat[name]) for name in self.artifact.feature_names]

        scores = predict_probabilities(self.artifact.model, X)

        scored: list[tuple[float, str, dict[str, Any]]] = []
        for cand_id, score_val, feat_dict in zip(candidate_ids, scores, feature_dicts):
            score = float(score_val)
            candidate: dict[str, Any] = {
                "record_id": cand_id,
                "score": score,
                "features": feat_dict,
            }
            if active_settings is not None:
                candidate["band"] = classify_score(score, active_settings)
            scored.append((score, cand_id, candidate))

        scored.sort(key=lambda item: (-item[0], item[1]))
        return tuple(item[2] for item in scored[:k])


class PatientMatcher:
    """API-ready ML matcher implementing :class:`api.services.matcher.Matcher`."""

    mode: MatcherMode = "ml"

    def __init__(
        self,
        engine: MLMatchingEngine,
        *,
        model_version: str | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.engine = engine
        self._model_version = model_version or engine.artifact.model_version
        self._settings = settings

    @property
    def model_version(self) -> str:
        return self._model_version

    def find_matches(
        self, record: PatientInput, k: int
    ) -> Sequence[CandidateOutput]:
        return self.engine.find_matches(record, k, settings=self._settings)


def load_ml_matcher(
    corpus_records: Iterable[Mapping[str, Any]] | pd.DataFrame,
    *,
    artifact_path: Path | str = DEFAULT_ARTIFACT_PATH,
    blocking_config: BlockingConfig | None = None,
    feature_config: FeatureConfig | None = None,
    settings: Settings | None = None,
) -> RealMatcher:
    """Load a persisted :class:`ModelArtifact` and return a configured :class:`RealMatcher`."""
    artifact = load_model_artifact(artifact_path)
    engine = MLMatchingEngine(
        artifact=artifact,
        corpus_records=corpus_records,
        blocking_config=blocking_config,
        feature_config=feature_config,
        settings=settings,
    )
    return RealMatcher(engine=engine, model_version=artifact.model_version)
