"""Incremental patient entity index backed by multi-pass blocking.

Maintains a mutable in-memory index of committed patient records and their
stable master/predicted entity identifiers, supporting:

- Exact preservation of existing entity IDs and raw source records.
- Efficient candidate retrieval across the 5 blocking strategies from
  :mod:`blocking` (with ``max_trigram_df`` stop-trigram pruning) without
  all-pairs scanning or rebuilding the full index.
- Incremental addition of newly linked or newly created entities.
- Atomic state persistence and batch checkpoint tracking for idempotent
  retries and crash-safe resumption.
- Optional export to ``evaluation``-compatible CSV and ``matching.*``
  PostgreSQL tables using :func:`db.connection.connect_matcher`.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import Any

import pandas as pd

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
from matcher import adapt_query_record

__all__ = [
    "CandidateMatch",
    "DuplicateEntityRecordError",
    "EntityIndex",
]


class DuplicateEntityRecordError(ValueError):
    """Raised when attempting to add a duplicate or conflicting source_record_id."""


@dataclass(frozen=True)
class CandidateMatch:
    """One deduplicated candidate record retrieved from the entity index."""

    record_id: str
    entity_id: str
    strategies: tuple[str, ...]
    blocking_keys: tuple[tuple[str, str], ...]


def _bucket_fns(cfg: BlockingConfig) -> dict[str, Any]:
    return {
        STRATEGY_PHONETIC_SURNAME_BIRTH_YEAR: keys_phonetic_surname_birth_year,
        STRATEGY_DOB_FIRST_INITIAL: keys_dob_first_initial,
        STRATEGY_PHONE_LAST_7: keys_phone_last_7,
        STRATEGY_SORTED_NAME_TOKENS: keys_sorted_name_tokens,
    }


def _clean_record_dict(raw: Mapping[str, Any], *, id_column: str) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Return ``(record_id, preserved_raw_copy, blocking_adapted_copy)``."""
    preserved = {str(k): _json_safe_scalar(v) for k, v in raw.items()}
    qid, adapted = adapt_query_record(preserved, id_column=id_column)
    if id_column not in preserved or preserved.get(id_column) in (None, ""):
        preserved[id_column] = qid
    return str(qid), preserved, adapted


def _json_safe_scalar(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, float) and pd.isna(value):
        return None
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        try:
            value = value.item()
        except (TypeError, ValueError):
            value = str(value)
    if isinstance(value, float) and pd.isna(value):
        return None
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


class EntityIndex:
    """Mutable, thread-safe entity registry and multi-pass blocking index."""

    def __init__(
        self,
        *,
        blocking_config: BlockingConfig | None = None,
        entity_prefix: str = "ENT_",
    ) -> None:
        self.blocking_config = blocking_config or BlockingConfig()
        if not entity_prefix or not entity_prefix.strip():
            raise ValueError("entity_prefix must be a non-empty string.")
        self.entity_prefix = entity_prefix.strip()
        self._lock = RLock()

        self._records: dict[str, dict[str, Any]] = {}
        self._adapted_records: dict[str, dict[str, Any]] = {}
        self._record_to_entity: dict[str, str] = {}
        self._entity_to_records: dict[str, set[str]] = defaultdict(set)
        self._record_metadata: dict[str, dict[str, Any]] = {}
        self._pending_reviews: dict[str, dict[str, Any]] = {}
        self._batch_states: dict[str, dict[str, Any]] = {}
        self._next_entity_seq: int = 1

        self._buckets: dict[str, dict[str, list[str]]] = {
            strategy: defaultdict(list)
            for strategy in self.blocking_config.strategies
            if strategy != STRATEGY_NAME_TRIGRAM
        }
        self._trigram_index: dict[str, list[str]] = defaultdict(list)
        self._trigrams_by_id: dict[str, frozenset[str]] = {}

    @property
    def record_count(self) -> int:
        with self._lock:
            return len(self._records)

    @property
    def entity_count(self) -> int:
        with self._lock:
            return len(self._entity_to_records)

    @property
    def assignments(self) -> dict[str, str]:
        with self._lock:
            return dict(self._record_to_entity)

    @property
    def pending_reviews(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {k: dict(v) for k, v in self._pending_reviews.items()}

    def has_record(self, record_id: str) -> bool:
        with self._lock:
            return record_id in self._records

    def is_pending_review(self, record_id: str) -> bool:
        with self._lock:
            return record_id in self._pending_reviews

    def get_record(self, record_id: str) -> dict[str, Any]:
        with self._lock:
            if record_id not in self._records:
                raise KeyError(f"Record '{record_id}' not found in EntityIndex.")
            return dict(self._records[record_id])

    def get_entity_id(self, record_id: str) -> str | None:
        with self._lock:
            return self._record_to_entity.get(record_id)

    def get_entity_records(self, entity_id: str) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._entity_to_records.get(entity_id, ())))

    def get_batch_state(self, batch_id: str) -> dict[str, Any] | None:
        with self._lock:
            state = self._batch_states.get(batch_id)
            return json.loads(json.dumps(state)) if state is not None else None

    def set_batch_state(self, batch_id: str, state: Mapping[str, Any]) -> None:
        with self._lock:
            self._batch_states[str(batch_id)] = json.loads(json.dumps(dict(state)))

    def init_batch_checkpoint(
        self,
        batch_id: str,
        batch_digest: str,
        *,
        existing_committed: Mapping[str, Mapping[str, Any]] | None = None,
        existing_results: list[dict[str, Any]] | None = None,
    ) -> None:
        """Initialize or reset an ``in_progress`` batch checkpoint in O(N) once per batch."""
        with self._lock:
            self._batch_states[str(batch_id)] = {
                "status": "in_progress",
                "batch_digest": batch_digest,
                "committed_by_id": dict(existing_committed or {}),
                "results": list(existing_results or []),
            }

    def append_batch_checkpoint(
        self,
        batch_id: str,
        record_id: str,
        record_digest: str,
        result_dict: dict[str, Any],
    ) -> None:
        """Append one committed record outcome to the batch checkpoint in O(1)."""
        with self._lock:
            state = self._batch_states[str(batch_id)]
            state["committed_by_id"][str(record_id)] = {
                "digest": record_digest,
                "result": result_dict,
            }
            state["results"].append(result_dict)

    def complete_batch_checkpoint(self, batch_id: str) -> None:
        """Mark an active batch checkpoint as ``completed``."""
        with self._lock:
            self._batch_states[str(batch_id)]["status"] = "completed"

    def allocate_new_entity_id(self) -> str:
        """Generate the next collision-free stable entity identifier."""
        with self._lock:
            while True:
                candidate = f"{self.entity_prefix}{self._next_entity_seq:06d}"
                self._next_entity_seq += 1
                if candidate not in self._entity_to_records:
                    return candidate

    def add_record(
        self,
        record: Mapping[str, Any],
        entity_id: str,
        *,
        confidence_score: float | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> str:
        """Validate, store, and index a record under *entity_id* incrementally."""
        if not isinstance(entity_id, str) or not entity_id.strip():
            raise ValueError("entity_id must be a non-empty string.")
        clean_entity_id = entity_id.strip()

        cfg = self.blocking_config
        rec_id, preserved, adapted = _clean_record_dict(
            record, id_column=cfg.id_column
        )

        with self._lock:
            if rec_id in self._records:
                existing_entity = self._record_to_entity[rec_id]
                raise DuplicateEntityRecordError(
                    f"Record '{rec_id}' already exists in EntityIndex "
                    f"(entity_id={existing_entity!r})."
                )

            self._records[rec_id] = preserved
            self._adapted_records[rec_id] = adapted
            self._record_to_entity[rec_id] = clean_entity_id
            self._entity_to_records[clean_entity_id].add(rec_id)
            self._pending_reviews.pop(rec_id, None)

            meta_entry = dict(metadata or {})
            if confidence_score is not None:
                meta_entry["confidence_score"] = float(confidence_score)
            self._record_metadata[rec_id] = meta_entry

            self._index_adapted_record_locked(rec_id, adapted)
            return rec_id

    def _index_adapted_record_locked(
        self, rec_id: str, adapted: Mapping[str, Any]
    ) -> None:
        cfg = self.blocking_config
        for strategy, key_fn in _bucket_fns(cfg).items():
            if strategy not in self._buckets:
                continue
            for key in dict.fromkeys(key_fn(adapted, config=cfg)):
                self._buckets[strategy][key].append(rec_id)

        if STRATEGY_NAME_TRIGRAM in cfg.strategies:
            grams = extract_name_trigrams(
                adapted.get(cfg.name_column), n=cfg.trigram_size
            )
            self._trigrams_by_id[rec_id] = grams
            for gram in grams:
                self._trigram_index[gram].append(rec_id)

    def mark_pending_review(
        self,
        record_id: str,
        review_payload: Mapping[str, Any],
    ) -> None:
        """Record an unlinked record held in manual review without assigning an entity."""
        with self._lock:
            self._pending_reviews[record_id] = dict(review_payload)

    def retrieve_candidates(
        self,
        record: Mapping[str, Any],
        *,
        exclude_record_id: str | None = None,
    ) -> tuple[CandidateMatch, ...]:
        """Retrieve deduplicated candidates with blocking strategy provenance."""
        cfg = self.blocking_config
        query_id, _, adapted_query = _clean_record_dict(
            record, id_column=cfg.id_column
        )
        excluded = exclude_record_id or query_id

        with self._lock:
            strategies_by_id: dict[str, list[str]] = defaultdict(list)
            keys_by_id: dict[str, list[tuple[str, str]]] = defaultdict(list)

            for strategy, key_fn in _bucket_fns(cfg).items():
                if strategy not in self._buckets:
                    continue
                strategy_buckets = self._buckets[strategy]
                for key in dict.fromkeys(key_fn(adapted_query, config=cfg)):
                    bucket = strategy_buckets.get(key)
                    if not bucket:
                        continue
                    if cfg.max_block_size is not None and len(bucket) > cfg.max_block_size:
                        continue
                    for cand_id in bucket:
                        if cand_id == excluded:
                            continue
                        if strategy not in strategies_by_id[cand_id]:
                            strategies_by_id[cand_id].append(strategy)
                        keys_by_id[cand_id].append((strategy, key))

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
                            if cand_id != excluded:
                                shared_counts[cand_id] += 1
                    len_q = len(query_grams)
                    for cand_id, shared in shared_counts.items():
                        len_c = len(self._trigrams_by_id.get(cand_id, ()))
                        union = len_q + len_c - shared
                        jaccard = shared / union if union > 0 else 0.0
                        if jaccard >= cfg.trigram_threshold:
                            if STRATEGY_NAME_TRIGRAM not in strategies_by_id[cand_id]:
                                strategies_by_id[cand_id].append(STRATEGY_NAME_TRIGRAM)
                            keys_by_id[cand_id].append(
                                (STRATEGY_NAME_TRIGRAM, f"jaccard>={jaccard:.3f}")
                            )

            results: list[CandidateMatch] = []
            for cand_id in sorted(strategies_by_id):
                entity_id = self._record_to_entity.get(cand_id)
                if entity_id is None:
                    continue
                results.append(
                    CandidateMatch(
                        record_id=cand_id,
                        entity_id=entity_id,
                        strategies=tuple(strategies_by_id[cand_id]),
                        blocking_keys=tuple(keys_by_id[cand_id]),
                    )
                )
            return tuple(results)

    @classmethod
    def from_records(
        cls,
        records: Iterable[Mapping[str, Any]] | pd.DataFrame,
        entity_map: Mapping[str, str] | None = None,
        *,
        blocking_config: BlockingConfig | None = None,
        entity_prefix: str = "ENT_",
        default_singleton_prefix: str | None = None,
    ) -> EntityIndex:
        """Build an :class:`EntityIndex` from existing records and entity assignments."""
        index = cls(blocking_config=blocking_config, entity_prefix=entity_prefix)
        cfg = index.blocking_config

        if isinstance(records, pd.DataFrame):
            rows: Iterable[Mapping[str, Any]] = records.to_dict(orient="records")
        else:
            rows = records

        for row in rows:
            raw_id = row.get(cfg.id_column) or row.get("record_id")
            if raw_id is None or (isinstance(raw_id, float) and pd.isna(raw_id)):
                raise ValueError(f"Reference record missing '{cfg.id_column}'.")
            rec_id = str(raw_id).strip()
            if not rec_id:
                raise ValueError(f"Reference record has empty '{cfg.id_column}'.")

            if entity_map is not None:
                if rec_id in entity_map:
                    eid = str(entity_map[rec_id]).strip()
                elif default_singleton_prefix is not None:
                    eid = f"{default_singleton_prefix}{rec_id}"
                else:
                    raise KeyError(
                        f"Missing entity_id mapping for reference record '{rec_id}'."
                    )
            else:
                eid = index.allocate_new_entity_id()

            index.add_record(row, eid)

        return index

    def save_state(self, path: Path | str) -> Path:
        """Persist index records, entity assignments, pending reviews, and batch state atomically."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            payload = {
                "entity_prefix": self.entity_prefix,
                "next_entity_seq": self._next_entity_seq,
                "records": list(self._records.values()),
                "record_to_entity": self._record_to_entity,
                "record_metadata": self._record_metadata,
                "pending_reviews": self._pending_reviews,
                "batch_states": self._batch_states,
            }

        fd, tmp_name = tempfile.mkstemp(
            dir=str(target.parent), prefix=f".{target.name}.", suffix=".tmp"
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, target)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise
        return target

    @classmethod
    def load_state(
        cls,
        path: Path | str,
        *,
        blocking_config: BlockingConfig | None = None,
    ) -> EntityIndex:
        """Restore an :class:`EntityIndex` from a persisted JSON snapshot."""
        target = Path(path)
        payload = json.loads(target.read_text(encoding="utf-8"))
        index = cls(
            blocking_config=blocking_config,
            entity_prefix=str(payload.get("entity_prefix", "ENT_")),
        )
        entity_map = payload.get("record_to_entity", {})
        meta_map = payload.get("record_metadata", {})
        for row in payload.get("records", []):
            rec_id = str(row[index.blocking_config.id_column])
            eid = str(entity_map[rec_id])
            meta = meta_map.get(rec_id, {})
            index.add_record(
                row,
                eid,
                confidence_score=meta.get("confidence_score"),
                metadata=meta,
            )
        index._pending_reviews = {
            str(k): dict(v) for k, v in payload.get("pending_reviews", {}).items()
        }
        index._batch_states = {
            str(k): dict(v) for k, v in payload.get("batch_states", {}).items()
        }
        index._next_entity_seq = max(
            int(payload.get("next_entity_seq", 1)),
            index._next_entity_seq,
        )
        return index

    def to_predictions_dataframe(self) -> pd.DataFrame:
        """Export current assignments compatible with evaluation and DB schema."""
        with self._lock:
            rows = [
                {
                    "source_record_id": rid,
                    "predicted_entity_id": eid,
                    "confidence_score": self._record_metadata.get(rid, {}).get(
                        "confidence_score"
                    ),
                }
                for rid, eid in sorted(self._record_to_entity.items())
            ]
        return pd.DataFrame(
            rows,
            columns=["source_record_id", "predicted_entity_id", "confidence_score"],
        )

    def write_predictions_csv(self, path: Path | str) -> Path:
        """Write ``source_record_id,predicted_entity_id,confidence_score`` CSV."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        df = self.to_predictions_dataframe()
        df.to_csv(target, index=False)
        return target

    def persist_to_postgres(
        self,
        run_id: str,
        *,
        cfg: Any = None,
    ) -> dict[str, int]:
        """Write current predicted entities and assignments into PostgreSQL ``matching.*`` tables."""
        if not run_id or not run_id.strip():
            raise ValueError("run_id must be a non-empty string.")
        from db.connection import connect_matcher

        clean_run_id = run_id.strip()
        with self._lock:
            entities = sorted(self._entity_to_records.keys())
            assignments = [
                (
                    clean_run_id,
                    rid,
                    eid,
                    (
                        round(float(self._record_metadata[rid]["confidence_score"]), 4)
                        if self._record_metadata.get(rid, {}).get("confidence_score")
                        is not None
                        else None
                    ),
                )
                for rid, eid in sorted(self._record_to_entity.items())
            ]

        conn = connect_matcher(cfg)
        try:
            with conn, conn.cursor() as cur:
                for eid in entities:
                    cur.execute(
                        """
                        INSERT INTO matching.predicted_entities (run_id, predicted_entity_id)
                        VALUES (%s, %s)
                        ON CONFLICT (run_id, predicted_entity_id) DO NOTHING
                        """,
                        (clean_run_id, eid),
                    )
                for r_id, rec_id, ent_id, conf in assignments:
                    cur.execute(
                        """
                        INSERT INTO matching.record_entity_assignments
                            (run_id, source_record_id, predicted_entity_id, confidence_score)
                        VALUES (%s, %s, %s, %s)
                        ON CONFLICT (run_id, source_record_id) DO NOTHING
                        """,
                        (r_id, rec_id, ent_id, conf),
                    )
        finally:
            conn.close()
        return {"entities_written": len(entities), "assignments_written": len(assignments)}
