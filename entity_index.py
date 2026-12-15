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
    "PostgresRestorationError",
]


class DuplicateEntityRecordError(ValueError):
    """Raised when attempting to add a duplicate or conflicting source_record_id."""


class PostgresRestorationError(RuntimeError):
    """Raised when restoring an EntityIndex from PostgreSQL fails validation."""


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
        self._resolved_reviews: dict[str, dict[str, Any]] = {}
        self._rejected_pairs: set[tuple[str, str]] = set()
        self._rejected_entity_links: set[tuple[str, str]] = set()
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

    @property
    def resolved_reviews(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {k: dict(v) for k, v in self._resolved_reviews.items()}

    def is_pair_rejected(self, record_a: str, record_b: str) -> bool:
        pair = (record_a, record_b) if record_a < record_b else (record_b, record_a)
        with self._lock:
            return pair in self._rejected_pairs

    def is_entity_rejected(self, record_id: str, entity_id: str) -> bool:
        with self._lock:
            return (record_id, entity_id) in self._rejected_entity_links

    def get_resolved_review(self, review_key: str) -> dict[str, Any] | None:
        with self._lock:
            entry = self._resolved_reviews.get(review_key)
            return dict(entry) if entry is not None else None

    def record_resolved_review(
        self,
        review_key: str,
        payload: Mapping[str, Any],
        *,
        rejected_pair: tuple[str, str] | None = None,
        rejected_entity_link: tuple[str, str] | None = None,
    ) -> None:
        with self._lock:
            self._resolved_reviews[str(review_key)] = dict(payload)
            if rejected_pair is not None:
                a, b = rejected_pair
                self._rejected_pairs.add((a, b) if a < b else (b, a))
            if rejected_entity_link is not None:
                self._rejected_entity_links.add(
                    (str(rejected_entity_link[0]), str(rejected_entity_link[1]))
                )

    def remove_pending_review(self, record_id: str) -> dict[str, Any] | None:
        with self._lock:
            return self._pending_reviews.pop(record_id, None)

    def _snapshot_state(self) -> dict[str, Any]:
        with self._lock:
            return {
                "records": {k: dict(v) for k, v in self._records.items()},
                "adapted_records": {k: dict(v) for k, v in self._adapted_records.items()},
                "record_to_entity": dict(self._record_to_entity),
                "entity_to_records": {k: set(v) for k, v in self._entity_to_records.items()},
                "record_metadata": {k: dict(v) for k, v in self._record_metadata.items()},
                "pending_reviews": {k: dict(v) for k, v in self._pending_reviews.items()},
                "resolved_reviews": {k: dict(v) for k, v in self._resolved_reviews.items()},
                "rejected_pairs": set(self._rejected_pairs),
                "rejected_entity_links": set(self._rejected_entity_links),
                "batch_states": json.loads(json.dumps(self._batch_states)),
                "next_entity_seq": self._next_entity_seq,
                "buckets": {
                    strat: defaultdict(list, {k: list(v) for k, v in keys.items()})
                    for strat, keys in self._buckets.items()
                },
                "trigram_index": defaultdict(
                    list, {k: list(v) for k, v in self._trigram_index.items()}
                ),
                "trigrams_by_id": dict(self._trigrams_by_id),
            }

    def _restore_snapshot(self, snapshot: dict[str, Any]) -> None:
        with self._lock:
            self._records = snapshot["records"]
            self._adapted_records = snapshot["adapted_records"]
            self._record_to_entity = snapshot["record_to_entity"]
            self._entity_to_records = defaultdict(set, snapshot["entity_to_records"])
            self._record_metadata = snapshot["record_metadata"]
            self._pending_reviews = snapshot["pending_reviews"]
            self._resolved_reviews = snapshot["resolved_reviews"]
            self._rejected_pairs = snapshot["rejected_pairs"]
            self._rejected_entity_links = snapshot["rejected_entity_links"]
            self._batch_states = snapshot["batch_states"]
            self._next_entity_seq = snapshot["next_entity_seq"]
            self._buckets = snapshot["buckets"]
            self._trigram_index = snapshot["trigram_index"]
            self._trigrams_by_id = snapshot["trigrams_by_id"]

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

    def list_entity_ids(self) -> tuple[str, ...]:
        """Return all active entity IDs in deterministic sorted order."""
        with self._lock:
            return tuple(sorted(self._entity_to_records.keys()))

    def get_record_metadata(self, record_id: str) -> dict[str, Any]:
        """Return stored metadata for *record_id* (empty dict if absent)."""
        with self._lock:
            return dict(self._record_metadata.get(record_id, {}))

    def records_dataframe(self) -> pd.DataFrame:
        """Return indexed adapted records as a DataFrame for MLMatchingEngine."""
        with self._lock:
            rows = [dict(self._adapted_records[rid]) for rid in sorted(self._adapted_records)]
        return pd.DataFrame(rows)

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
            self._advance_entity_seq_locked(clean_entity_id)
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
                "resolved_reviews": self._resolved_reviews,
                "rejected_pairs": [list(p) for p in sorted(self._rejected_pairs)],
                "rejected_entity_links": [
                    list(link) for link in sorted(self._rejected_entity_links)
                ],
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
        index._resolved_reviews = {
            str(k): dict(v) for k, v in payload.get("resolved_reviews", {}).items()
        }
        index._rejected_pairs = {
            tuple(sorted((str(p[0]), str(p[1]))))
            for p in payload.get("rejected_pairs", [])
            if len(p) == 2
        }
        index._rejected_entity_links = {
            (str(link[0]), str(link[1]))
            for link in payload.get("rejected_entity_links", [])
            if len(link) == 2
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

    def _advance_entity_seq_locked(self, entity_id: str) -> None:
        if entity_id.startswith(self.entity_prefix):
            suffix = entity_id[len(self.entity_prefix) :]
            if suffix.isdigit():
                self._next_entity_seq = max(self._next_entity_seq, int(suffix) + 1)

    def persist_to_postgres(
        self,
        run_id: str,
        *,
        cfg: Any = None,
        connection: Any = None,
        update_existing: bool = True,
    ) -> dict[str, int]:
        """Write current predicted entities and assignments into PostgreSQL ``matching.*`` tables."""
        if not run_id or not run_id.strip():
            raise ValueError("run_id must be a non-empty string.")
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

        owns_connection = connection is None
        if owns_connection:
            from db.connection import connect_matcher

            conn = connect_matcher(cfg)
        else:
            conn = connection

        upsert_sql = (
            """
            INSERT INTO matching.record_entity_assignments
                (run_id, source_record_id, predicted_entity_id, confidence_score)
            VALUES (%s, %s, %s, %s)
            ON CONFLICT (run_id, source_record_id) DO UPDATE SET
                predicted_entity_id = EXCLUDED.predicted_entity_id,
                confidence_score = EXCLUDED.confidence_score,
                assigned_at = NOW()
            """
            if update_existing
            else """
            INSERT INTO matching.record_entity_assignments
                (run_id, source_record_id, predicted_entity_id, confidence_score)
            VALUES (%s, %s, %s, %s)
            ON CONFLICT (run_id, source_record_id) DO NOTHING
            """
        )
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
                    cur.execute(upsert_sql, (r_id, rec_id, ent_id, conf))
        finally:
            if owns_connection:
                conn.close()
        return {"entities_written": len(entities), "assignments_written": len(assignments)}

    @classmethod
    def from_postgres(
        cls,
        run_id: str,
        *,
        cfg: Any = None,
        connection: Any = None,
        blocking_config: BlockingConfig | None = None,
        entity_prefix: str = "ENT_",
        allow_empty: bool = False,
    ) -> EntityIndex:
        """Restore an :class:`EntityIndex` and its 5-strategy blocking indexes from PostgreSQL.

        Reads ``matching.predicted_entities``, ``matching.record_entity_assignments``,
        and ``raw.source_records`` using the least-privilege ``MATCHING_DB_USER`` role
        (via :func:`db.connection.connect_matcher`) or an injected DB connection.
        Raises :class:`PostgresRestorationError` on unknown/empty runs, missing raw
        records, duplicate assignments, invalid entity references, or DB failures.
        """
        if not run_id or not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("run_id must be a non-empty string.")
        clean_run_id = run_id.strip()

        owns_connection = connection is None
        if owns_connection:
            from db.connection import connect_matcher

            try:
                conn = connect_matcher(cfg)
            except Exception as exc:
                raise PostgresRestorationError(
                    f"Failed to connect to PostgreSQL to restore run '{clean_run_id}': {exc}"
                ) from exc
        else:
            conn = connection

        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT predicted_entity_id
                    FROM matching.predicted_entities
                    WHERE run_id = %s
                    ORDER BY predicted_entity_id
                    """,
                    (clean_run_id,),
                )
                entity_rows = cur.fetchall()

                cur.execute(
                    """
                    SELECT
                        a.source_record_id,
                        a.predicted_entity_id,
                        a.confidence_score,
                        a.assigned_at,
                        r.source_system,
                        r.patient_name,
                        r.date_of_birth_raw,
                        r.gender_raw,
                        r.phone_number_raw,
                        r.address_raw,
                        r.insurance_member_number_raw,
                        r.record_date_raw,
                        r.email_address
                    FROM matching.record_entity_assignments AS a
                    LEFT JOIN raw.source_records AS r
                        ON r.source_record_id = a.source_record_id
                    WHERE a.run_id = %s
                    ORDER BY a.source_record_id
                    """,
                    (clean_run_id,),
                )
                assignment_rows = cur.fetchall()
        except PostgresRestorationError:
            raise
        except Exception as exc:
            raise PostgresRestorationError(
                f"PostgreSQL query failed while restoring run '{clean_run_id}': {exc}"
            ) from exc
        finally:
            if owns_connection:
                conn.close()

        valid_entities: set[str] = set()
        for row in entity_rows:
            raw_eid = row[0] if row else None
            if raw_eid is None or not str(raw_eid).strip():
                raise PostgresRestorationError(
                    f"Invalid empty predicted_entity_id stored for run '{clean_run_id}'."
                )
            valid_entities.add(str(raw_eid).strip())

        if not valid_entities and not assignment_rows:
            raise PostgresRestorationError(
                f"Unknown or missing run_id '{clean_run_id}': no predicted entities found."
            )

        if not assignment_rows:
            if allow_empty:
                restored_empty = cls(
                    blocking_config=blocking_config, entity_prefix=entity_prefix
                )
                for eid in sorted(valid_entities):
                    restored_empty._advance_entity_seq_locked(eid)
                return restored_empty
            raise PostgresRestorationError(
                f"Run '{clean_run_id}' contains {len(valid_entities)} predicted entity row(s) "
                "but zero record assignments (empty entity index)."
            )

        index = cls(blocking_config=blocking_config, entity_prefix=entity_prefix)
        seen_records: set[str] = set()
        for row in assignment_rows:
            if len(row) != 13:
                raise PostgresRestorationError(
                    f"Unexpected column count ({len(row)}) while restoring run '{clean_run_id}'."
                )
            (
                raw_rec_id,
                raw_pred_eid,
                confidence_score,
                assigned_at,
                source_system,
                patient_name,
                dob_raw,
                gender_raw,
                phone_raw,
                address_raw,
                insurance_raw,
                record_date_raw,
                email_address,
            ) = row

            if raw_rec_id is None or not str(raw_rec_id).strip():
                raise PostgresRestorationError(
                    f"Incomplete database assignment in run '{clean_run_id}': empty source_record_id."
                )
            rec_id = str(raw_rec_id).strip()
            if rec_id in seen_records:
                raise PostgresRestorationError(
                    f"Duplicate assignment found in run '{clean_run_id}' for source_record_id '{rec_id}'."
                )
            seen_records.add(rec_id)

            if raw_pred_eid is None or not str(raw_pred_eid).strip():
                raise PostgresRestorationError(
                    f"Invalid empty predicted_entity_id for '{rec_id}' in run '{clean_run_id}'."
                )
            pred_eid = str(raw_pred_eid).strip()
            if pred_eid not in valid_entities:
                raise PostgresRestorationError(
                    f"Inconsistent database state in run '{clean_run_id}': assignment for '{rec_id}' "
                    f"references missing predicted_entity_id '{pred_eid}'."
                )

            if patient_name is None:
                raise PostgresRestorationError(
                    f"Incomplete database state in run '{clean_run_id}': source_record_id '{rec_id}' "
                    "is missing from raw.source_records."
                )

            conf_val = float(confidence_score) if confidence_score is not None else None
            record_payload: dict[str, Any] = {
                index.blocking_config.id_column: rec_id,
                "patient_name": patient_name,
                "date_of_birth": dob_raw,
                "gender": gender_raw,
                "phone_number": phone_raw,
                "address": address_raw,
                "insurance_member_number": insurance_raw,
                "source_system": source_system,
                "record_date": record_date_raw,
                "email_address": email_address,
            }
            index.add_record(
                record_payload,
                pred_eid,
                confidence_score=conf_val,
                metadata={
                    "restored_from_postgres": True,
                    "run_id": clean_run_id,
                    "assigned_at": str(assigned_at) if assigned_at is not None else None,
                },
            )
            index._advance_entity_seq_locked(pred_eid)

        return index
