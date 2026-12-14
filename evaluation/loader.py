"""Input loaders for predicted entity assignments and isolated ground-truth mappings.

Security boundary:
  - PostgreSQL ground truth is ALWAYS loaded exclusively through `connect_evaluator()`
    (`EVAL_DB_USER`, read-only) — never through `connect_matcher()` or `connect_admin()`.
  - Sealed test ground truth (`eval.v_sealed_test_ground_truth`) has NO CSV loader
    and is accessible strictly via `load_sealed_test_ground_truth_from_db()` using
    the evaluator database role.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from db.connection import DBConfig, PROJECT_ROOT, connect_evaluator, get_db_config

DEFAULT_DEV_GT_CSV = PROJECT_ROOT / "dataset" / "splits" / "dev" / "ground_truth.csv"
DEFAULT_DEV_PAIRS_CSV = PROJECT_ROOT / "dataset" / "splits" / "dev" / "dev_pairs.csv"

REQUIRED_PREDICTION_COLUMNS = {"source_record_id", "predicted_entity_id"}
REQUIRED_GT_COLUMNS = {"source_record_id", "master_patient_id"}

PredictionInput = Mapping[str, str] | pd.DataFrame | Iterable[tuple[str, str]]


def normalize_predictions(predictions: PredictionInput) -> dict[str, str]:
    """Validate and convert predicted assignments into a clean dict[source_record_id, predicted_entity_id].

    Accepts:
      - dict / Mapping[str, str]
      - pandas.DataFrame with columns `source_record_id` and `predicted_entity_id`
      - Iterable of (source_record_id, predicted_entity_id) tuples

    Rejects duplicate `source_record_id`s and empty/null identifiers.
    """
    result: dict[str, str] = {}

    if isinstance(predictions, pd.DataFrame):
        missing_cols = REQUIRED_PREDICTION_COLUMNS - set(predictions.columns)
        if missing_cols:
            raise ValueError(
                f"Predictions DataFrame missing required column(s): {sorted(missing_cols)}. "
                f"Expected at least {sorted(REQUIRED_PREDICTION_COLUMNS)}."
            )
        pairs: Iterable[tuple[Any, Any]] = zip(
            predictions["source_record_id"].tolist(),
            predictions["predicted_entity_id"].tolist(),
        )
    elif isinstance(predictions, Mapping):
        pairs = predictions.items()
    else:
        pairs = predictions

    for raw_rid, raw_eid in pairs:
        if raw_rid is None or pd.isna(raw_rid) or not str(raw_rid).strip():
            raise ValueError("Predictions contain an empty or null source_record_id.")
        if raw_eid is None or pd.isna(raw_eid) or not str(raw_eid).strip():
            raise ValueError(
                f"Predictions contain an empty or null predicted_entity_id for '{raw_rid}'."
            )
        rid = str(raw_rid).strip()
        eid = str(raw_eid).strip()
        if rid in result:
            raise ValueError(
                f"Duplicate source_record_id '{rid}' found in predictions. "
                "Each record must map to exactly one predicted_entity_id."
            )
        result[rid] = eid

    if not result:
        raise ValueError("Predictions input is empty.")
    return result


def load_predictions_from_csv(csv_path: Path | str) -> dict[str, str]:
    """Load predicted entity assignments from a CSV file (`source_record_id,predicted_entity_id`)."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Predictions CSV not found: {path}")
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    return normalize_predictions(df)


def load_predictions_from_db(
    run_id: str,
    cfg: DBConfig | None = None,
) -> dict[str, str]:
    """Load predicted entity assignments for a given `run_id` from
    `matching.record_entity_assignments` using the read-only evaluator role.
    """
    clean_run_id = str(run_id).strip()
    if not clean_run_id:
        raise ValueError("run_id must be a non-empty string.")

    c = cfg or get_db_config()
    conn = connect_evaluator(c)
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT source_record_id, predicted_entity_id
                FROM matching.record_entity_assignments
                WHERE run_id = %s;
                """,
                (clean_run_id,),
            )
            rows = cur.fetchall()
    finally:
        conn.close()

    if not rows:
        raise ValueError(
            f"No predictions found in matching.record_entity_assignments for run_id={clean_run_id!r}."
        )
    return normalize_predictions(rows)


def _assert_evaluator_session(cur: Any, cfg: DBConfig) -> None:
    """Confirm the active PostgreSQL session is authenticated strictly as EVAL_DB_USER."""
    cur.execute("SELECT current_user;")
    current_user = str(cur.fetchone()[0])
    if current_user.lower() == cfg.matching_user.lower():
        raise PermissionError(
            "Security violation: evaluation attempted under MATCHING_DB_USER."
        )
    if current_user.lower() != cfg.eval_user.lower():
        raise PermissionError(
            f"Ground-truth evaluation requires EVAL_DB_USER ({cfg.eval_user!r}), "
            f"but connected as {current_user!r}."
        )


def load_dev_ground_truth_from_db(cfg: DBConfig | None = None) -> dict[str, str]:
    """Load non-sealed development split ground truth from `eval.v_dev_ground_truth`
    exclusively via `EVAL_DB_USER`.
    """
    c = cfg or get_db_config()
    conn = connect_evaluator(c)
    try:
        with conn.cursor() as cur:
            _assert_evaluator_session(cur, c)
            cur.execute(
                """
                SELECT source_record_id, master_patient_id
                FROM eval.v_dev_ground_truth;
                """
            )
            rows = cur.fetchall()
    finally:
        conn.close()

    if not rows:
        raise RuntimeError(
            "eval.v_dev_ground_truth returned 0 rows. Run `python -m db.setup_all` first."
        )
    return {str(rid): str(pid) for rid, pid in rows}


def load_dev_ground_truth_from_csv(csv_path: Path | str | None = None) -> dict[str, str]:
    """Load non-sealed development split ground truth from CSV (`dataset/splits/dev/ground_truth.csv`).

    Explicitly refuses sealed test paths so sealed ground truth can only be read
    through the evaluator database role.
    """
    path = Path(csv_path) if csv_path else DEFAULT_DEV_GT_CSV
    resolved_lower = str(path.resolve()).lower()
    if "test_sealed" in resolved_lower or path.resolve() == (PROJECT_ROOT / "dataset" / "ground_truth.csv").resolve():
        raise PermissionError(
            "Refusing to load sealed test or combined ground truth via dev CSV loader. "
            "Use `evaluate_sealed_test()` via the PostgreSQL evaluator role instead."
        )
    if not path.exists():
        raise FileNotFoundError(f"Development ground-truth CSV not found: {path}")

    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing_cols = REQUIRED_GT_COLUMNS - set(df.columns)
    if missing_cols:
        raise ValueError(f"Dev ground-truth CSV missing required columns: {sorted(missing_cols)}")
    return dict(zip(df["source_record_id"].tolist(), df["master_patient_id"].tolist()))


def load_sealed_test_ground_truth_from_db(cfg: DBConfig | None = None) -> dict[str, str]:
    """Load sealed test ground truth strictly from `eval.v_sealed_test_ground_truth`
    exclusively via `EVAL_DB_USER` (`connect_evaluator`).
    """
    c = cfg or get_db_config()
    conn = connect_evaluator(c)
    try:
        with conn.cursor() as cur:
            _assert_evaluator_session(cur, c)
            cur.execute(
                """
                SELECT source_record_id, master_patient_id
                FROM eval.v_sealed_test_ground_truth;
                """
            )
            rows = cur.fetchall()
    finally:
        conn.close()

    if not rows:
        raise RuntimeError(
            "eval.v_sealed_test_ground_truth returned 0 rows. Sealed test ground truth is "
            "intentionally excluded in Team / Unsealed Mode and must be evaluated only in "
            "an authorized Full Evaluation database."
        )
    return {str(rid): str(pid) for rid, pid in rows}


def load_dev_pairs_from_db(cfg: DBConfig | None = None) -> list[tuple[str, str, int, str]]:
    """Load labeled dev evaluation pairs (`eval.dev_pairs`) via `EVAL_DB_USER`."""
    c = cfg or get_db_config()
    conn = connect_evaluator(c)
    try:
        with conn.cursor() as cur:
            _assert_evaluator_session(cur, c)
            cur.execute(
                """
                SELECT record_id_1, record_id_2, label, pair_type
                FROM eval.dev_pairs;
                """
            )
            return [(str(r1), str(r2), int(lbl), str(pt)) for r1, r2, lbl, pt in cur.fetchall()]
    finally:
        conn.close()


def load_dev_pairs_from_csv(csv_path: Path | str | None = None) -> list[tuple[str, str, int, str]]:
    """Load labeled dev evaluation pairs from CSV (`dataset/splits/dev/dev_pairs.csv`)."""
    path = Path(csv_path) if csv_path else DEFAULT_DEV_PAIRS_CSV
    if not path.exists():
        raise FileNotFoundError(f"Dev pairs CSV not found: {path}")
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    return [
        (r1, r2, int(lbl), pt)
        for r1, r2, lbl, pt in zip(
            df["record_id_1"].tolist(),
            df["record_id_2"].tolist(),
            df["label"].tolist(),
            df["pair_type"].tolist(),
        )
    ]
