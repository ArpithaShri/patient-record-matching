"""Reproducible end-to-end hackathon demo using live ML matcher, API, and PostgreSQL.

Walks through all end-to-end steps using real synthetic dev records from
PostgreSQL ``raw.source_records`` (never real patient data or sealed test data):
1. Check API health & version against live PostgreSQL.
2. Seed initial synthetic reference entities cleanly via POST /link-batch.
3. Submit a normalized cross-system query via POST /match and inspect ML scores,
   score bands, reason codes, and safety flags.
4. Submit an incremental batch containing a true cross-source match, a twin
   hard-negative, and a brand-new entity via POST /link-batch.
5. Inspect pending safety-gated review items in PostgreSQL (GET /review-queue).
6. Submit human review decision via POST /review-queue/{review_id}/decision
   and verify automatic EntityIndex + PostgreSQL reconciliation.
7. Inspect resolved entities (GET /entities, GET /entities/{entity_id}).
8. Restore a fresh EntityIndex via EntityIndex.from_postgres(run_id) and confirm
   identical assignments and blocking retrieval behavior.
9. Retrieve evaluation metrics via GET /evaluation/summary.

Usage:
    python -m scripts.demo_e2e
    python -m scripts.demo_e2e --keep
"""

from __future__ import annotations

import argparse
import secrets
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from api.config import Settings
from api.dependencies import clear_runtime_caches, get_settings_dependency
from api.main import app
from db.connection import ENV_PATH, connect_admin, connect_matcher, get_db_config
from entity_index import EntityIndex


def _fetch_raw_records(cfg: Any, record_ids: list[str]) -> dict[str, dict[str, Any]]:
    """Fetch synthetic source records via least-privilege matcher DB role."""
    conn = connect_matcher(cfg)
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT source_record_id, patient_name, date_of_birth_raw,
                       gender_raw, phone_number_raw, address_raw,
                       insurance_member_number_raw, source_system, record_date_raw
                FROM raw.source_records
                WHERE source_record_id = ANY(%s)
                ORDER BY source_record_id
                """,
                (record_ids,),
            )
            rows = cur.fetchall()
    finally:
        conn.close()

    by_id: dict[str, dict[str, Any]] = {}
    for row in rows:
        by_id[row[0]] = {
            "source_record_id": row[0],
            "patient_name": row[1],
            "date_of_birth": row[2],
            "gender": row[3],
            "phone_number": row[4],
            "address": row[5],
            "insurance_member_number": row[6],
            "source_system": row[7],
            "record_date": row[8],
        }
    missing = [rid for rid in record_ids if rid not in by_id]
    if missing:
        raise RuntimeError(f"Expected synthetic records missing from raw.source_records: {missing}")
    return by_id


def _cleanup_demo_run(cfg: Any, run_id: str) -> None:
    cleanup = connect_admin(cfg)
    try:
        with cleanup, cleanup.cursor() as cur:
            cur.execute("DELETE FROM review.review_queue WHERE run_id = %s", (run_id,))
            cur.execute(
                "DELETE FROM matching.record_entity_assignments WHERE run_id = %s",
                (run_id,),
            )
            cur.execute(
                "DELETE FROM matching.predicted_entities WHERE run_id = %s",
                (run_id,),
            )
    finally:
        cleanup.close()


def run_demo(*, keep: bool = False) -> dict[str, Any]:
    if not ENV_PATH.exists():
        raise RuntimeError(
            "Missing .env file. Configure PostgreSQL credentials before running the live demo."
        )
    artifact_path = Path("artifacts/models/patient_matcher_model.joblib")
    if not artifact_path.exists():
        raise RuntimeError(
            f"Missing ML model artifact at {artifact_path}. Run `python -m scripts.train_matcher` first."
        )

    cfg = get_db_config()
    run_id = "hackathon_demo_e2e"
    demo_api_key = secrets.token_urlsafe(24)
    headers = {"X-Review-API-Key": demo_api_key}

    # Unsealed dev records already stored in PostgreSQL raw.source_records:
    # - True match pair: HOSP_A_009423 <-> PHRM_D_031865
    # - Twin hard-negative pair (high score ~0.9446, POSSIBLE_TWIN safety flag): CLIN_B_047295 <-> PHRM_D_014754
    # - Distinct entity: CLIN_B_030268
    target_ids = [
        "HOSP_A_009423",
        "PHRM_D_031865",
        "CLIN_B_047295",
        "PHRM_D_014754",
        "CLIN_B_030268",
    ]
    records = _fetch_raw_records(cfg, target_ids)

    _cleanup_demo_run(cfg, run_id)

    matcher_url = cfg.matcher_sqlalchemy_url()
    settings = Settings(
        app_environment="development",
        matcher_mode="ml",
        model_artifact_path=str(artifact_path),
        model_version="person2-random_forest-v1",
        entity_index_run_id=run_id,
        review_repository_mode="postgres",
        review_api_key=demo_api_key,
        reviewer_id="hackathon-demo-reviewer",
        database_url=matcher_url.render_as_string(hide_password=False),
        database_required=True,
    )

    clear_runtime_caches()
    app.dependency_overrides[get_settings_dependency] = lambda: settings

    try:
        with TestClient(app) as client:
            health = client.get("/health")
            health.raise_for_status()
            version = client.get("/version")
            version.raise_for_status()
            print(f"[1/8] API health={health.json()['status']} ({health.json()['database']}), version={version.json()['model_version']}")

            # Seed initial synthetic entities & persist to PostgreSQL
            seed_resp = client.post(
                "/link-batch",
                json={
                    "batch_id": "demo_seed_batch",
                    "run_id": run_id,
                    "records": [records["HOSP_A_009423"], records["CLIN_B_047295"]],
                    "persist": True,
                },
            )
            seed_resp.raise_for_status()
            seed_body = seed_resp.json()
            print(
                f"[2/8] Seeded {seed_body['new_entities']} baseline entities "
                f"(persisted_to_postgres={seed_body['persisted_to_postgres']})"
            )

            # Query /match using cross-source record PHRM_D_031865 against persisted PostgreSQL entities
            query_payload = dict(records["PHRM_D_031865"])
            query_payload["k"] = 3
            match_resp = client.post("/match", json=query_payload)
            match_resp.raise_for_status()
            match_body = match_resp.json()
            top = match_body["matches"][0]
            print(
                f"[3/8] POST /match: candidates={match_body['total_matches']}, "
                f"top={top['record_id']} score={top['score']:.4f} band={top['band']} "
                f"action={top['recommended_action']}"
            )

            # Incremental linking batch: true match + twin hard-negative + new distinct patient
            inc_resp = client.post(
                "/link-batch",
                json={
                    "batch_id": "demo_incremental_batch",
                    "run_id": run_id,
                    "records": [
                        records["PHRM_D_031865"],
                        records["PHRM_D_014754"],
                        records["CLIN_B_030268"],
                    ],
                    "enqueue_reviews": True,
                    "persist": True,
                },
            )
            inc_resp.raise_for_status()
            inc_body = inc_resp.json()
            print(
                f"[4/8] Incremental batch: auto_linked={inc_body['auto_linked']}, "
                f"manual_review={inc_body['manual_review']}, new_entities={inc_body['new_entities']}, "
                f"enqueued_reviews={inc_body['enqueued_reviews']}"
            )

            # Inspect PostgreSQL review queue & resolve pending item(s)
            queue_resp = client.get("/review-queue?status=pending", headers=headers)
            queue_resp.raise_for_status()
            queue_body = queue_resp.json()
            assert queue_body["repository_mode"] == "postgres"
            print(f"[5/8] PostgreSQL review queue pending items: {queue_body['total']}")

            resolved_decisions: list[dict[str, Any]] = []
            for item in queue_body["items"]:
                pair = {item["record_a"], item["record_b"]}
                if pair == {"CLIN_B_047295", "PHRM_D_014754"}:
                    decision = "reject"
                    reason = "Verified synthetic twin pair: keep separate entities."
                else:
                    decision = "approve"
                    reason = "Verified synthetic same-patient record across sources."
                dec_resp = client.post(
                    f"/review-queue/{item['review_id']}/decision",
                    headers=headers,
                    json={"decision": decision, "decision_reason": reason},
                )
                dec_resp.raise_for_status()
                dec_body = dec_resp.json()
                resolved_decisions.append(
                    {
                        "review_id": item["review_id"],
                        "decision": dec_body["status"],
                        "reconciliation_status": dec_body["reconciliation_status"],
                        "assigned_entity_id": dec_body["assigned_entity_id"],
                    }
                )
            print(f"[6/8] Reconciled human review decision(s): {resolved_decisions}")

            # Verify /entities + fresh EntityIndex.from_postgres(run_id) restoration
            entities_resp = client.get("/entities")
            entities_resp.raise_for_status()
            from api.dependencies import get_linking_runtime_dependency

            runtime = get_linking_runtime_dependency(settings)
            restored = EntityIndex.from_postgres(run_id, cfg=cfg)
            assert restored.assignments == runtime.entity_index.assignments
            assert (
                len(restored.retrieve_candidates(records["PHRM_D_031865"]))
                == len(runtime.entity_index.retrieve_candidates(records["PHRM_D_031865"]))
            )
            print(
                f"[7/8] Restored EntityIndex.from_postgres('{run_id}'): "
                f"records={restored.record_count}, entities={restored.entity_count} (100% parity)"
            )

            eval_resp = client.get("/evaluation/summary")
            eval_resp.raise_for_status()
            eval_json = eval_resp.json()
            print(
                f"[8/8] Evaluation summary loaded: model={eval_json.get('metadata', {}).get('model_version')} "
                f"dev_f1={eval_json.get('error_analysis', {}).get('overall', {}).get('f1'):.4f}"
            )
            return {
                "run_id": run_id,
                "restored_records": restored.record_count,
                "restored_entities": restored.entity_count,
                "decisions": resolved_decisions,
            }
    finally:
        app.dependency_overrides.clear()
        clear_runtime_caches()
        if not keep:
            _cleanup_demo_run(cfg, run_id)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Track E end-to-end hackathon demo.")
    parser.add_argument(
        "--keep",
        action="store_true",
        help="Keep demo rows in PostgreSQL after completion instead of cleaning up.",
    )
    args = parser.parse_args()
    summary = run_demo(keep=args.keep)
    print(f"DEMO COMPLETED SUCCESSFULLY: {summary}")


if __name__ == "__main__":
    main()
