# API guide

Start locally with `python -m uvicorn api.main:app --reload`, then open [Swagger UI](http://127.0.0.1:8000/docs).

## Endpoints

| Method | Path | Purpose | Typical status |
|---|---|---|---|
| GET | `/health` | Development status or actual configured DB connectivity | 200, 503 |
| GET | `/version` | App version, verified Git SHA when available, optional model version and matcher mode | 200 |
| POST | `/match` | Read-only candidate search (`stub` or `ml` mode) | 200, 422, 503, 500 |
| POST | `/link-batch` | Incremental batch entity linking (`AUTO_LINK` / `MANUAL_REVIEW` / `NEW_ENTITY`) | 200, 409, 422, 503, 500 |
| GET | `/review-queue` | List review queue items (memory or PostgreSQL) | 200, 401, 503 |
| GET | `/review-queue/{review_id}` | Read item, evidence, reconciliation status, and audit trail | 200, 401, 404, 503 |
| POST | `/review-queue/{review_id}/decision` | Approve or reject atomically + trigger EntityIndex reconciliation | 200, 401, 404, 409, 422, 503 |
| POST | `/reviews/reconcile` | Reconcile or retry pending/failed decided reviews idempotently | 200, 401, 404, 503 |
| GET | `/entities` | Paginated resolved patient entities and assigned record IDs | 200, 404, 503 |
| GET | `/entities/{entity_id}` | Detailed entity records and metadata | 200, 404, 503 |
| GET | `/evaluation/summary` | Retrieve generated non-sensitive dev evaluation JSON summary | 200, 404 |

## Matching request

The API accepts either its original names (`record_id`, `full_name`, `date_of_birth`) or teammate data names (`source_record_id`, `patient_name`, `dob`, `sex`, `contact_phone`, `residential_address`, `insurance_partial_id`). Supplying two aliases for the same value is accepted only when they agree. Full and partial insurance values remain separate. At least one identifying field is required; `k` must be an integer from 1 to 50.

```json
{
  "source_record_id": "CLIN_B_000027",
  "patient_name": "Mira Patel",
  "date_of_birth": "1980-02-05",
  "phone_number": "555-123-4567",
  "insurance_member_number": "MEMBER-123456",
  "insurance_member_partial": "****3456",
  "source_system": "Clinic B",
  "k": 5
}
```

Matching response example (candidate values are illustrative API shape, not a claim of model output):

```json
{
  "matcher_mode": "stub",
  "model_version": null,
  "total_matches": 1,
  "matches": [{
    "record_id": "SYN_REC_001",
    "score": 0.81,
    "band": "review",
    "features": {"name_similarity": 0.91},
    "reasons": [],
    "requires_review": true,
    "safety_flags": [],
    "recommended_action": "manual_review"
  }]
}
```

## Review authentication, persistence, and reconciliation

Set `REVIEW_API_KEY` locally and send it as `X-Review-API-Key` for `/review-queue*` and `/reviews/reconcile`. Configure `REVIEW_REPOSITORY_MODE=memory` (or `inmemory`) for process-local development or `REVIEW_REPOSITORY_MODE=postgres` (requiring `DATABASE_URL` and migration `006_create_review_schema.sql`) for durable PostgreSQL storage without fallback. Decisions require an explicit `approve` or `reject`; repeat/conflicting decisions return `409`. When `MATCHER_MODE=ml` and linking runtime sources are configured, deciding a review immediately reconciles `IncrementalLinker` / `EntityIndex` (`reconciliation_status` tracks `pending`, `completed`, or `failed` for idempotent retry via `POST /reviews/reconcile`).

## Error behavior

`422` indicates request validation failure; `401` indicates missing/invalid review credentials; `404` indicates an unknown review ID; `409` indicates a duplicate or conflicting decision; `503` indicates an unavailable required dependency; `500` is a safe generic matching failure. Responses do not return internal exception text or credentials.
