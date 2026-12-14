# Review queue integration contract

This document describes the Phase 4 API-facing contract. It is provisional
because Person 1's PostgreSQL schema and entity-linking interface are not in
this checkout. No review tables or migrations have been created.

## Ownership and flow

`POST /match` remains read-only. The matching pipeline may call
`ReviewService.enqueue(...)` when a candidate's recommendation is
`manual_review`; the service does not create reviews as a search side effect.
The `ReviewRepository` protocol separates this behavior from persistence.
`InMemoryReviewRepository` is process-local, temporary, and reports
`repository_mode: memory`. It loses data at process restart.

When `REVIEW_REPOSITORY_MODE=postgres`, the dependency returns HTTP 503. It does
not fall back to memory. A PostgreSQL adapter remains pending confirmation of
Person 1's table names, ID types, foreign keys, constraints, and transaction
conventions.

## Provisional fields

| Field | Current contract |
| --- | --- |
| `review_id`, `event_id` | UUID strings |
| `record_a`, `record_b` | Non-empty ASCII IDs, up to 64 characters; pair order ignored for duplicate checks |
| `score` | Finite number in `[0, 1]`, preserved unchanged |
| `raw_band` | `auto_match`, `review`, or `no_match`; retained independently from reviewer recommendation |
| `recommended_action` | Enqueue requires `manual_review` (including a safety override of a high raw band) |
| `status` | `pending`, `approved`, or `rejected` |
| `created_at`, `reviewed_at`, event `timestamp` | Timezone-aware UTC values |
| `model_version` | Optional; duplicate pending key includes this value, including `null` |
| `matcher_mode`, `is_synthetic` | Stub rows are marked synthetic; production enqueue rejects stub/synthetic evidence |
| `merge_status` | `not_started`, `link_pending`, or `not_applicable`; approval only sets `link_pending` |

Duplicate detection treats `(record_a, record_b)` as unordered and blocks another
pending request for the same model version. A new review may be created after a
prior request is decided. Self-pairs are rejected.

Feature evidence, reason objects, reason codes, safety flags, and model version
are copied into the review record. The decision API does not accept a reviewer
ID in its request body. It uses the configured authenticated reviewer identity.
Feature evidence is limited to derived booleans, finite numeric values, and
feature-name lists; raw demographic strings are not part of the review payload.

## Decisions and audit

Only a pending request can transition. Approve maps to `approved` and
`merge_status=link_pending`; reject maps to `rejected` and
`merge_status=not_applicable`. Neither operation links or merges patient
entities. A second or conflicting decision returns HTTP 409.

The in-memory repository holds one re-entrant lock while checking pending
status, updating the review, and appending a frozen audit event. Thus competing
decisions in this process produce at most one successful decision and one
event. PostgreSQL atomicity has not been implemented or tested; it will require
a transaction and conditional update or row lock after schema coordination.

## Authentication and demo data

Review queue reads and decisions require `X-Review-API-Key`. The key comes from
`REVIEW_API_KEY` and is compared without logging it. `REVIEWER_ID` supplies the
reviewer identity returned by authentication. This is one configured identity,
not a production healthcare identity or role system.

Production settings require `REVIEW_REPOSITORY_MODE=postgres`, a configured
review API key, an explicit non-demo reviewer ID, and disabled demo fixtures.
Because the PostgreSQL adapter is pending, review operations in PostgreSQL mode
return 503 until that integration exists.

Synthetic queue rows are loaded only when
`REVIEW_LOAD_DEMO_FIXTURES=true` in development or test mode. Stub results are
never allowed into the production review queue. Demo fixture IDs begin with
`SYN_` and are explicitly marked `is_synthetic=true`.

## Coordination needed

Before database implementation, confirm with Person 1:

- Record ID type and source-record foreign key strategy.
- Review and audit table names, columns, status constraints, and indexes.
- Whether pair uniqueness includes model version and how `null` model versions
  should be treated by the database constraint.
- Transaction and row-locking conventions.
- The entity-linking handoff after an approved review; approval must not itself
  claim that a link or merge completed.

Confirm with Person 2:

- The final matcher feature/reason payload and model version field.
- How candidates recommended for review are handed to the service-level enqueue
  operation without making `/match` write to the queue.
- Whether stub/demo matcher modes are represented consistently at integration.
