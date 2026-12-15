-- Migration 006: Durable review queue and immutable reviewer decision audit schema.
-- Compatible with api/schemas.py (ReviewRecord, ReviewAuditEvent, MergeStatus) and
-- Person 2's IncrementalLinker reconciliation workflow.

CREATE SCHEMA IF NOT EXISTS review;

CREATE TABLE IF NOT EXISTS review.review_queue (
    review_id             UUID             PRIMARY KEY,
    record_a              VARCHAR(64)      NOT NULL,
    record_b              VARCHAR(64)      NOT NULL,
    target_entity_id      VARCHAR(64),
    assigned_entity_id    VARCHAR(64),
    run_id                VARCHAR(128),
    score                 DOUBLE PRECISION NOT NULL CHECK (score >= 0.0 AND score <= 1.0),
    raw_band              VARCHAR(32)      NOT NULL CHECK (raw_band IN ('auto_match', 'review', 'no_match')),
    recommended_action    VARCHAR(32)      NOT NULL CHECK (
        recommended_action IN ('auto_match_eligible', 'manual_review', 'no_match')
    ),
    reason_codes          JSONB            NOT NULL DEFAULT '[]'::jsonb,
    reasons               JSONB            NOT NULL DEFAULT '[]'::jsonb,
    safety_flags          JSONB            NOT NULL DEFAULT '[]'::jsonb,
    features              JSONB            NOT NULL DEFAULT '{}'::jsonb,
    model_version         VARCHAR(128),
    matcher_mode          VARCHAR(16)      NOT NULL CHECK (matcher_mode IN ('stub', 'ml')),
    is_synthetic          BOOLEAN          NOT NULL DEFAULT FALSE,
    status                VARCHAR(16)      NOT NULL DEFAULT 'pending' CHECK (
        status IN ('pending', 'approved', 'rejected')
    ),
    created_at            TIMESTAMPTZ      NOT NULL DEFAULT NOW(),
    updated_at            TIMESTAMPTZ      NOT NULL DEFAULT NOW(),
    reviewed_at           TIMESTAMPTZ,
    reviewer_id           VARCHAR(128),
    decision_reason       TEXT,
    merge_status          VARCHAR(32)      NOT NULL DEFAULT 'not_started' CHECK (
        merge_status IN ('not_started', 'link_pending', 'not_applicable')
    ),
    reconciliation_status VARCHAR(32)      NOT NULL DEFAULT 'not_started' CHECK (
        reconciliation_status IN (
            'not_started',
            'pending',
            'completed',
            'failed',
            'not_applicable'
        )
    ),
    reconciled_at         TIMESTAMPTZ,
    reconciliation_error  TEXT,
    CONSTRAINT chk_review_distinct_pair CHECK (record_a <> record_b),
    CONSTRAINT chk_review_decision_consistency CHECK (
        (
            status = 'pending'
            AND reviewed_at IS NULL
            AND reviewer_id IS NULL
            AND decision_reason IS NULL
            AND merge_status = 'not_started'
        )
        OR (
            status = 'approved'
            AND reviewed_at IS NOT NULL
            AND reviewer_id IS NOT NULL
            AND decision_reason IS NOT NULL
            AND merge_status = 'link_pending'
        )
        OR (
            status = 'rejected'
            AND reviewed_at IS NOT NULL
            AND reviewer_id IS NOT NULL
            AND decision_reason IS NOT NULL
            AND merge_status = 'not_applicable'
        )
    )
);

-- Enforce unordered pair + model_version uniqueness for active pending reviews.
CREATE UNIQUE INDEX IF NOT EXISTS uq_review_queue_pending_pair_version
    ON review.review_queue (
        LEAST(record_a, record_b),
        GREATEST(record_a, record_b),
        COALESCE(model_version, '')
    )
    WHERE status = 'pending';

CREATE INDEX IF NOT EXISTS idx_review_queue_status_created
    ON review.review_queue (status, created_at DESC, review_id DESC);

CREATE INDEX IF NOT EXISTS idx_review_queue_reconciliation
    ON review.review_queue (reconciliation_status, status, reviewed_at);

CREATE INDEX IF NOT EXISTS idx_review_queue_run_id
    ON review.review_queue (run_id)
    WHERE run_id IS NOT NULL;

CREATE TABLE IF NOT EXISTS review.review_decision_audit (
    event_id        UUID         PRIMARY KEY,
    review_id       UUID         NOT NULL REFERENCES review.review_queue (review_id) ON DELETE CASCADE,
    previous_status VARCHAR(16)  NOT NULL CHECK (previous_status IN ('pending', 'approved', 'rejected')),
    new_status      VARCHAR(16)  NOT NULL CHECK (new_status IN ('approved', 'rejected')),
    reviewer_id     VARCHAR(128) NOT NULL,
    decision_reason TEXT         NOT NULL,
    model_version   VARCHAR(128),
    created_at      TIMESTAMPTZ  NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_review_decision_audit_review_created
    ON review.review_decision_audit (review_id, created_at ASC, event_id ASC);
