-- DRAFT ONLY: coordination proposal, not an applied migration.
-- Confirm schema/role conventions with Person 1 before moving into db/migrations.
-- Uses source IDs from raw.source_records.source_record_id (VARCHAR(32)).

CREATE SCHEMA IF NOT EXISTS review;
REVOKE ALL ON SCHEMA review FROM PUBLIC;

CREATE TABLE review.review_queue (
    review_id UUID PRIMARY KEY,
    record_a VARCHAR(32) NOT NULL
        REFERENCES raw.source_records (source_record_id),
    record_b VARCHAR(32) NOT NULL
        REFERENCES raw.source_records (source_record_id),
    score NUMERIC(12, 10) NOT NULL
        CHECK (score >= 0 AND score <= 1),
    raw_band VARCHAR(16) NOT NULL
        CHECK (raw_band IN ('auto_match', 'review', 'no_match')),
    recommended_action VARCHAR(32) NOT NULL
        CHECK (recommended_action = 'manual_review'),
    reason_codes TEXT[] NOT NULL DEFAULT ARRAY[]::TEXT[],
    reasons JSONB NOT NULL DEFAULT '[]'::JSONB,
    safety_flags TEXT[] NOT NULL DEFAULT ARRAY[]::TEXT[],
    features JSONB NOT NULL DEFAULT '{}'::JSONB,
    model_version TEXT,
    matcher_mode VARCHAR(16) NOT NULL
        CHECK (matcher_mode IN ('stub', 'ml')),
    is_synthetic BOOLEAN NOT NULL DEFAULT FALSE,
    status VARCHAR(16) NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending', 'approved', 'rejected')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    reviewed_at TIMESTAMPTZ,
    reviewer_id VARCHAR(128),
    decision_reason TEXT,
    merge_status VARCHAR(24) NOT NULL DEFAULT 'not_started'
        CHECK (merge_status IN ('not_started', 'link_pending', 'not_applicable')),
    CONSTRAINT chk_review_distinct_records CHECK (record_a <> record_b),
    CONSTRAINT chk_review_model_version CHECK (
        model_version IS NULL OR BTRIM(model_version) <> ''
    ),
    CONSTRAINT chk_review_decision_state CHECK (
        (status = 'pending'
            AND reviewed_at IS NULL
            AND reviewer_id IS NULL
            AND decision_reason IS NULL
            AND merge_status = 'not_started')
        OR
        (status = 'approved'
            AND reviewed_at IS NOT NULL
            AND reviewer_id IS NOT NULL
            AND decision_reason IS NOT NULL
            AND merge_status = 'link_pending')
        OR
        (status = 'rejected'
            AND reviewed_at IS NOT NULL
            AND reviewer_id IS NOT NULL
            AND decision_reason IS NOT NULL
            AND merge_status = 'not_applicable')
    )
);

-- Treat reversed record pairs as the same request. Empty string is reserved as
-- the null model-version key by chk_review_model_version.
CREATE UNIQUE INDEX uq_review_queue_pending_pair_model
    ON review.review_queue (
        LEAST(record_a, record_b),
        GREATEST(record_a, record_b),
        COALESCE(model_version, '')
    )
    WHERE status = 'pending';

CREATE INDEX idx_review_queue_status_created
    ON review.review_queue (status, created_at, review_id);
CREATE INDEX idx_review_queue_record_a ON review.review_queue (record_a);
CREATE INDEX idx_review_queue_record_b ON review.review_queue (record_b);

CREATE TABLE review.review_decision_audit (
    event_id UUID PRIMARY KEY,
    review_id UUID NOT NULL UNIQUE
        REFERENCES review.review_queue (review_id),
    previous_status VARCHAR(16) NOT NULL CHECK (previous_status = 'pending'),
    new_status VARCHAR(16) NOT NULL CHECK (new_status IN ('approved', 'rejected')),
    reviewer_id VARCHAR(128) NOT NULL CHECK (BTRIM(reviewer_id) <> ''),
    decision_reason TEXT NOT NULL CHECK (BTRIM(decision_reason) <> ''),
    occurred_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    model_version TEXT
);

CREATE INDEX idx_review_audit_review_time
    ON review.review_decision_audit (review_id, occurred_at);

-- Group role has no login secret. Provision a separate application login and
-- grant this role outside migrations; never reuse admin, matcher, or evaluator.
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'patientgraph_review') THEN
        CREATE ROLE patientgraph_review
            NOLOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT;
    END IF;
END
$$;

GRANT USAGE ON SCHEMA review, raw TO patientgraph_review;
GRANT SELECT ON raw.source_records TO patientgraph_review;
GRANT SELECT, INSERT, UPDATE ON review.review_queue TO patientgraph_review;
GRANT SELECT, INSERT ON review.review_decision_audit TO patientgraph_review;
REVOKE ALL ON SCHEMA eval FROM patientgraph_review;
