-- Migration 002: Create matching schema tables.
-- Contains ONLY model-facing split membership and downstream prediction target tables.
-- Never stores ground-truth master_patient_id or evaluation labels.

-- Baseline split membership (200,000 baseline records ONLY; extensions remain outside baseline splits)
CREATE TABLE IF NOT EXISTS matching.split_records (
    source_record_id VARCHAR(32) PRIMARY KEY
        REFERENCES raw.source_records (source_record_id),
    split_name       VARCHAR(16) NOT NULL
        CONSTRAINT chk_matching_split_name
        CHECK (split_name IN ('train', 'dev', 'test'))
);

COMMENT ON TABLE matching.split_records IS
    'Model-facing train/dev/test split assignment for the original 200,000 baseline records ONLY. Source E (20,000) and late_batch (10,000) remain outside baseline splits unless a separate extension split is deliberately introduced.';

-- Downstream target table for predicted patient entities (populated by future matching runs)
CREATE TABLE IF NOT EXISTS matching.predicted_entities (
    run_id              VARCHAR(64) NOT NULL,
    predicted_entity_id VARCHAR(64) NOT NULL,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (run_id, predicted_entity_id)
);

COMMENT ON TABLE matching.predicted_entities IS
    'Target registry of predicted consolidated patient entities created by downstream matching pipeline runs.';

-- Downstream target table mapping source_record_id -> predicted_entity_id per run
CREATE TABLE IF NOT EXISTS matching.record_entity_assignments (
    run_id              VARCHAR(64)   NOT NULL,
    source_record_id    VARCHAR(32)   NOT NULL
        REFERENCES raw.source_records (source_record_id),
    predicted_entity_id VARCHAR(64)   NOT NULL,
    confidence_score    NUMERIC(5, 4)
        CONSTRAINT chk_confidence_range
        CHECK (confidence_score IS NULL OR (confidence_score >= 0.0 AND confidence_score <= 1.0)),
    assigned_at         TIMESTAMPTZ   NOT NULL DEFAULT NOW(),
    PRIMARY KEY (run_id, source_record_id),
    CONSTRAINT fk_predicted_entity
        FOREIGN KEY (run_id, predicted_entity_id)
        REFERENCES matching.predicted_entities (run_id, predicted_entity_id)
);

COMMENT ON TABLE matching.record_entity_assignments IS
    'Target mapping of source records to predicted patient entities produced by downstream matching pipeline runs (supports incremental batch runs).';
