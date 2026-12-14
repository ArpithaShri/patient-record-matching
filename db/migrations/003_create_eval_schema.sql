-- Migration 003: Create strictly isolated eval schema tables.
-- Access to this entire schema is physically denied to the matching pipeline role.

-- Canonical synthetic master patient identities (131,750 baseline + 8,500 extension = 140,250)
CREATE TABLE IF NOT EXISTS eval.master_patients (
    master_patient_id       VARCHAR(32) PRIMARY KEY,
    origin_batch            VARCHAR(16) NOT NULL
        CONSTRAINT chk_master_origin_batch
        CHECK (origin_batch IN ('baseline', 'extension')),
    first_name              TEXT        NOT NULL,
    middle_initial          VARCHAR(8),
    last_name               TEXT        NOT NULL,
    date_of_birth           DATE        NOT NULL,
    gender                  VARCHAR(32) NOT NULL,
    phone_number            VARCHAR(20),
    street_address          TEXT,
    unit                    VARCHAR(32),
    city                    TEXT,
    state                   VARCHAR(8),
    zip_code                VARCHAR(16),
    insurance_member_number VARCHAR(32),
    email                   TEXT,
    household_id            VARCHAR(32),
    twin_pair_id            VARCHAR(32),
    lookalike_pair_id       VARCHAR(32),
    cluster_id              VARCHAR(32) NOT NULL,
    is_twin                 BOOLEAN     NOT NULL DEFAULT FALSE,
    is_family_member        BOOLEAN     NOT NULL DEFAULT FALSE,
    is_lookalike            BOOLEAN     NOT NULL DEFAULT FALSE,
    patient_group           VARCHAR(16)
        CONSTRAINT chk_master_patient_group
        CHECK (patient_group IS NULL OR patient_group IN ('group_a', 'group_b', 'group_c', 'singleton'))
);

COMMENT ON TABLE eval.master_patients IS
    'Canonical synthetic identities and internal hard-negative relationship groups (twins, family households, lookalikes). Evaluation/audit only; never accessible to matching models.';

-- Ground-truth mappings: source_record_id -> master_patient_id (230,000 rows)
CREATE TABLE IF NOT EXISTS eval.ground_truth_mappings (
    source_record_id  VARCHAR(32) PRIMARY KEY
        REFERENCES raw.source_records (source_record_id),
    master_patient_id VARCHAR(32) NOT NULL
        REFERENCES eval.master_patients (master_patient_id),
    batch_id          VARCHAR(32) NOT NULL
        REFERENCES raw.ingestion_batches (batch_id),
    split_name        VARCHAR(16)
        CONSTRAINT chk_eval_split_name
        CHECK (split_name IS NULL OR split_name IN ('train', 'dev', 'test')),
    is_sealed         BOOLEAN     NOT NULL DEFAULT FALSE,
    -- Enforce that ONLY baseline_4source records receive train/dev/test splits,
    -- while Source E and late_batch remain outside baseline splits (split_name IS NULL).
    CONSTRAINT chk_baseline_vs_extension_split CHECK (
        (batch_id = 'baseline_4source' AND split_name IS NOT NULL AND is_sealed = (split_name = 'test'))
        OR
        (batch_id <> 'baseline_4source' AND split_name IS NULL AND is_sealed = FALSE)
    )
);

COMMENT ON TABLE eval.ground_truth_mappings IS
    'Authoritative source_record_id -> master_patient_id ground truth for baseline and extensions. Baseline test rows have is_sealed = TRUE. Extensions (Source E, late_batch) intentionally have split_name IS NULL.';

-- Labeled development evaluation pairs (29,108 pairs from baseline dev split)
CREATE TABLE IF NOT EXISTS eval.dev_pairs (
    pair_id     BIGSERIAL   PRIMARY KEY,
    record_id_1 VARCHAR(32) NOT NULL
        REFERENCES raw.source_records (source_record_id),
    record_id_2 VARCHAR(32) NOT NULL
        REFERENCES raw.source_records (source_record_id),
    label       SMALLINT    NOT NULL
        CONSTRAINT chk_dev_pair_label CHECK (label IN (0, 1)),
    pair_type   VARCHAR(32) NOT NULL
        CONSTRAINT chk_dev_pair_type
        CHECK (pair_type IN (
            'match',
            'hard_negative_twin',
            'hard_negative_lookalike',
            'hard_negative_family',
            'random_negative'
        )),
    -- Enforce canonical ordering to prevent both self-pairs (A, A) and reversed duplicates (B, A)
    CONSTRAINT chk_dev_pair_canonical_order CHECK (record_id_1 < record_id_2),
    CONSTRAINT uq_dev_pairs_canonical       UNIQUE (record_id_1, record_id_2)
);

COMMENT ON TABLE eval.dev_pairs IS
    'Labeled positive and negative (hard-negative + random) evaluation pairs for the baseline development split. Enforces canonical ordering (record_id_1 < record_id_2) so reversed duplicates are impossible.';
