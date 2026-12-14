-- Migration 001: Create schemas (raw, matching, eval) and raw ingestion tables.
-- Standard PostgreSQL 13+ SQL only (zero custom extensions required).

CREATE SCHEMA IF NOT EXISTS raw;
CREATE SCHEMA IF NOT EXISTS matching;
CREATE SCHEMA IF NOT EXISTS eval;

-- Harden default PUBLIC access across schemas immediately
REVOKE ALL ON SCHEMA public FROM PUBLIC;
REVOKE ALL ON SCHEMA raw FROM PUBLIC;
REVOKE ALL ON SCHEMA matching FROM PUBLIC;
REVOKE ALL ON SCHEMA eval FROM PUBLIC;

COMMENT ON SCHEMA raw IS
    'Model-facing synthetic source records (Sources A-E and Late Batch). Never contains ground-truth master_patient_id.';
COMMENT ON SCHEMA matching IS
    'Model-facing baseline split membership (train/dev/test) and downstream predicted entity tables. Zero ground-truth labels.';
COMMENT ON SCHEMA eval IS
    'Strictly isolated evaluation schema (master identities, ground truth, dev pairs, sealed test labels). Physically denied to the matching role.';

-- Reference table of healthcare source systems
CREATE TABLE IF NOT EXISTS raw.source_systems (
    source_code      VARCHAR(16) PRIMARY KEY,
    source_name      VARCHAR(64) NOT NULL UNIQUE,
    record_id_prefix VARCHAR(16) NOT NULL UNIQUE,
    is_baseline      BOOLEAN     NOT NULL,
    schema_notes     TEXT        NOT NULL
);

COMMENT ON TABLE raw.source_systems IS
    'Reference catalog of synthetic healthcare source systems (baseline Sources A-D and extension Source E).';

-- Batch tracking table (supports baseline + incremental extension / late-batch loads)
CREATE TABLE IF NOT EXISTS raw.ingestion_batches (
    batch_id         VARCHAR(32) PRIMARY KEY,
    batch_type       VARCHAR(32) NOT NULL
        CONSTRAINT chk_ingestion_batch_type
        CHECK (batch_type IN ('baseline', 'source_extension', 'late_batch')),
    expected_records INTEGER     NOT NULL
        CONSTRAINT chk_ingestion_expected_pos CHECK (expected_records > 0),
    actual_records   INTEGER     NOT NULL DEFAULT 0
        CONSTRAINT chk_ingestion_actual_nonneg CHECK (actual_records >= 0),
    loaded_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    notes            TEXT
);

COMMENT ON TABLE raw.ingestion_batches IS
    'Tracks immutable dataset loads (baseline_4source, extension_source_e, extension_late_batch) for incremental auditability.';

-- Unified model-facing source records table (Sources A-D + Source E + Late Batch = 230,000 rows)
CREATE TABLE IF NOT EXISTS raw.source_records (
    source_record_id            VARCHAR(32) PRIMARY KEY,
    source_code                 VARCHAR(16) NOT NULL
        REFERENCES raw.source_systems (source_code),
    source_system               VARCHAR(64) NOT NULL,
    batch_id                    VARCHAR(32) NOT NULL
        REFERENCES raw.ingestion_batches (batch_id),
    patient_name                TEXT        NOT NULL,
    date_of_birth_raw           VARCHAR(32),
    gender_raw                  VARCHAR(32),
    phone_number_raw            VARCHAR(32),
    address_raw                 TEXT,
    insurance_member_number_raw VARCHAR(64),
    record_date_raw             VARCHAR(32) NOT NULL,
    record_date_parsed          DATE        NOT NULL,
    email_address               TEXT,
    raw_extra_fields            JSONB       NOT NULL DEFAULT '{}'::jsonb,
    ingested_at                 TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

COMMENT ON TABLE raw.source_records IS
    'All synthetic source records across Sources A-D (baseline), Source E (Telehealth E), and late_batch. Preserves original source_record_id and raw formats without any ground-truth IDs.';
COMMENT ON COLUMN raw.source_records.gender_raw IS
    'Raw source-formatted gender value: Hospital A (Male/Female/Non-Binary), Clinic B (M/F/X), Lab C (MALE/FEMALE/OTHER), Pharmacy D NCPDP numeric (1=Male, 2=Female, 9=Non-Binary/Other), Telehealth E (lowercase/short). NULL when missing.';
COMMENT ON COLUMN raw.source_records.date_of_birth_raw IS
    'Raw source-formatted date of birth preserving cross-system date formats and intentional date-entry errors (including +/-10y decade typos). NULL when missing.';
COMMENT ON COLUMN raw.source_records.email_address IS
    'Additional field populated for Telehealth E (Source E and Telehealth E rows in late_batch). Potentially missing or shared across family members; never a guaranteed unique identifier.';

-- Seed reference catalog of source systems idempotently
INSERT INTO raw.source_systems (source_code, source_name, record_id_prefix, is_baseline, schema_notes)
VALUES
    ('source_a', 'Hospital A',   'HOSP_A', TRUE,  'Formal EHR: LAST, FIRST M; YYYY-MM-DD; Male/Female/Non-Binary; (XXX) XXX-XXXX; PREFIX-XXXX-****'),
    ('source_b', 'Clinic B',     'CLIN_B', TRUE,  'Outpatient EMR: First [M.] Last; MM/DD/YYYY; M/F/X; XXX-XXX-XXXX; ****XXXX'),
    ('source_c', 'Laboratory C', 'LAB_C',  TRUE,  'HL7/LIS uppercase: FIRST [M] LAST; YYYYMMDD; MALE/FEMALE/OTHER; XXXXXXXXXX; PR-XXXXXX'),
    ('source_d', 'Pharmacy D',   'PHRM_D', TRUE,  'Retail PBM: Last, First; DD-MMM-YYYY; NCPDP numeric gender (1=Male, 2=Female, 9=Other); XXX.XXX.XXXX; ***XXXX-XX'),
    ('source_e', 'Telehealth E', 'TELE_E', FALSE, 'Telehealth portal extension: renamed columns, ISO-8601 visit_timestamp, lowercase sex, +1-XXX-XXX-XXXX, plus email_address')
ON CONFLICT (source_code) DO NOTHING;
