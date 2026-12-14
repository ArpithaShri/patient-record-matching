-- Migration 005: Support Team / Unsealed Mode when master_patients.csv and
-- baseline ground_truth.csv (which contain sealed test mappings) are excluded from Git.
-- Allows minimal `unsealed_stub` master_patient_id rows while preserving full NOT NULL
-- guarantees for canonical 'baseline' and 'extension' master identities.

ALTER TABLE eval.master_patients
    DROP CONSTRAINT IF EXISTS chk_master_origin_batch;

ALTER TABLE eval.master_patients
    ADD CONSTRAINT chk_master_origin_batch
    CHECK (origin_batch IN ('baseline', 'extension', 'unsealed_stub'));

ALTER TABLE eval.master_patients
    ALTER COLUMN first_name    DROP NOT NULL,
    ALTER COLUMN last_name     DROP NOT NULL,
    ALTER COLUMN date_of_birth DROP NOT NULL,
    ALTER COLUMN gender        DROP NOT NULL,
    ALTER COLUMN cluster_id    DROP NOT NULL;

ALTER TABLE eval.master_patients
    DROP CONSTRAINT IF EXISTS chk_master_full_fields_required;

ALTER TABLE eval.master_patients
    ADD CONSTRAINT chk_master_full_fields_required CHECK (
        origin_batch = 'unsealed_stub'
        OR (
            first_name IS NOT NULL
            AND last_name IS NOT NULL
            AND date_of_birth IS NOT NULL
            AND gender IS NOT NULL
            AND cluster_id IS NOT NULL
        )
    );
