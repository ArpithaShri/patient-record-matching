-- Migration 004: Standard B-tree indexes and convenience views across raw and eval schemas.
-- Zero custom PostgreSQL extensions required for maximum portability.

-- ============================================================================
-- Indexes on raw.source_records
-- ============================================================================
CREATE INDEX IF NOT EXISTS idx_source_records_source_batch
    ON raw.source_records (source_code, batch_id);

CREATE INDEX IF NOT EXISTS idx_source_records_batch_date
    ON raw.source_records (batch_id, record_date_parsed);

CREATE INDEX IF NOT EXISTS idx_source_records_record_date
    ON raw.source_records (record_date_parsed);

CREATE INDEX IF NOT EXISTS idx_source_records_dob_raw
    ON raw.source_records (date_of_birth_raw)
    WHERE date_of_birth_raw IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_source_records_phone_raw
    ON raw.source_records (phone_number_raw)
    WHERE phone_number_raw IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_source_records_email
    ON raw.source_records (email_address)
    WHERE email_address IS NOT NULL;

-- ============================================================================
-- Indexes on matching tables
-- ============================================================================
CREATE INDEX IF NOT EXISTS idx_matching_split_records_split_name
    ON matching.split_records (split_name);

CREATE INDEX IF NOT EXISTS idx_matching_assignments_entity
    ON matching.record_entity_assignments (run_id, predicted_entity_id);

-- ============================================================================
-- Indexes on eval tables
-- ============================================================================
CREATE INDEX IF NOT EXISTS idx_eval_master_cluster_id
    ON eval.master_patients (cluster_id);

CREATE INDEX IF NOT EXISTS idx_eval_master_household_id
    ON eval.master_patients (household_id)
    WHERE household_id IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_eval_master_twin_pair_id
    ON eval.master_patients (twin_pair_id)
    WHERE twin_pair_id IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_eval_master_lookalike_pair_id
    ON eval.master_patients (lookalike_pair_id)
    WHERE lookalike_pair_id IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_eval_gt_master_patient_id
    ON eval.ground_truth_mappings (master_patient_id);

CREATE INDEX IF NOT EXISTS idx_eval_gt_batch_split
    ON eval.ground_truth_mappings (batch_id, split_name);

CREATE INDEX IF NOT EXISTS idx_eval_gt_is_sealed
    ON eval.ground_truth_mappings (is_sealed);

CREATE INDEX IF NOT EXISTS idx_eval_dev_pairs_type_label
    ON eval.dev_pairs (pair_type, label);

-- ============================================================================
-- Convenience Views in raw (model-facing, zero ground truth)
-- ============================================================================
CREATE OR REPLACE VIEW raw.v_baseline_records AS
SELECT *
FROM raw.source_records
WHERE batch_id = 'baseline_4source';

CREATE OR REPLACE VIEW raw.v_source_e_records AS
SELECT *
FROM raw.source_records
WHERE batch_id = 'extension_source_e';

CREATE OR REPLACE VIEW raw.v_late_batch_records AS
SELECT *
FROM raw.source_records
WHERE batch_id = 'extension_late_batch';

-- ============================================================================
-- Convenience Views in eval (strictly isolated; blocked from matching role)
-- ============================================================================
CREATE OR REPLACE VIEW eval.v_train_ground_truth AS
SELECT source_record_id, master_patient_id, batch_id, split_name
FROM eval.ground_truth_mappings
WHERE batch_id = 'baseline_4source'
  AND split_name = 'train'
  AND is_sealed = FALSE;

CREATE OR REPLACE VIEW eval.v_dev_ground_truth AS
SELECT source_record_id, master_patient_id, batch_id, split_name
FROM eval.ground_truth_mappings
WHERE batch_id = 'baseline_4source'
  AND split_name = 'dev'
  AND is_sealed = FALSE;

CREATE OR REPLACE VIEW eval.v_sealed_test_ground_truth AS
SELECT source_record_id, master_patient_id, batch_id, split_name, is_sealed
FROM eval.ground_truth_mappings
WHERE batch_id = 'baseline_4source'
  AND split_name = 'test'
  AND is_sealed = TRUE;
