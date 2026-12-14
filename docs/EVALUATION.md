# Track E – Pairwise F1 Evaluation Module (`evaluation/`)

Standalone evaluation module for scoring predicted patient entity groupings against ground-truth `master_patient_id` mappings on the **development** (`20,011` records) and **sealed test** (`40,011` records) splits.

---

## 1. Metric Definitions (Exact $O(N)$ Pairwise F1)

Evaluation compares the set of unordered record pairs $\{r_1, r_2\}$ ($r_1 \neq r_2$) within the target split:

- **True Positive (`TP`):** Records belonging to the same `master_patient_id` that were assigned the same `predicted_entity_id`.
- **False Positive (`FP`):** Records belonging to different `master_patient_id`s that were wrongly merged into the same `predicted_entity_id`.
- **False Negative (`FN`):** Records belonging to the same `master_patient_id` that were split across different `predicted_entity_id`s.
- **Precision:** $\frac{\text{TP}}{\text{TP} + \text{FP}}$ (`0.0` when $\text{TP} + \text{FP} = 0$)
- **Recall:** $\frac{\text{TP}}{\text{TP} + \text{FN}}$ (`0.0` when $\text{TP} + \text{FN} = 0$)
- **F1:** $\frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$ (`0.0` when $\text{Precision} + \text{Recall} = 0$)

Pair counts are computed exactly via contingency-table combinatorics $\binom{k}{2} = \frac{k(k-1)}{2}$ in $O(N)$ time and $O(N)$ memory (label-invariant to predicted entity ID naming, and safe even if a model collapses all records into a single cluster).

---

## 2. Expected Input Formats (Matching Module Output Contract)

The evaluator accepts predicted entity assignments in any of **three formats**:

### Option A: PostgreSQL Table (`matching.record_entity_assignments`) — Recommended
Write your matching run output as `MATCHING_DB_USER` (`track_e_matcher`) into:
1. `matching.predicted_entities (run_id, predicted_entity_id)`
2. `matching.record_entity_assignments (run_id, source_record_id, predicted_entity_id, confidence_score)`

Then evaluate by passing `--run-id <run_id>`.

### Option B: Predictions CSV File
A UTF-8 CSV containing at least these two columns (extra columns such as `confidence_score` or `run_id` are allowed and ignored):

```csv
source_record_id,predicted_entity_id
HOSP_A_000012,ENT_00001
CLIN_B_004819,ENT_00001
LAB_C_019204,ENT_00002
```

### Option C: Python In-Memory API
Pass a `dict[str, str]` (`{source_record_id: predicted_entity_id}`), a `pandas.DataFrame` with `source_record_id` and `predicted_entity_id` columns, or an iterable of `(source_record_id, predicted_entity_id)` tuples.

### Input Validation Rules
- Every `source_record_id` must appear **at most once** in predictions (duplicates raise `ValueError`).
- Neither `source_record_id` nor `predicted_entity_id` may be empty or null.
- Predictions for records outside the target split (e.g., a full-dataset matching run) are ignored and reported under `extra_records_ignored`.
- By default (`missing_policy="error"`), all records in the target split must be present in predictions. Pass `--missing-policy singleton` to treat omitted records as unique singletons (penalizing recall via `FN`).

---

## 3. CLI Usage

### Development Split Evaluation (`dev`)

```powershell
# Evaluate a PostgreSQL matching run against eval.v_dev_ground_truth (via EVAL_DB_USER)
python -m evaluation.cli --split dev --run-id my_run_v1

# Include per-pair-type diagnostics across eval.dev_pairs (twins, lookalikes, families, random)
python -m evaluation.cli --split dev --run-id my_run_v1 --dev-pair-diagnostics

# Evaluate a predictions CSV using PostgreSQL or local dev CSV ground truth
python -m evaluation.cli --split dev --predictions-csv path/to/dev_predictions.csv --gt-source db
python -m evaluation.cli --split dev --predictions-csv path/to/dev_predictions.csv --gt-source csv --json --output dev_report.json
```

### Sealed Test Split Evaluation (`sealed_test`)

```powershell
# Sealed test evaluation ONLY reads PostgreSQL eval.v_sealed_test_ground_truth via EVAL_DB_USER
# and requires explicit --confirm-sealed-eval confirmation:
python -m evaluation.cli --split sealed_test --run-id final_submission_v1 --confirm-sealed-eval
python -m evaluation.cli --split sealed_test --predictions-csv path/to/test_predictions.csv --confirm-sealed-eval --output sealed_report.json
```

---

## 4. Python API Usage

```python
from evaluation import evaluate_dev, evaluate_sealed_test

# Development evaluation (in-memory dict, CSV, or DB run_id)
dev_report = evaluate_dev(
    run_id="my_run_v1",
    gt_source="db",
    include_dev_pair_diagnostics=True,
)
print(dev_report.format_text())
print(dev_report.to_dict())

# Sealed test evaluation (strictly via EVAL_DB_USER in PostgreSQL; aggregate metrics only)
test_report = evaluate_sealed_test(run_id="final_submission_v1")
print(test_report.format_text())
```

---

## 5. Sealed Test Security & Role Isolation

- All PostgreSQL ground-truth queries authenticate exclusively via `db.connection.connect_evaluator()` (`EVAL_DB_USER`) and verify `SELECT current_user = EVAL_DB_USER` before querying `eval.*`.
- `MATCHING_DB_USER` (`track_e_matcher`) has zero privileges on `eval.*` at the PostgreSQL RBAC layer.
- `evaluate_sealed_test()` has **no CSV fallback**, rejects `--gt-source csv` and `--dev-pair-diagnostics`, and returns **aggregate metrics only** (`TP`, `FP`, `FN`, `precision`, `recall`, `f1`, and record/entity counts) — never exposing any `master_patient_id` or per-record labels.
- On Team / Unsealed Mode databases (`eval.v_sealed_test_ground_truth` has `0` rows), `evaluate_sealed_test()` fails cleanly with a descriptive `RuntimeError`.
