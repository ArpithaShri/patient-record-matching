.PHONY: setup test lint lint-all run generate load train predict evaluate all

PYTHON ?= python
OUTPUT_ROOT ?= build/generated

setup:
	$(PYTHON) -m pip install -r requirements.txt

test:
	$(PYTHON) -m scripts.run_tests_in_isolated_copy

lint:
	$(PYTHON) -m ruff check api scripts/error_slices.py scripts/run_tests_in_isolated_copy.py tests/test_api.py tests/test_review_api.py tests/test_review_repository.py tests/test_review_service.py tests/test_feature_evidence_adapter.py tests/test_error_slices.py

lint-all:
	$(PYTHON) -m ruff check .

run:
	$(PYTHON) -m uvicorn api.main:app --reload

generate:
	$(PYTHON) -m scripts.generate_master --output-root $(OUTPUT_ROOT)
	$(PYTHON) -m scripts.generate_sources --output-root $(OUTPUT_ROOT)
	$(PYTHON) -m scripts.generate_ground_truth --output-root $(OUTPUT_ROOT)
	$(PYTHON) -m scripts.validate_dataset --output-root $(OUTPUT_ROOT)
	$(PYTHON) -m scripts.split_dataset --output-root $(OUTPUT_ROOT)
	$(PYTHON) -m scripts.validate_dataset --check-splits --output-root $(OUTPUT_ROOT)
	$(PYTHON) -m scripts.generate_kickoff_extensions --output-root $(OUTPUT_ROOT)
	$(PYTHON) -m scripts.validate_dataset --check-splits --check-extensions --output-root $(OUTPUT_ROOT)
	$(PYTHON) -m scripts.verify_incremental_batch --output-root $(OUTPUT_ROOT)

load:
	$(PYTHON) -m db.setup_all --mode team

train:
	@echo "No model trainer or trained model artifact exists in the current team repository." >&2
	@exit 2

predict:
	@echo "No production scoring pipeline exists; StubMatcher is explicitly a development stub." >&2
	@exit 2

evaluate:
	@test -n "$(PREDICTIONS_CSV)" || (echo "Set PREDICTIONS_CSV to a source_record_id,predicted_entity_id CSV" >&2; exit 2)
	$(PYTHON) -m evaluation.cli --split dev --predictions-csv "$(PREDICTIONS_CSV)" --gt-source csv --dev-pair-diagnostics

all: lint test
