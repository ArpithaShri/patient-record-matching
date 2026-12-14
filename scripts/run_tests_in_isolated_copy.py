"""Run the full test suite after generating data in a disposable code copy."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GENERATION_COMMANDS = (
    ("scripts.generate_master",),
    ("scripts.generate_sources",),
    ("scripts.generate_ground_truth",),
    ("scripts.validate_dataset",),
    ("scripts.split_dataset",),
    ("scripts.validate_dataset", "--check-splits"),
    ("scripts.generate_kickoff_extensions",),
    ("scripts.validate_dataset", "--check-splits", "--check-extensions"),
    ("scripts.verify_incremental_batch",),
)
IGNORED_COPY_NAMES = {
    ".git",
    ".venv",
    "venv",
    ".env",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    "build",
    "artifacts",
}


def _ignore(directory: str, names: list[str]) -> set[str]:
    ignored = set(names) & IGNORED_COPY_NAMES
    if Path(directory).name == "dataset":
        ignored |= set(names) & {"master_patients.csv", "ground_truth.csv", "_internal", "extensions"}
    return ignored


def main() -> int:
    """Make a temporary copy, generate the full workspace, and run all pytest tests."""
    with tempfile.TemporaryDirectory(prefix="patientgraph-full-test-") as temp_root:
        copy_root = Path(temp_root) / "project"
        shutil.copytree(PROJECT_ROOT, copy_root, ignore=_ignore)
        for command in GENERATION_COMMANDS:
            subprocess.run(
                [sys.executable, "-m", *command], cwd=copy_root, check=True
            )
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "-q"], cwd=copy_root, check=False
        )
        return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
