"""Single-command portable PostgreSQL setup, loading, and validation runner.

Executes:
  1. db.init_db     - Create database (if absent), apply SQL migrations, configure RBAC
  2. db.load_data   - Idempotently load baseline (200K), Source E (20K), late_batch (10K)
  3. db.validate_db - Verify counts, constraints, split/cluster isolation, and live RBAC

Usage:
    python -m db.setup_all
"""

from __future__ import annotations

import argparse

from db.connection import get_db_config
from db.init_db import init_database
from db.load_data import load_all
from db.validate_db import validate_database


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Initialize PostgreSQL schema + RBAC, load all synthetic datasets, and validate."
    )
    parser.add_argument(
        "--skip-consistency-check",
        action="store_true",
        help="Skip verifying existing rows match incoming CSVs on conflict.",
    )
    args = parser.parse_args()

    cfg = get_db_config()
    print(f"[setup_all] Target PostgreSQL: {cfg.host}:{cfg.port}/{cfg.database}")
    init_database(cfg)
    load_all(stage="all", cfg=cfg, verify_existing=not args.skip_consistency_check)
    validate_database(cfg)
    print("[setup_all] Database setup, loading, and validation completed successfully.")


if __name__ == "__main__":
    main()
