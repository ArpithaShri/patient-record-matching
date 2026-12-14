# Known limitations and dependencies

- Matching uses an explicit development stub. The repository has blocking and feature extraction but no trained model, trainer, artifact, or calibrated scoring engine.
- Score thresholds `0.65` and `0.95` are provisional API configuration, not calibrated operational cutoffs.
- Matching API does not load candidate records from PostgreSQL or invoke the team's blocking/features end-to-end; the `RealMatcher` adapter contract is present for integration.
- Human review uses an in-memory repository in development. PostgreSQL review tables are only proposed in `docs/proposals/review_queue_migration_proposal.sql`; Person 1's confirmation is required before schema work. Process restarts lose in-memory reviews.
- Review authentication is a shared API key and one configured reviewer ID, not a production identity/access-control system.
- No automatic entity merges occur. The entity assignment tables exist but no approved decision handoff/grouping workflow was found.
- Incremental verification checks ingestion/schema/baseline invariants; it does not perform model-based incremental matching.
- No actual prediction artifact was available when this work was performed. Error-slice results are therefore pending predictions; only utility mechanics are tested with synthetic fixtures.
- Python 3.14.8 on Windows x64 is the only runtime combination verified with the pinned dependency set here. Other Python versions/platforms require CI confirmation.
- PostgreSQL integration and Docker Compose could not be exercised locally because no PostgreSQL client/service was available and the Docker daemon was stopped. CI is configured but has not run in this workspace.
- Team member names/individual contribution statements require confirmation. Repository components can be described, but attribution should not be inferred.
