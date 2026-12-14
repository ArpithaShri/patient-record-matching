# Known limitations and dependencies

- Matching uses an explicit development stub. The repository has blocking and feature extraction but no trained model, trainer, artifact, or calibrated scoring engine.
- Score thresholds `0.65` and `0.95` are provisional API configuration, not calibrated operational cutoffs.
- Matching API does not load candidate records from PostgreSQL or invoke the team's blocking/features end-to-end; the `RealMatcher` adapter contract is present for integration.
- Human review uses an in-memory repository in development. PostgreSQL review tables are only proposed in `docs/proposals/review_queue_migration_proposal.sql`; Person 1's confirmation is required before schema work. Process restarts lose in-memory reviews.
- Review authentication is a shared API key and one configured reviewer ID, not a production identity/access-control system.
- No automatic entity merges occur. The entity assignment tables exist but no approved decision handoff/grouping workflow was found.
- Incremental verification checks ingestion/schema/baseline invariants; it does not perform model-based incremental matching.
- The matching database contains zero predicted record assignments and zero predicted entities. No actual development predictions were available, so error-slice result metrics remain pending; only utility mechanics are tested with synthetic fixtures.
- Python 3.14.8 on Windows x64 is the only runtime combination verified with the pinned dependency set here. Other Python versions/platforms require CI confirmation.
- Docker Compose and PostgreSQL 18.3 were verified locally. Team Mode loaded 230,000 source rows and 159,989 unsealed GT rows, with zero sealed labels. The API and DB containers both passed health checks. CI is configured but has not run because local commits have not been pushed.
- PostgreSQL review persistence remains unavailable; no approved review schema or review tables exist. The proposal under `docs/proposals/` has no approval recorded on the refreshed GitHub main/PR review history.
- Team member names/individual contribution statements require confirmation. Repository components can be described, but attribution should not be inferred.
