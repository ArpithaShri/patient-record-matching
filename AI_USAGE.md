# AI-assisted development notes

AI assistance was used for API integration, compatibility review, tests, documentation, and local delivery tooling. A human should review changes and validate any deployment configuration. AI assistance did not produce a trained model or prediction results.

## Issues detected and corrected

- **Alias-conflict validation rejected valid requests:** an early validator implementation passed the alias label as one of the candidate values, so requests with otherwise consistent alternate field names could be rejected. Focused alias and request tests exposed the issue; the validator was corrected to compare only the supplied values while keeping the canonical label for safe error reporting.
- **Empty fake matcher in compatibility tests:** some record-format tests used `FakeMatcher()` which returned an empty list, proving request translation but not response handling. The fixture now returns a candidate and asserts it appears in the validated API response.
- **Over-broad Ruff auto-fix touched a teammate test:** an earlier formatter/linter auto-fix changed a teammate-owned test file. The change was noticed in the diff and restored before integration; this work used check-only linting for shared code and did not retain unrelated formatting edits.

## Attribution

The repository includes normalization, blocking, feature extraction, PostgreSQL loading/RBAC, and evaluation work by project contributors. Their names and exact individual AI usage have not been confirmed, so no personal attribution or AI-use claim is made here.
