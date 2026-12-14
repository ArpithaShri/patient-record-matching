# API matching compatibility

## Request input

`MatchRequest` accepts the existing API vocabulary and the teammate record
vocabulary. `source_record_id` adapts to the API `record_id` and is also retained
for the feature pipeline. `patient_name` adapts to `full_name` and is passed as
`patient_name` for the team feature contract. The Source E names `dob`, `sex`,
`contact_phone`, `residential_address`, and `insurance_partial_id`, plus raw DB
column names, adapt to the corresponding canonical fields. Conflicting values
for aliases are rejected with HTTP 422.

`insurance_member_number` and `insurance_member_partial` are different fields.
The team feature extractor receives the raw `insurance_member_number` value and
classifies masked/partial values itself. An explicitly partial input remains in
`insurance_member_partial`; `insurance_partial_id` maps only to that field.

## Feature evidence

The API adapts pair features only for explanation and safety classification.
The candidate score and original feature map remain unchanged in the response.

| Team feature(s) | API explanation input | Meaning and limits |
| --- | --- | --- |
| `name_jaro_winkler`, `name_edit_similarity`, `name_token_sort_similarity` | `name_similarity`; exact only when Jaro-Winkler is `1.0` | Similarity metrics are normalized to `[0, 1]`. Missing name flags suppress the reason. Similarity does not establish spelling variation or conflict. |
| `dob_exact_match` | `dob_match=true` | Exact unambiguous ISO-date equality. |
| `dob_day_month_swapped_match` | `dob_day_month_swap=true` | Includes ambiguous candidate overlap, so it is uncertainty and requires review. |
| `dob_exact_match=0` plus missing, ambiguous, swap, and one-day flags all `0` | `dob_conflict=true` | A conflict is derived only when all disqualifying/uncertain states are explicitly absent. Unknown flags do not imply disagreement. |
| `phone_exact_match` | `phone_match=true` | Exact equality after phone normalization. Numeric 0/1 and booleans are accepted. |
| `phone_last_7_match=1` while exact is `0` and phone is present | `phone_suffix_match=true` | A distinct uncertainty reason; it is never described as a full phone match and requires review. |
| Phone exact and suffix both `0`, phone missing `0` | `phone_conflict=true` | Only derives with complete, present phone evidence. |
| `address_missing_either` | `address_missing=true` | Explicit missingness only. |
| `insurance_full_exact_match=1` | `insurance_full_match=true` | Exact full identifiers only. |
| `insurance_exact_visible_match=1`, partial either `1`, full exact `0` | `insurance_partial_match=true` | Partial evidence is labeled separately and requires review. |

The adapter does not create twin, family, name-conflict, or aggregate
conflicting-identifier evidence. Evaluation labels and relationship metadata
are never read by the API adapter.
