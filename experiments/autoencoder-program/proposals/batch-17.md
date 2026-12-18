# Batch 17 (contingent), registered after the batch-16 review

Registered from the [batch-16 review](../reviews/batch-16.md) before any further plan. Incumbent: E0073 EMA (0.9620315; seed 7 look 4,312 cutoff 0.62 `49ad3382…`, seed 17 look 4,288 cutoff 0.60 `1ff96745…`). Raw secondary: E0073 raw (0.9610461). Count: 7 after E0080. Nothing runs until the user answers item 1 below.

## Recommendation: stop and run C0002

The review recommends stopping now. Each 276,480-update step of the incumbent lineage returned about 0.4 of the previous one (+0.002818, +0.001087, +0.000468), putting its limit near +0.0019 over E0073; every batch-16 factor (rate 0.00025, tail averaging, the 24,576 pool) was null in matched contrasts; and a further record would need a true gain above about +0.004 for a 10% chance of clearing the 0.005 margin. If the user agrees, the coordinator freezes C0002 with **E0073 EMA as the final candidate** and B0000 as the initial reference, completes and audits the draft runner as the withdrawal note describes, and runs C0002 once after the user's go-ahead. No C0002 outcome can replace E0073 as the final candidate.

## If the user continues instead

Each record is judged against E0073 EMA under the unchanged margin rule, with E0080 EMA as matched reference (same start state, stream and budget). Batch 16's standing additions carry over.

1. **E0081, exposure-bias fine-tuning.** Resume E0076's end state for 276,480 updates at Adam 0.0005 on its continued stream, with a declared generated-prefix mixture (scheduled sampling of the decoder's own prefix on a fixed fraction of batches, fraction fixed in the plan). Target: the free versus true-prefix gap (about 0.005 at E0080).
2. **E0082, function-preserving capacity step.** Widen the first pair-scorer branch from 32 to 64 hidden units with zero-initialised new output weights at E0076's end state, then run the same segment and stream. Motivation: E0057's branch × budget interaction (+0.0077).
3. **Closing rule (replaces the 15-count stop).** If neither E0081 nor E0082 is promoted, the batch-17 review runs and the program stops and runs C0002, whatever the count. If exactly one has a matched contrast (against E0080) positive with both seeds positive, E0083 resumes that record's end state for one further segment on its stream, judged against E0073 with that record as matched reference. If both qualify, E0083 combines them from E0076's end state with E0080 as matched reference.

Not recommended: further budget on the rate-0.0005 lineage, rates below 0.0005 or schedule variants, weight or EMA averaging, pools beyond 12,288, the 6,144 lineage, beam decoding, a same-host rerun of E0071. Unfreezing the decoder and the latent-bottleneck track lie outside the ordinary track and should not precede C0002.

## Open items for the user (from the review)

1. **Stop now and freeze C0002, or continue (blocking).** Recommended: stop. Alternatives: the contingent batch above (about 2–3 days) or continuing to the 15-count stop (eight more records, about 8–10 days, expected promotions near zero).
2. **C0002 comparators (blocking for the freeze; descriptive only, frozen before the draw).** Recommended: E0066 EMA and E0058 EMA; new, optional but recommended: E0080 EMA (the incumbent lineage's closing state); optional: E0071 EMA and E0055 EMA. Not recommended: E0072, E0074–E0079.
3. **The 0.005 margin (not blocking).** Keep it.
4. **C0002 overlap check (blocking for the freeze).** By ordered-cover and dual fingerprint against all 512 pilot graphs, train-extra-01 to -05 (`b4598dd4…`, `4a63f7e4…`, `0c1b6da9…`, `fcd3e730…`, `8bc58cec…`) and the 256 A0001 graphs; freeze host and environment (Intel i7-8700B, torch 2.2.2, `.venv-intel`) in the manifest.
5. **Which role instructions govern (not blocking).** `AGENTS.md` says Opus 5.5 / Sonnet 5.5 at `high`; `AGENTS_claude.md`, `guidelines_claude.md` and `CYCLE.md` say `medium` / `low`. Which applies to the C0002 worker and any further records?
