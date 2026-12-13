# Batch 16 (E0076–E0080), registered after the batch-15 review

Registered before E0076's plan, from the [batch-15 review](../reviews/batch-15.md). Incumbent: E0073 EMA (0.9620315; seed 7 look 4,312 cutoff 0.62 `49ad3382…`, seed 17 look 4,288 cutoff 0.60 `1ff96745…`). Raw secondary: E0073 raw (0.9610461; seed 7 look 4,208 cutoff 0.57 `46101785…`, seed 17 look 4,124 cutoff 0.54 `871f9133…`). Native host grids: `E0073/attempt-02/{7,17}/{ema,raw}/grid_f1_per_graph_99_thresholds.npy`. Count: 2 after E0075.

**Common basis.** Promotion is always judged against the incumbent's EMA states, with the incumbent's raw states as the registered raw secondary. Records re-base on any promotion. The recipe is E0065's (31 tensors, clip 1,000) on the 12,288-graph pool. The margin rule is unchanged: promote only if the primary EMA gain is ≥ 0.005, both seeds are positive and the bootstrap lower bound is > 0. The margin applies to the candidate state against the incumbent.

**Cost basis.** Intel host, 0.235–0.28 s per update per process, seeds in parallel. A 276,480-update segment takes 18–22 h, about 93,000 s at ×1.2, against the run-stage deadline of 258,600 s (batch 15 amendment 2; cap 72 hours). Artifact cap 1 GiB. Memory safeguard per CYCLE.md (projection above 48 GiB fails preflight; 56 GiB terminates and seals).

**Standing additions** (batches 14 and 15's, plus the batch-15 review's):
- all earlier standing additions remain in force, including "gates are not relaxed";
- **same-host references only:** every matched reference is a same-host record. Arm64 records (E0071 and earlier) enter only as frozen states scored on this host. A contrast that crosses hosts is labelled as such and is never phrased as a multiple of H0001's noise estimate;
- **same-host loaded-state equality is a gate:** when a resume starts at a look boundary on this host, the loaded state's EMA and raw development NLL must equal the predecessor's curve values bitwise, under a gating key;
- **inherited gates are listed by name in the plan:** the resumed form of the optimizer gate and the full-pool, cache-prefix and frozen-tensor gates, each stated as kept, adapted or dropped. A worker that finds an inherited gate inapplicable stops with `preflight_failed`. Hard-coded `True` entries are moved out of gate dictionaries into notes;
- **repair scripts are archived before they run:** a repair or resume script's bytes are copied into the attempt directory before it runs; any later edit gets a new file name and its own `repair-log.json` entry;
- **archive states densely:** from E0076 on, archive the EMA and raw states every 12 looks of the segment (about 100 kB each, about 50 MB per record);
- **fragility reporting:** the fragility block reports the per-graph median delta, and a narrow promotion's ledger row names the smallest k whose removal of the most favourable graphs drops it below the margin;
- **raw-arm rule:** a raw selection in a predecessor's looks is that predecessor's archived raw selection and is a valid raw comparator.

## Order

Where the lineage stands: saturation of the incumbent lineage is not established, but it is slowing. E0073's EMA NLL still falls at −0.33 and −0.31 nats per 100,000 updates, with minima 8 and 32 looks before the end; its fixed-cutoff F1 slopes extrapolate to +0.0006 to +0.0019 per 276,480 updates. The schedule lever is spent (E0072 +0.0011, E0075 −0.0004) and the 6,144 pool lost (E0074). Batch 16 is a low-yield batch of about four days.

1. **E0076 — the incumbent lineage continued at 0.0005:** E0073's end state (`E0073/attempt-02/{7,17}/fit/resumable_end_state.pt`, `0c2138d1…`, `fef16ae3…`; full digests in E0073's manifest) resumed for updates 829,441–1,105,920.
   - Gates: raw hash equals E0073's `raw_state_sha256_by_look[1439]` (seed 7 `6cff5157c8bbaf53…`, seed 17 `64c2007fe79afcdf…`); **gating:** the look-4,320 NLLs equal E0073's curve bitwise (seed 7 EMA 26.37264060974121, raw 28.15408706665039; seed 17 EMA 26.108692169189453, raw 27.965150833129883); Adam has 829,440 steps with lr 0.0005 asserted, not set; global RNG, stream generator, permutation, position and pass counter restored, and the stream equals an independent regeneration (stream passes 1,441–2,160 of `randperm(12288)` from `manual_seed(20261215 + seed)`, global passes 2,881–3,600, duals on even global passes); resume equality with the global RNG gated; the truncation arm over looks 0–4,320 reproduces E0073's EMA and raw selections, and its re-scores of E0073's archived selected states equal E0073's sealed grids bitwise; the control replay equals E0073's grids.
   - Run: looks 4,321–5,760. Select over 5,761 looks (E0070's 0–2,880, E0073's 2,881–4,320 and its own). Declared in advance: a minimum in looks 0–4,320 is E0073's own state, makes E0076 − E0073 identically zero and counts as a valid non-improvement.
   - Archive: EMA and raw states every 12 looks; resumable states at 898,560, 967,680, 1,036,800 and 1,105,920. Exposure: original pool graphs reach 3,600 presentations, train-extra-03 graphs 2,160.
   - Comparisons: promotion against E0073 EMA. Matched reference E0073 (same host, identical lineage through look 4,320); E0076 − E0073 is the budget step at 0.0005.
   - Expected +0.0005 to +0.002; qualifying chance below 0.02 (mainly the saturation test). About 22 h.
   - **Saturation trigger (registered).** If E0076 − E0073 is not positive with both seeds positive, the coordinator sets `WAITING_FOR_USER` with the stop question (the review recommends C0002) before E0077.
2. **E0077 — the same segment at 0.00025:** E0073's end state on the identical stream; set the rate once after asserting the loaded 0.0005.
   - Gates: as E0076's, plus E0073's rate-ratio gate with 0.00025 against 0.0005 (Adam moments bitwise, and |Δ₀.₀₀₀₂₅ − 0.5 Δ₀.₀₀₀₅| ≤ 10⁻⁵ |Δ₀.₀₀₀₅| + ulp₃₂(p₀) element-wise).
   - Matched reference E0076 (same host, state, stream and budget; only the rate differs). Archive as E0076.
   - Expected −0.0005 to +0.001 over E0076. About 22 h.
3. **E0078 — tail weight average (scoring only).** Declared in advance: the uniform float64 average, cast to float32, of the 30 EMA parameter states archived every 12 looks over the last 360 looks (69,120 updates) of B16, where B16 is E0077's lineage if E0077 − E0076 is positive with both seeds positive, otherwise E0076's. Cutoff calibrated on 0.01–0.99.
   - Gates: every snapshot matches its manifest entry; averaging a single state reproduces it bitwise; the frozen decoder is unchanged.
   - Matched reference B16's selected EMA state; promotion against the incumbent. Expected 0 to +0.001. Minutes.
4. **E0079 — conditional on E0077.**
   - If E0077 − E0076 is positive with both seeds positive: batch 64 at 0.0005 for 138,240 updates from E0073's end state, each batch a merged consecutive pair of E0076's batches (identical presentations and order). Matched reference E0076.
   - Otherwise: a 24,576-graph pool adding train-extra-04 and train-extra-05 (12,288 new graphs at generator seeds 111,905–124,192), generated under the user's 2026-12-03 rules and checked for disjointness against the pilot, development and train-extra-01–03 fingerprints; 276,480 updates at 0.0005 from E0073's end state on a fresh stream from `manual_seed(20261216 + seed)`. Matched reference E0076; the contrast includes a stream redraw.
   - About 22 h, plus generation for the pool arm.
5. **E0080 — the closing rule, registered now.** Q16 is the set of factors among E0077–E0079 that were not promoted and whose matched contrast had a positive mean with both seeds positive: rate 0.00025, the tail average, and batch 64 or the 24,576 pool.
   - Base B: the incumbent if any of E0076–E0079 was promoted; otherwise, among E0077 and E0079 whose factor is in Q16, the lineage with the larger matched contrast; if neither, E0076's lineage. Any other segment factor in Q16 is applied from update 1,105,921.
   - Run: resume B's end state for updates 1,105,921–1,382,400 on B's continued stream at B's rate, with the remaining Q16 factors (batch 64 continues by pairing; the 24,576 pool continues its own stream). If the tail average is in Q16, the declared candidate is the tail average of E0080's last 360 looks; otherwise selection runs over 7,201 looks.
   - Gates: start-state digests and bitwise loaded-state NLLs, stream identity, and a truncation arm reproducing B's selections up to the branch point. Promotion against the incumbent.
   - Expected +0.001 to +0.004 over E0073, qualifying chance about 0.05–0.15. About 22 h.
   - If the saturation trigger fired and the user chose to continue anyway, E0077–E0080 run as written.

After E0080, the batch-16 review runs before any further experiment. If batch 16 promotes nothing, the count will be at least 7, and that review should recommend stopping and running C0002.

**Not recommended now:** exposure-bias training (free versus true-prefix gap 0.0052 at E0073); further schedule variants and warm restarts (including from E0075's cooled state); the 6,144 lineage; EMA decay variants; a third branch or global block; beam decoding; a same-host rerun of E0071; the latent-bottleneck track, which the user deferred.

## Open items for the user (from the review)

- **Early stop and C0002 now, or batch 16** (not blocking now; blocking if E0076 trips the saturation trigger). The review recommends running E0076 as the single remaining test of the incumbent lineage and stopping if it trips the trigger; stopping now is also well supported. Stopping freezes C0002 with E0073 EMA as the final candidate and B0000 as the initial reference.
- **C0002 comparators** (not blocking; descriptive only, frozen in the C0002 manifest before the draw): recommended E0066 EMA and E0058 EMA; optional E0071 EMA (0.9607507) and E0055 EMA; not recommended E0072, E0074 and E0075 EMA. C0002 must be checked against the pilot and train-extra-01–03 (and -04, -05 if generated), and the host and environment frozen in the manifest.
- **The 0.005 margin** (not blocking): the review recommends keeping it for this campaign.
