# Batch 13 review: E0061–E0065

A read-only Claude Opus 5.5 reviewer at xhigh effort audited E0061–E0065 at `295d7bd6931757ab891abe53da426cb8feedf159`, which equals `origin/autoencoder-audit-fixes`. The working tree was clean except for the untracked `analysis/`, which it did not touch. It wrote no repository or archive files and ran no state-changing Git commands. Its recomputation scripts and intermediate arrays were kept only in the session scratchpad. It read no pilot test payloads, test metrics or confirmation data. It opened nothing under `data/audit-01` and used no A0001 number to assess any record. Every number below was recomputed from the sealed archives with `.venv/bin/python`.

The coordinator spot-checked the review's new claims before publishing: E0059's EMA development-NLL minima (31.327 at look 2,867 and 31.600 at look 2,873), the E0065 resumable end-state digests and its look-1,440 raw hashes (`c33870dd…`, `94cb3716…`), and train-extra-03's recorded manifest (E0039's result).

## Verdict per record

| Record | Verdict | Primary, recomputed | Count |
| --- | --- | --- | ---: |
| E0061 | **Cleared with text corrections.** A valid non-improvement that correctly entered Q | +0.001581 [−0.001520, 0.004769], +0.002467 / +0.000695 | 3 |
| E0062 | **Cleared with text corrections.** A valid non-improvement that correctly entered Q | +0.001645 [−0.001032, 0.004450], +0.001773 / +0.001517 | 4 |
| E0063 | **Cleared with text corrections.** A valid non-improvement that correctly entered Q. The clip value came only from E0058's training traces | +0.001556 [−0.001408, 0.004561], +0.001070 / +0.002041 | 5 |
| E0064 | **Cleared with text corrections.** A valid non-improvement, correctly left out of Q | −0.002479 [−0.006633, 0.001625], −0.004376 / −0.000582 | 6 |
| E0065 | **Cleared with text corrections.** A valid non-improvement. The closing rule was applied as registered. A failed smoke directory was deleted against the plan; the run's validity is unaffected | +0.003558 [0.000281, 0.006812], +0.004385 / +0.002731 | 7 |

- **Incumbent.** E0058 EMA is unchanged at 0.9503455 (seed 7 look 1439, cutoff 0.52, `512b18fc…`; seed 17 look 1376, cutoff 0.58, `2d8ff0ef…`). The count is 7. No rerun is needed. The next step needs only batch 14 registered before E0066's plan.
- **Leakage: none found.**
  - All five runners load only the train and validation folds through `baseline.read_pilot`. Test IDs are used only for the disjointness assertion.
  - No runner references `audit-01` or A0001.
  - Every `deviations.json` records `pilot_test_payloads_or_scores_read: false`, `confirmation_work: false` and `new_data_generated: false`.
  - Development data enters only through the per-look NLL, which selects the look, and the cutoff calibration. Every earliest EMA and raw NLL minimum is unique.
  - The training-subset NLL is never used for selection.
- **E0063's clip value.** It came from E0058's training traces alone. The recomputed percentiles match the plan exactly: the 99th is 867.8 / 875.2, the 99.9th 1,294.1 / 1,292.2, and 1,162 / 1,109 updates exceed 1,000.
- **E0065's factor set.** No development information entered it beyond the registered Q rule. No factor was added or dropped, and E0064's descriptive "rate curve" was not used.
- **Registration and provenance.**
  - The batch-13 rules were committed at `477df50` (12:19:49Z, 5 December), before E0061's plan (`ed313ca`, 12:20:36Z) and before E0061's first archive write (smoke clock 12:29:25Z).
  - Each later plan was committed after the previous record's last archive write and 5–9 minutes before its own smoke start. The records ran strictly one after another.
  - Each plan's SHA-256 equals the sealed `plan_sha256` and the digest in every launch record. Base, launch and plan commits coincide.
  - The source digests in all 20 real launch records equal the committed `run_experiment.py`, `launch.py`, `seal.py`, `verify_seal.py` and `analysis_extra.py`.
- **E0065's closing rule.** Q = {E0061, E0062, E0063}: each had a positive mean and both seeds positive, and E0064 was negative. With |Q| = 3 the rule applies all three on the incumbent recipe at 276,480 updates. Start identity against E0058 was gated bitwise, with the 25 shared tensors, the update-1 pre-clip gradients and the first 192 batches. As registered, there is no archive prefix gate.

## Recomputations

All five primaries, raw secondaries, seed deltas and graph counts reproduce exactly. In every record, this record's replayed E0058 EMA grid is byte-identical to E0058's archived grid.

| Record | Selected looks / cutoffs (7; 17) | Bootstrap SE | Graphs favouring (seed mean) | Raw − E0058 raw |
| --- | --- | ---: | ---: | --- |
| E0061 | 1433 / 0.65; 1435 / 0.61 | 0.001596 | 34 | +0.001388 [−0.001826, 0.004657] |
| E0062 | 1417 / 0.60; 1341 / 0.58 | 0.001406 | 32 | +0.000986 [−0.002130, 0.004287] |
| E0063 | 1407 / 0.65; 1438 / 0.59 | 0.001533 | 36 | +0.000612 [−0.002506, 0.003861] |
| E0064 | 1385 / 0.60; 1397 / 0.65 | 0.002112 | 28 | −0.003799 [−0.007997, 0.000326] |
| E0065 | 1365 / 0.61; 1436 / 0.60 | 0.001663 | 38 | +0.003019 [−0.000773, 0.006798] |

- **Cross-fits.** All four E0065 conventions reproduce: split-half re-calibrated +0.002951 [−0.000254, 0.006322]; split-half locked +0.001816 [−0.001397, 0.005086]; leave-one-out re-calibrated +0.004142 [0.000987, 0.007309]; leave-one-out locked +0.003384 [0.000179, 0.006632]. E0063's two split-half values (+0.001301 / +0.000166) and E0061's two leave-one-out values (+0.001822 / +0.001063) also reproduce.
- **E0065 descriptive contrasts.**

  | Contrast | Mean [95% interval] | Seeds 7 / 17 | Note |
  | --- | --- | --- | --- |
  | Additivity | −0.001224 [−0.007194, 0.004644] | −0.000926 / −0.001521 | SE 0.003034 |
  | E0065 − E0061 | +0.001977 [−0.000788, 0.004670] | +0.001918 / +0.002036 | |
  | E0065 − E0062 | +0.001913 [−0.000885, 0.004838] | +0.002611 / +0.001215 | |
  | E0065 − E0063 | +0.002003 [−0.001494, 0.005493] | +0.003314 / +0.000691 | |
  | E0065 − E0059 EMA (new) | +0.000462 [−0.002551, 0.003460] | +0.001515 / −0.000592 | E0065 used 0.71× E0059's compute per seed |

- **E0065 fragility.** Jackknife range [0.002918, 0.004013]. Leaving out the 1, 2, 3 and 5 most favourable graphs gives +0.002918, +0.002418, +0.001979 and +0.001218. The per-graph median delta is +0.002401. For E0062 the median is −0.000674, so its positive mean comes from a minority of graphs.
- **Manifests.** All five digests match the records. All 1,625 listed files (1,359,700,965 bytes) re-hash cleanly, and no file is unlisted.
- **E0065's deleted smoke directory.** The plan was committed at 02:34:45Z; the surviving smoke run clock starts at 02:43:54Z; the real preflight started at 02:56:32Z with the committed runner `fbc39c54…`, which the passing smoke run had also used. The deleted launch failed at model installation, because `install_glob2` returned `None`, before any fitting. It held no evidence. **It does not affect validity.**
- **Dependence between contrasts (new).**
  - Every batch-13 contrast uses E0058's locked states. Per-graph deltas correlate between records at r = 0.38–0.64. A shared control with comparable state noise predicts about 0.5.
  - Within a record, the seed-7 and seed-17 per-graph deltas barely correlate (0.05–0.13; E0064 0.30). Per-graph deltas are therefore mostly state noise, not reproducible per-graph effects.
  - Seed-to-seed differences of the means lie within sampling error (RMS z = 0.59), so the graph bootstrap shows no sign of missing state-level variance.
- **Cutoffs.** E0058 seed 7's F1-versus-cutoff profile is flat to within 0.0008 over 0.52–0.66. Every candidate's seed-7 cutoff landed at 0.60–0.65, against its 0.52. The fixed-cutoff curves at 0.54 / 0.64 sit 0.0003–0.0020 below each selected state's calibrated peak; E0065 seed 7 is the largest at 0.0020.

## Findings (none blocking)

1. **Medium. E0065's NLL superlative is false.** E0065's result said its EMA minima, 32.28 and 31.97, "are the lowest of any record", and the ledger row said "lowest development NLL of any record". E0061 seed 7 reached 31.887 at 276,480 updates; E0059 reached 31.327 and 31.600 at 552,960 updates.
2. **Medium. "Roughly additive" is not supported.** The additivity contrast is −0.0012 [−0.0072, +0.0046]; its interval runs from a combination worth about one factor to super-additivity, and the point estimate is 74% of the sum. The additive prediction carries the shared control's noise three times and the combination once (net coefficient +2, SE 0.0030). E0061–E0063 entering Q are not three independent confirmations: about half of each contrast's variance is the same E0058 draw.
3. **Medium. The E0064 rate conclusions overreach.** "The rate lever is exhausted upward" and "0.002 is at or past the useful end": only a factor-of-two grid was tested; the optimum may lie between 0.002 and 0.004, and schedules are untested. "Under-fits late, it does not over-fit": seed 17's EMA training-subset NLL is level with E0058's (+0.29) while its development NLL is 1.43 nats worse, its subset-to-development gap doubling (1.13 to 2.27 nats); only seed 7 fits that reading. "By looks 660–720 it was level": it was −1.36 nats on seed 7 and +0.39 on seed 17.
4. **Low. Error-mix and gap readings compare different cutoffs.** E0063, E0064, E0065 and E0061 read the error taxonomy and the free versus true-prefix gap at each state's own selected cutoff. Every candidate's seed-7 cutoff (0.60–0.65) sits above E0058's 0.52, on a flat profile; a higher cutoff mechanically produces exactly these error shifts. E0062 and E0064 had higher cutoffs but no gap change, so the cutoff is not the whole story, but the readings are not attributable to the factors without a common-cutoff diagnostic.
5. **Low. Capacity and NLL wording.** The E0061 ledger row's "lowered NLL by about 1.5 nats" is the training-subset NLL; development NLL fell 1.5 nats on seed 7 and rose 0.1 on seed 17. E0062's "unlike E0061's second branch, this block does not buy fit": on development NLL the two moved alike; they differ only on the training side. "Carry load", "every component is used" and "share the work" read zero-ablations of jointly trained parts, which measure co-adaptation, not contribution. "The global path is not clearly capacity-limited" tests capacity on the same 21 inputs, not global information.
6. **Low. E0063 wording.** "Not a material handicap": the interval allows +0.0046. "Almost all in the first looks and the last block (13 and 19…)": 92% and 85% fall in the first 100 looks; the last block is not special (looks 720–1,320 had 39 and 72). "About 54 times larger": the factors were 54 and 39.
7. **Low. Process: the E0065 smoke deletion.** It breached the "preserve every failed launch directory" rule. It was disclosed in `repair-log.json` and `deviations.json` and has no effect on evidence. It is the fourth worker-initiated departure from a plan rule in two batches.
8. **Low. Coordinator plan errors, no effect on any decision.** E0061's plan asked for curves at "E0058's EMA cutoffs (0.52 and 0.58)"; E0058's sealed `free_f1_curve.json` records `cutoff_source` as E0055's EMA cutoffs, 0.54 / 0.64. A sealed-key check would have caught this; the worker recorded both sets, giving the same slopes to the reported precision. The batch-13 proposal's "27 tensors" for E0061 (actually 28) was corrected in the plan. E0062–E0065 call 0.54 / 0.64 "E0058's curve cutoffs"; they are E0055's cutoffs, used in E0058's curve.
9. **Info. Time projections.** Pre-fit projections were 14–16% low in all five records (E0065 projected 12,664 s and took 14,757 s). Fresh 552,960-update fits of E0065's recipe would take about 29,500 s, still inside 42,600 s.
10. **Info. Slope comparisons.** Fixed-cutoff slope comparisons mix learning with cutoff drift. "Flattened" (E0061) holds only for seed 17; seed 7's slope equals E0058's (+0.0006).
11. **Info. Stale comment.** E0065's `adam_factory_ctl` comment says "E0055 rebuilt in memory (rate 0.001)". `LR_CTL` is 0.002, a gate asserts 0.002, and the E0058 rebuild reproduces the archived look-1 hash. Harmless.
12. **Info. Compute.** E0065 matched E0059's budget-doubling gain (+0.0005, unresolved) at 0.71× its compute per seed.

## Required text corrections

All were applied by the coordinator when publishing this review.

- **E0061.** The fit bullet separates training from development NLL; the gap reading notes the higher cutoffs; the ablation sentence reads as co-adaptation; deviation 1 names E0055's cutoffs as the curve's `cutoff_source`.
- **E0062.** The ablation bullet reads as co-adaptation over the same 21 inputs; the fit comparison with E0061 is on development NLL; the capacity conclusion is limited to fixed global inputs.
- **E0063.** Clip-active timing, the 54 and 39 gradient factors, the cutoff caveat on the error mix, and the "handicap" conclusion bounded by the interval.
- **E0064.** The 660–720 block per seed, the seed-17 train–development gap, "graphs split" for seed 17, and the rate conclusion limited to "a constant 0.004 is too high".
- **E0065.** The additivity reading with its interval and the shared-control caveat; the NLL superlative removed; the train–development comparison; the cutoff caveat on the error mix; ablations as co-adaptation; the cross-fit summary; the deletion window in deviation 1.
- **README.** Rows E0061, E0062, E0064 and E0065; review column for E0061–E0065; program state.

## Recommendations (standing additions for batch 14)

- Compute the error taxonomy and the free versus true-prefix gap at the selected cutoffs, and also at a common cutoff (the control's cutoffs).
- The coordinator checks every superlative ("lowest", "first", "every") against the ledger and the sealed references before publishing.
- Report interactions with their intervals and call them resolved or unresolved, not "roughly additive".
- Workers never delete anything under an attempt directory; failed smoke directories are renamed. The coordinator compares the smoke clock start with the plan commit time.
- Every record saves resumable states at 75% and 87.5% of its budget as well as at the end.
- Scale the pre-fit projection by 1.2 in the deadline gate.

## Batch 14: ranked follow-ups and closing rule

Register these before E0066's plan. Shared cost basis: E0065's recipe ran at 0.0534 s per update per seed, against 0.0376 for E0058's, with seeds in parallel. The cap is 12 hours, with a 42,600 s run-stage deadline.

**On the question asked.** E0065's recipe at 552,960 updates is a better use of the budget than a decaying-rate schedule.
- **For E0065 at 552,960 updates.** E0065 alone gave +0.0036 and E0059's budget doubling alone gave +0.0031. E0065 ≈ E0059 (+0.0005), so the two together are untested and additively predict +0.0067. Every measured capacity × budget interaction has been positive: E0044 +0.0036 and E0048 +0.0037 (unresolved), E0057 +0.0077 (resolved). With SE about 0.00165, the chance of qualifying is about 0.85 at a true +0.0067 and 0.5 at +0.005. A resume costs about 4.3 h.
- **Against a decaying schedule.** Schedules have been null or negative under EMA: E0026 −0.0022 against constant, E0035 +0.0016 unresolved, E0043 −0.0002. E0064's early lead had gone by looks 660–720 on seed 17. The expected effect is −0.001 to +0.003, with under 10% chance of qualifying.

1. **E0066: E0065's recipe at 552,960 updates, resumed from its sealed end state.** Load `E0065/attempt-01/{7,17}/fit/resumable_end_state.pt` (SHA-256 `7fc51535b5bc719c9be714e34e8ef45045f6a49f43cd9640f113d4b9488f623e` and `bcd91b7fbcd005622a82b3ef8ee92c1032919cd56e89632c30acd916004b1886`); restore raw, EMA (pending flag and count), Adam, the stream generator, the permutation and position, the next batch and the global RNG; run updates 276,481–552,960, duals on even passes, looks 1,441–2,880. Gates: (a) the loaded raw state equals E0065's look-1440 hashes `c33870dd…` and `94cb3716…`; (b) resume equality from the loaded state; (c) the batch and orientation trace for updates 276,481–552,960 equals E0059's archived trace for the same updates; (d) looks 0–1,440 are E0065's archived curves, referenced by digest, and the truncation arm reproduces E0065's selections, cutoffs and grids bitwise; (e) post-fit, 552,960 steps per tensor at a constant 0.002 with clip 1,000. Select at the earliest EMA NLL minimum over 2,881 looks; promotion is judged against E0058 EMA. Descriptive: E0066 − E0059, E0066 − E0065, and the 2×2 interaction E0066 − E0065 − E0059 + E0058. Expected +0.004 to +0.009. About 4.3 h. Artifacts about 0.5 GB.
2. **E0067: second-half pool of 12,288 graphs, a branch from E0065's end state.** Updates 276,481–552,960 draw from the 6,144 pool plus train-extra-03, which already exists, with a registered fresh per-seed permutation stream. E0065's training-subset gains are about twice its development gains; at 552,960 updates each pool graph would be presented 2,880 times; E0054's null was at 138,240 updates, where data was not binding. The matched reference is E0066. Expected 0 to +0.003 over E0066. About 4.3 h.
3. **E0068: second-half rate 0.001, a branch from E0065's end state.** At update 276,481 the step ratio to E0066 is 0.5 and the batch stream is identical to E0066's. The cheapest test of a lower late rate. Expected −0.002 to +0.002 against E0066 (null precedents E0014 and E0043). About 4.3 h.
4. **E0069: rate warm start, 0.004 for updates 1–69,120 and then 0.002, on the incumbent recipe.** 2.9 h on E0058's recipe; on E0066's recipe it needs a fresh 552,960-update run, about 9.5 h. Expected −0.001 to +0.003. Lowest priority. If E0066's 2×2 interaction resolves above +0.003, a third pair-scorer branch at 552,960 updates (about 9.5 h, fresh) may replace it.
5. **E0070: closing rule.**
   - **Q14.** The factors among E0067–E0069 that were not promoted and whose paired contrast against their matched reference had a positive mean with both seeds positive. The matched reference is E0066 for the branches and the incumbent for E0069. Promotion is always judged against the incumbent EMA.
   - **If |Q14| ≥ 2.** Apply Q14 together on the incumbent recipe: one second-half branch from E0065's end state if every factor acts only after update 276,480; otherwise a fresh run at the incumbent's budget. Gate start identity or end-state identity.
   - **If |Q14| ≤ 1.** Run a linear cool-down on the incumbent: a constant rate, then linear decay to zero over the last 69,120 updates. If the incumbent is E0066, branch from its saved state at 483,840 (about 1 h); if it is E0058, run fresh with looks 0–1,080 equal to E0058's bitwise (about 2.9 h). Declare in advance that the incumbent's tail selections cannot be reproduced.
   - **Conditional branch.** If E0066 is not promoted and its mean is below +0.0035 (more than about 1 SE short), replace E0067 and E0068 with E0069 and the cool-down, both on E0058's recipe, and put the stop question below to the user.

## Items for the user

1. **The margin rule makes stacked small gains nearly impossible to promote.** No change is proposed mid-run. With bootstrap SE 0.0014–0.0021, the chance of qualifying is 3% at a true +0.002, 18% at +0.0035, 50% at +0.005 and 82% at +0.0065. Sub-margin factors are only promoted through one combination per batch; three factors of about +0.0016 each gave +0.0036. With 8 records left, the realistic routes are a capacity × budget interaction (E0066) or a large new lever. The rule's conservatism is defensible: A0001 showed E0048 and E0051 losing about 0.005 on fresh graphs. A future campaign could use a larger development cohort (256 graphs, SE about 0.0008) with a margin matched to that power.
2. **Early stop.** If E0066 fails clearly, the remaining records have low odds of promotion. You may prefer to stop and run C0002 then rather than spend about 30 more hours to reach 15.
3. **C0002 comparators.** Besides batch 12's suggestion of E0055 EMA, consider freezing E0065 EMA and E0059 EMA as descriptive comparators. They would show whether post-E0058 development gains hold on fresh graphs. They are never used for selection, and the locked final candidate stays the rule's incumbent.

**Not recommended now:** a third global block or a third branch at 276,480 updates; a constant rate of 0.003; further EMA variants (E0060); exposure-bias training (the gap is 0.0058, below 0.01); quadrupling E0058's budget; single-factor 552,960-update extensions of E0061–E0063 (E0066 covers them jointly); the latent-bottleneck track, which the user deferred.
