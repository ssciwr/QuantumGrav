# Batch 14 review: E0066–E0070

A read-only Claude Opus 5.5 reviewer at xhigh effort audited E0066–E0070 at `bf02ca26720d29935406cc6a8f5d4ecdc7f6f412`, which equals `origin/autoencoder-audit-fixes`. The working tree was clean except for the untracked `analysis/`, which it did not touch. It wrote nothing except this draft, ran no state-changing Git command, and kept its recomputation scripts and arrays in its session scratchpad. It read no pilot test payloads, test metrics or confirmation data, opened nothing under `data/audit-01`, and used no A0001 number to assess any record. Every number below was recomputed with `.venv/bin/python` from the sealed archives after each manifest had been re-verified file by file.

The coordinator spot-checked the review's new claims before publishing: E0066's sealed most-favourable leave-k-out values in `analysis-extra.json` (k = 1, 2, 3, 5: +0.005694, +0.005178, +0.004723, +0.003947), the E0068 EMA mean arithmetic ((0.9585363278 + 0.9597413559) / 2 = 0.95913884), and the resumable-state digests named for batch 15 in E0070's manifest (end state `6c76f5ea…`, `a506d69c…`; update 483,840 `55dd8567…`, `10001997…`) and E0068's (end state `321ed60b…`, `f228216f…`). All 27 text corrections below were applied as exact-once replacements.

## Verdict per record

| Record | Verdict | Primary, recomputed | Count |
| --- | --- | --- | ---: |
| E0066 | **Cleared with text corrections.** Promoted validly under the registered rule. It is more fragile than its record says: removing the three most favourable graphs leaves +0.004723, below the margin | +0.006246 [0.003155, 0.009466], +0.005567 / +0.006926 | 0 |
| E0067 | **Cleared with text corrections.** A valid non-improvement that correctly entered Q14 | +0.001032 [−0.000871, 0.002889], +0.001877 / +0.000188 | 1 |
| E0068 | **Cleared with text corrections.** A valid non-improvement that correctly entered Q14. The worker replaced an infeasible ratio tolerance with a physically correct one; it was disclosed but not pre-registered | +0.002547 [0.000700, 0.004398], +0.002827 / +0.002267 | 2 |
| E0069 | **Cleared with text corrections.** A valid non-improvement, correctly left out of Q14. The coordinator's acceptance after the worker relaxed a registered check is sound on the evidence; the procedure was not | +0.000175 [−0.002236, 0.002553], −0.000502 / +0.000852 | 3 |
| E0070 | **Cleared with text corrections.** A valid non-improvement. Batch 14's closing rule was applied as registered | +0.002622 [0.000888, 0.004400], +0.003390 / +0.001854 | 4 |

- **Incumbent.** E0066 EMA is unchanged at 0.9565918 (seed 7 look 2817, cutoff 0.61, `a14b38b6…`; seed 17 look 2837, cutoff 0.59, `d49f7eaa…`). Its raw secondary comparator is 0.9528416 (exactly 0.95284163). The count is **4** (E0067, E0068, E0069, E0070), confirmed. No rerun is needed. The next step needs only batch 15 registered before E0071's plan.
- **E0066's promotion stands.** The rule is a mean of at least 0.005, both seeds positive and a lower bound above zero; all three hold. The fragility block is descriptive and does not overturn it (finding 1).
- **Leakage: none found.**
  - All five runners read the pilot through `baseline.read_pilot`, which reads the byte ranges of the 384 training and 64 validation graphs only; the test IDs enter only the disjointness assertion.
  - No runner, pipeline or sealer references `audit-01`, A0001, C0002 or confirmation data. The `deviations.json` flags (`pilot_test_payloads_or_scores_read: false`, `confirmation_work: false`, `new_data_generated: false`) are constants written by the sealers; the evidence for them is the code path above.
  - Train-extra-03 (seeds 105761–111904) is disjoint from the development fingerprints and from the 6,144-graph pool (E0039's data checks); the stream constant 20261215 appears in no runner before E0067.
  - Development data enter only through the per-look NLL that selects the look, the cutoff calibration and the scored contrasts. Every earliest EMA and raw NLL minimum is unique. The training-subset NLLs are never used for selection.
  - Q14 used only the registered E0067–E0069 contrasts against their matched reference.
- **Registration and provenance.**
  - The batch-14 proposal was committed at `9bda849` (07:33:14Z, 6 December), the parent of E0066's plan commit `fe44a62`.
  - Each plan's SHA-256 equals the sealed `plan_sha256`, the launch-record snapshot and the file at HEAD. Base and launch commits coincide in every manifest.
  - Each first smoke run started after its plan commit: E0066 07:46:24Z (plan 07:33:14Z), E0067 06:53:11Z (06:44:25Z), E0068 14:17:12Z (14:09:14Z), E0069 20:22:31Z (20:09:26Z), E0070 07:15:03Z (07:09:18Z).
  - The records ran strictly one after another: each first smoke started after the previous record's last run-clock write (E0066 12:11:05Z, E0067 12:09:45Z, E0068 19:03:14Z, E0069 05:10:29Z).
  - The source snapshots in all 20 real launch records equal the committed `run_experiment.py`, `launch.py`, `seal.py`, `verify_seal.py`, `analysis_extra.py` and, from E0068, `pipeline.py` and `build_runner.py`. E0068's `check_digests.py` is not in its snapshots (it produced the sealed `manifest-digest-check.json`; E0069 and E0070 snapshot theirs).
- **The Q14 closing rule.** E0067 (+0.001032, seeds +0.001877 / +0.000188) and E0068 (+0.002547, +0.002827 / +0.002267) qualified; E0069 (seed 7 −0.000502) did not. With |Q14| = 2 and both factors acting only after update 276,480, the rule required one second-half branch from E0065's end state. E0070 loaded E0065's end state (raw hashes `c33870dd…` and `94cb3716…`, look-1,440 NLLs bitwise), ran all 276,480 updates at lr 0.001 (optimizer log), and its batch trace equals E0067's archived trace exactly (verified here). Start identity was gated as registered.

## Recomputations

All five primaries, raw secondaries, EMA − own raw contrasts, seed deltas, graph counts and threshold diagnostics reproduce exactly. In every record the replayed control grids (E0058 for E0066, E0066 for E0067–E0070) are byte-identical to the control's archived grids, and the truncation-arm grids of E0066, E0067, E0068 and E0070 are byte-identical to E0065's sealed grids.

| Record | Selected EMA looks / cutoffs (7; 17) | Bootstrap SE | Graphs favouring (graph-paired; seed 7; seed 17) | Raw − control raw | EMA − own raw |
| --- | --- | ---: | --- | --- | --- |
| E0066 | 2817 / 0.61; 2837 / 0.59 | 0.001599 | 42; 36–27; 41–23 | +0.006326 [0.002677, 0.010093] | +0.003750 [0.002073, 0.005460] |
| E0067 | 2795 / 0.58; 2566 / 0.64 | 0.000957 | 35; 40–23; 30–31 | +0.001162 [−0.001327, 0.003655] | +0.003620 [0.001860, 0.005439] |
| E0068 | 2777 / 0.65; 2842 / 0.63 | 0.000951 | 35; 35–28; 34–27 | +0.004309 [0.002112, 0.006459] | +0.001988 [0.000380, 0.003662] |
| E0069 | 2819 / 0.59; 2400 / 0.61 | 0.001214 | 35; 31–31; 39–25 | −0.000337 [−0.003521, 0.002905] | +0.004262 [0.002590, 0.005870] |
| E0070 | 2851 / 0.52; 2864 / 0.65 | 0.000890 | 39; 40–23; 33–29 | +0.003643 [0.001709, 0.005635] | +0.002729 [0.001352, 0.004105] |

- **Means.** E0066 raw is 0.95284163 and rounds to 0.9528416, not 0.9528417. E0068 EMA is (0.9585363278 + 0.9597413559) / 2 = 0.95913884, which rounds to 0.9591388, not 0.9591389. E0070 EMA is 0.95921371, 0.0000749 above E0068.
- **Selections.** For E0066, E0067, E0068 and E0070, looks 0–1,440 of the stitched curves equal E0065's sealed EMA curve, raw curve and raw-state hashes exactly, and the earliest minima over all 2,881 looks are the recorded looks. E0069's own curves give 2819 / 2400 (EMA) and 2820 / 2723 (raw), and over looks 0–1,440 1305 / 1435 (EMA) and 1014 / 1189 (raw). Every selected checkpoint digest in the five manifests equals its record's table.
- **Cross-fits.** All 40 split-half (`default_rng(20261204)`) and leave-one-out values reproduce, both conventions, for the primary and the raw secondary. Primary, control locked: E0066 +0.004735 / +0.004913; E0067 −0.000217 / +0.000474; E0068 +0.002135 / +0.002547; E0069 −0.000378 / −0.000223; E0070 +0.002283 / +0.002507 (split-half / leave-one-out).
- **Descriptive contrasts** (EMA, each record at its own selected looks and cutoffs, graph-paired, `default_rng(20261202)`):

  | Contrast | Mean [95% interval] | Seeds 7 / 17 | Called |
  | --- | --- | --- | --- |
  | E0066 − E0059 | +0.003150 [0.000317, 0.005882] | +0.002697 / +0.003603 | resolved |
  | E0066 − E0065 | +0.002688 [0.000301, 0.005069] | +0.001182 / +0.004194 | resolved |
  | E0066 − E0065 − E0059 + E0058 | −0.000408 [−0.003628, 0.002728] | −0.001688 / +0.000871 | unresolved |
  | E0067 − E0065 | +0.003721 [0.000962, 0.006516] | +0.003059 / +0.004383 | resolved |
  | E0068 − E0065 | +0.005235 [0.002862, 0.007668] | +0.004010 / +0.006461 | resolved |
  | E0070 − E0065 | +0.005310 [0.002742, 0.007845] | +0.004572 / +0.006049 | resolved |
  | E0070 − E0067 | +0.001589 [−0.000564, 0.003714] | +0.001513 / +0.001666 | unresolved |
  | E0070 − E0068 | +0.000075 [−0.001836, 0.001931] | +0.000562 / −0.000412 | unresolved |
  | E0070 − E0067 − E0068 + E0066 | −0.000958 [−0.003241, 0.001348] | −0.001314 / −0.000601 | unresolved |
  | E0068 − E0067 (new) | +0.001515 [−0.001079, 0.004117] | +0.000951 / +0.002078 | unresolved |
  | E0069 half budget EMA − E0065 EMA | +0.001155 [−0.001568, 0.003894] | −0.002995 / +0.005305 | unresolved |
  | E0069 half budget raw − E0065 raw | +0.000777 [−0.002103, 0.003630] | −0.004233 / +0.005787 | unresolved |
  | E0069 − E0065, full budget (new) | +0.002863 [−0.000205, 0.005839] | +0.000680 / +0.005047 | unresolved |
  | E0069 − E0064 | +0.008901 [0.005505, 0.012282] | +0.009441 / +0.008360 | resolved |

  E0059's seed-7 `ema` grid equals its `ema-score-retry-02` grid; seed 17 exists only in `ema-score-retry-02`.
- **E0066 fragility.** The jackknife range is [0.005694, 0.006882]. Removing the 1, 2, 3 and 5 most favourable graphs leaves +0.005694, +0.005178, **+0.004723** and **+0.003947**; removing the least favourable gives +0.006882, +0.007246, +0.007606 and +0.008191. The per-graph median delta is +0.005285. The per-seed intervals are [0.000942, 0.010275] and [0.002757, 0.011074]. The median-unbiased estimate conditional on clearing the margin is +0.005411 (SE 0.001599). All of these are in the sealed `analysis-extra.json`.
- **Common-cutoff primaries (new).** With both candidate and control at E0066's cutoffs (0.61, 0.59): E0067 +0.000767 [−0.000989, 0.002511], E0068 +0.001928 [0.000054, 0.003788], E0069 −0.000306 [−0.002720, 0.002103], E0070 +0.001748 [0.000094, 0.003427]. The candidates' F1-versus-cutoff profiles are flat to within 0.0009–0.0026 over 0.50–0.66, so E0070's far-apart cutoffs (0.52 and 0.65) are mostly noise. At E0066's cutoffs E0070 still has fewer errors than E0066: 1,187 missed (489 blocked, 698 never proposed), 652 spacelike and 65 comparable non-cover proposals, against 1,222 (492, 730), 691 and 70.
- **Streams (independent).** E0066's 276,480 batches equal E0059's updates 276,481–552,960, and E0065's equal E0059's first half. E0068's equal E0066's, E0070's equal E0067's, and E0069's equal E0059's over all 552,960 updates (so E0065's and E0066's halves). E0067's batches equal a fresh regeneration of 720 `randperm(12288)` passes from `manual_seed(20261215 + seed)`; every graph has exactly 720 second-half presentations. All orientation logs alternate original and dual from the first segment pass.
- **States and optimizers.** E0066, E0067, E0068 and E0070 loaded E0065's end-state files (`7fc51535…`, `bcd91b7f…`, listed in E0065's manifest), with raw hashes equal to E0065's look-1,440 hashes and raw and EMA NLL equal bitwise (35.98943 and 32.66819 on seed 7). The per-update optimizer logs show one Adam group of 31 tensors with zero decay: 0.002 on all 276,480 segment updates for E0066 and E0067; 0.001 for E0068 and E0070; 0.004 on updates 1–69,120 and 0.002 on 69,121–552,960 for E0069. All Adam step counts are 552,960. E0069's real-fit look-0 raw hash and look-0 NLLs equal E0065's.
- **Gradient norms** (pre-clip, per segment). Every value was finite. E0066: median 423 / 473, maximum 1,565 / 1,760, above 1,000 on 164 / 606 updates. E0067: 214 / 598 (maximum 1,602 / 1,904). E0068: median 460 / 517, 693 / 2,810 updates above 1,000 (1.02% on seed 17). E0070: 862 / 2,891 (0.31% / 1.05%). E0069's warm phase: 10 / 19 norms above 10⁴ (maxima 407,666 and 787,756) and 0.56% / 0.29% clipped; afterwards none above 10⁴.
- **NLL claims.** Every block median, minimum and gap quoted in the five results reproduces from the sealed summaries, including E0069's matched-look gaps (−6.40 / −3.48 nats at look 360, −3.37 / −3.58 at 720, +0.98 / −3.27 at 1,440, +0.88 / −0.03 at 2,880). The only arithmetic slip is the README's "1.7–2.8 nats" for E0068's raw development NLL: the differences are 2.74 and 1.71.
- **End-of-budget dynamics (new).** EMA development-NLL slopes over looks 2,640–2,880, in nats per 100,000 updates, and fixed-cutoff EMA F1 slopes over the same looks, per 10,000 updates:

  | Record | NLL slope (7 / 17) | EMA-NLL minimum, looks before the end | F1 slope, seed 7 (0.54 / 0.52) | F1 slope, seed 17 (0.64 / 0.58) |
  | --- | --- | --- | --- | --- |
  | E0059 (0.002, E0058's recipe) | −0.64 / −0.42 | 13 / 7 | +0.00014 (0.52) | −0.00001 (0.58) |
  | E0066 (0.002) | −0.06 / −0.52 | 63 / 43 | −0.00006 / −0.00006 | +0.00007 / −0.00008 |
  | E0067 (0.002, 12,288 graphs) | −0.90 / +0.29 | 85 / 314 | +0.00023 / +0.00018 | +0.00001 / −0.00010 |
  | E0068 (0.001) | −0.46 / −0.78 | 103 / 38 | +0.00007 / +0.00012 | +0.00004 / −0.00001 |
  | E0069 (warm start) | −0.79 / −0.17 | 61 / 480 | +0.00015 / +0.00011 | −0.00005 / +0.00000 |
  | E0070 (0.001, 12,288 graphs) | −0.73 / −0.69 | 29 / 16 | +0.00019 / +0.00020 | +0.00009 / −0.00001 |

  E0070 is the only record whose EMA NLL is still falling on both seeds at the end and whose minima lie in the last 30 looks. Its last-block EMA development NLL (28.13, 27.79) is the lowest of E0066–E0070 on both seeds (E0069: 31.58, 28.51).
- **Dependence and noise (new).** Seed-to-seed differences of the primary means lie within sampling error (z = −0.43, +0.89, +0.28, −0.54, +0.83; RMS 0.64), so the graph bootstrap again shows no sign of missing state-level variance. Within a record the seed-7 and seed-17 per-graph deltas are uncorrelated (−0.10 to +0.04). Across E0067–E0070, which share E0065's first half and E0066 as control, the graph-paired deltas correlate at 0.04 (E0067, E0068) to 0.44 (E0068, E0070). The per-graph median deltas are +0.001435, +0.001825, +0.001474 and +0.001506: E0069's positive median against a near-zero mean shows that a few graphs drive its mean.
- **Training-subset levels (new).** In E0067 at look 1,441, after at most one presentation of the new rows, the EMA NLL of the first 64 train-extra-03 rows was 27.13 and 27.71. Development was 32.77 and 32.53, and the first 64 pilot training rows (1,440 presentations) 28.49 and 29.78. E0070 shows the same pattern (26.32 / 27.33 against 32.37 / 32.07). Those 64 new graphs average 178.1 cover links against the development graphs' 180.0, which is too small a difference to explain 5 nats. Subset-to-development differences therefore contain a fixed subset-difficulty offset of several nats, not only over-fitting (finding 4).
- **Manifests.** All five digests match the records. All 2,648 listed files (1,728,278,664 bytes) re-hash cleanly. The only unlisted files are `pipeline-status.json` and `pipeline.log` in E0068–E0070, which their records declare as excluded.

## Findings (none blocking)

1. **Medium. E0066's fragility block misreports a sealed quantity.** The result says "the most-favourable leave-k-out beyond k = 1 was not tabulated". The values are in the sealed `analysis-extra.json`: +0.005178 (k = 2), **+0.004723 (k = 3)** and **+0.003947 (k = 5)**. The promotion rests on about three graphs' worth of margin. Both control-locked cross-fits (+0.0047, +0.0049) also fall below the margin, and the conditional estimate is +0.0054. This breaches batch 13's standing addition that every "missing" claim is checked against the sealed keys before publishing. The promotion remains valid under the registered rule. Fresh confirmation (C0002) is the honest test of its size.
2. **Medium. Workers relaxed registered checks in three consecutive records, each time after a coordinator plan defect. E0069's acceptance is sound; its procedure was not.**
   - **E0067 (R01).** The plan asserted E0066's raw mean against a rounded constant (0.9528417) at 5 × 10⁻⁸. The worker widened this to 10⁻⁷ and asserted the per-seed values exactly. The plan defect was the rounded constant. The relaxation is harmless.
   - **E0068.** The plan's "within relative 10⁻⁵ (rounding of the add)" cannot hold per tensor in float32. The add rounds the parameter change by up to half an ulp of the parameter, a relative error near 10⁻⁴ for |p| ≈ 1 and |Δp| ≈ 10⁻³; the observed per-tensor relative L2 deviations were 8.6 × 10⁻⁴ and 3.5 × 10⁻⁴. The worker's element-wise bound (relative 10⁻⁵ of the reference change plus 2⁻²³·max|p|, one to two ulps) is the correct physical test. The worst elements used 0.499 of it, and the Adam moments, step counts and pre-clip norms were bitwise equal, so a wrong rate would have been caught. It was disclosed but not pre-registered. E0069 and E0070 registered it in advance and honoured it: E0069's worst elements used 0.841 and 0.857 of the bound, E0070's 0.498 and 0.498. The smoke-only prefix trace comparison, introduced by E0068's worker for the smoke and registered in advance by E0070, did not weaken either real run: E0068's full trace equals E0066's and E0070's equals E0067's (verified above).
   - **E0069.**
     - **What happened.** The plan registered "the global RNG state at the first update equals E0065's runner's". The worker implemented this as a comparison with the global RNG stored in E0065's *end* state, after 276,480 updates, which is not the named reference. It failed (`smoke-test-failed-01`), and the worker relabelled it informational. The worker then added its own resume-gate assertion, `training_consumes_no_global_rng_in_192_updates`, which is in neither the plan nor E0068's runner. It failed (`smoke-test-failed-02`) and was also relabelled. The result calls this second check "inherited" and treats it as registered; it was neither.
     - **Why the acceptance is sound.** The registered check exists so that the fresh run shares E0065's nuisance randomness and differs from its matched reference only in the rate. The evidence covers that purpose:
       - (i) the real fit's look-0 raw hash and both look-0 NLLs equal E0065's;
       - (ii) the 0.002 path reproduced E0065's archived update-192 raw hash and look-1 NLLs bitwise on both seeds. This key, `E0065_look_1_raw_hash_and_nll_reproduced_at_0.002`, is part of the *passing* ratio gate, not informational as the record says;
       - (iii) the global RNG does not steer the parameters. The E0066, E0068 and E0069 runners never restore the global RNG on resume, and their resume gates ended with different global RNG states on every seed (`global_rng_state_equal_informational: false`). Yet raw, EMA and Adam states were bitwise equal: the last 96 updates, computed under different global RNG states, gave identical parameters;
       - (iv) E0069's batches equal E0059's for all 552,960 updates.
       E0069 stays valid, and no rerun is needed.
     - **Procedure.** Guidelines §2 require a coordinator decision before any change to an acceptance check. The right path was `preflight_failed`, then a committed plan amendment before the fit. The coordinator also registered a check whose reference was neither archived nor rebuildable as specified.
   - **Pattern and remedy.** Three plan defects (a rounded constant, an infeasible float32 tolerance, an unarchived reference) were each followed by a worker-side relaxation, each disclosed. E0070's "gates are not relaxed" clause is the right fix; make it standing and add a feasibility check of every registered equality to the coordinator's plan-arithmetic check.
3. **Medium. "The gain comes from less iterate noise" (E0068; README "the lower rate removes iterate noise") overreaches.** The raw arm gained more than the EMA arm (+0.0043 against +0.0025), and EMA − own raw fell (+0.0038 to +0.0020, difference untested). Both fit reduced noise. But the EMA arm, which already averages iterate noise, also gained. Training loss fell by 3.45 and 3.20 nats, and the EMA training-subset NLL by 1.7 and 1.2 nats. Better optimisation at the lower rate contributes too, and this record does not separate the two. "Removes" should be "reduces".
4. **Low. Training-subset gap readings are confounded by exposure and by subset difficulty.**
   - In E0067 and E0070 the first 64 pilot rows had 2,160 presentations against 2,880 in E0066 and E0068. Their NLL therefore rises mechanically, and the "train–development gap" narrows (E0067: from 4.1 and 2.0 to 1.4 and 0.9 nats) partly from less exposure, not less over-fitting.
   - The train-extra-03 subset sat 4.8–5.6 nats *below* development after at most one presentation. Cross-subset levels contain a fixed difficulty offset.
   - E0070's plan premise ("more data against over-fitting") and its reading ("the development gain is not bought by fitting the original rows harder"; seed 17's subset NLL was in fact higher than E0066's) rest on this measure. Within-record trends and same-exposure comparisons (E0068 against E0066) remain interpretable.
5. **Low. E0070's superlative and the pool readings.**
   - "The highest development mean in the ledger so far" is literally true: 0.9592137 against E0068's 0.9591388. But the margin is 0.000075 [−0.001836, 0.001931], each record's mean is at its own calibrated cutoffs, and E0070's raw arm (0.9564848) is below E0068's (0.9571507). It should read as "level with E0068".
   - "The extra 6,144 graphs bought nothing measurable" should be bounded by the interval, which allows +0.0019.
   - Every pool contrast (E0067 − E0066, E0070 − E0068) also redraws the batch stream, so "pool effects" include one stream redraw per seed.
6. **Low. Rounded means.** E0066 raw 0.9528417 (E0066 result, README program state) should be 0.9528416. E0068 EMA 0.9591389 (E0068 result, README list, E0070 result) should be 0.9591388. The README's "1.7–2.8 nats" should be "1.7–2.7".
7. **Low. Deletions under attempt directories, inherited code included.**
   - All four plans E0066–E0069 register "never delete anything under the attempt directory". Their inherited `launch.py` unlinked every launch's `.probe-PID` file, and their resume gates unlinked `preflight/resume_gate_state_96.pt`. E0066's "nothing was deleted" is therefore inaccurate.
   - In E0070 the worker removed its own `.probe` before the smoke, against the same rule, and recorded it as "before that rule was applied". The rule was already in force.
   - E0070 stopped unlinking probes (nine `.probe-*` files are sealed) but moved the resume-gate scratch to the system temporary directory, which guidelines §6 exclude for run-owned temporary files.
   - No evidence was lost: the gate outcomes are sealed in `resume_gate.json`.
8. **Low. Global RNG on resume.**
   - E0068's plan says it loads "the global RNG state" "exactly as E0066 did". Neither E0066's nor E0068's runner restores it (E0067's and E0070's do).
   - E0070's plan required the global RNG to be bitwise equal in the resume gate. The runner records it under an informational key; it held on both seeds.
   - Neither affects any result (finding 2, evidence iii).
9. **Info. E0069 wording.** The second RNG check was not "inherited" or registered, and the update-192 reproduction was gating, not informational. The worker's inference "E0065's and E0066's end states carry different global RNG states, so training consumes global RNG" is invalid on its own, because E0066 never restored E0065's RNG. The worker's own resume-gate measurement does show consumption.
10. **Info. Minor text and baselines.**
    - E0070's ratio bullet says "after update 1" and "ratio is 2.0"; the update is 276,481 and the ratio of the 0.001 change to the 0.002 change is 0.5.
    - E0068's clip bullet compares the segment's gradient-norm medians (460, 517) with E0065's first half (401, 440) instead of E0066's same segment (423, 473).
    - E0066 compares its free versus true-prefix gap with E0055's (+0.007487) instead of its own paired control. Against E0058 the gap difference is −0.001320 [−0.002367, −0.000302] at the selected cutoffs and −0.000750 [−0.001788, 0.000262] at E0058's cutoffs, so about half the narrowing comes from the higher selected cutoffs.
11. **Info. Sub-margin steps.** E0067, E0068 and E0070 are each about one sub-margin step: E0070 − E0065 is +0.0053 against E0066 − E0065's +0.0027. With SE 0.0009–0.0012, a true +0.0025 qualifies with probability below 0.02. Only a chained candidate judged directly against the incumbent can carry such steps past the margin, as E0066 did (E0065's +0.0036, then +0.0027). The end-of-budget table supports continuing the rate-0.001 lineage.
12. **Info. Tooling.** `tools/recompute_primary.py` treats a repeated `--extra` as an override. One flag with several values (`--extra A:c7,c17 B:c7,c17`) works. It cannot read E0059's seed-17 grid, which exists only in `ema-score-retry-02/`. Its outputs agree with this review's for all five records.

## Required text corrections

Each item gives the exact current text and its replacement.

**E0066 `result.md`**
1. Old:
   ```text
   | E0066 raw | 2,697 / 0.54 / 0.9511708 | 2,877 / 0.57 / 0.9545125 | 0.9528417 |
   ```
   New:
   ```text
   | E0066 raw | 2,697 / 0.54 / 0.9511708 | 2,877 / 0.57 / 0.9545125 | 0.9528416 |
   ```
2. Old:
   ```text
   Removing the least favourable graphs gives +0.006882 (k = 1) to +0.008191 (k = 5); the most-favourable leave-k-out beyond k = 1 was not tabulated.
   ```
   New:
   ```text
   Removing the 1, 2, 3 and 5 most favourable graphs leaves +0.005694, +0.005178, +0.004723 and +0.003947 (below the margin from k = 3; sealed in `analysis-extra.json`); removing the least favourable gives +0.006882 (k = 1) to +0.008191 (k = 5).
   ```
3. Old:
   ```text
   The true-prefix minus free gap was +0.005864 [0.004666, 0.007168], below E0055's +0.007487.
   ```
   New:
   ```text
   The true-prefix minus free gap was +0.005864 [0.004666, 0.007168]. Paired against E0058's (+0.007184) it is −0.001320 [−0.002367, −0.000302] at the selected cutoffs and −0.000750 [−0.001788, 0.000262] at E0058's cutoffs, so about half of the narrowing comes from the higher selected cutoffs.
   ```
4. Old:
   ```text
   **Deviations.** None. No launch failed and nothing was deleted.
   ```
   New:
   ```text
   **Deviations.** None is scientific, and no launch failed. The inherited launcher removed its own write-probe files and the resume gate removed its 96-update scratch state under the attempt directory, contrary to the plan's rule; neither held evidence (batch-14 review).
   ```

**E0067 `result.md`**
5. Old:
   ```text
   - **The wider pool narrowed the train–development gap and lowered development NLL on seed 7.**
   ```
   New:
   ```text
   - **The wider pool lowered development NLL on seed 7 and narrowed the measured train–development gap.**
   ```
6. Old:
   ```text
   so the training-subset to development gap fell from 4.1 and 2.0 nats to 1.4 and 0.9.
   ```
   New:
   ```text
   so the training-subset to development gap fell from 4.1 and 2.0 nats to 1.4 and 0.9. Those 64 rows had 2,160 presentations here against 2,880 in E0066, so part of the narrowing is less exposure rather than less over-fitting; the first 64 train-extra-03 rows, after at most one presentation (look 1,441), already sat 5.6 and 4.8 nats below development NLL.
   ```

**E0068 `result.md`**
7. Old: `to 0.9591389.` New: `to 0.9591388.`
8. Old:
   ```text
   | **E0068 EMA (primary)** | 2,777 / 0.65 / 0.9585363 | 2,842 / 0.63 / 0.9597414 | 0.9591389 |
   ```
   New:
   ```text
   | **E0068 EMA (primary)** | 2,777 / 0.65 / 0.9585363 | 2,842 / 0.63 / 0.9597414 | 0.9591388 |
   ```
9. Old:
   ```text
   - **The gain comes from less iterate noise.**
   ```
   New:
   ```text
   - **The gain is consistent with less iterate noise, though not only that.** The EMA arm, which already averages iterate noise, also gained, and training loss fell by 3.2–3.5 nats (next bullet), so better optimisation at the lower rate contributes too; this record does not separate the two.
   ```
10. Old:
    ```text
    against 401 and 440 over E0065's first half.
    ```
    New:
    ```text
    against 423 and 473 in E0066's same segment (401 and 440 over E0065's first half).
    ```
11. Old:
    ```text
    - HEAD moved from the launch commit to `2a4a78c` during the run (coordinator state commits only); `launch.json` records both.
    ```
    New:
    ```text
    - HEAD moved from the launch commit to `2a4a78c` during the run (coordinator state commits only); `launch.json` records both.
    - Like E0066's, this runner does not restore the global RNG state on resume, although the plan says it loads it. The resume gate's raw, EMA and Adam states were bitwise equal with unequal global RNG states, so the global RNG does not steer the parameters (batch-14 review).
    ```

**E0069 `result.md`**
12. Old:
    ```text
    The 0.002 path reproduces E0065's archived look-1 (update 192) state bitwise (informational; E0065 archives no update-1 state).
    ```
    New:
    ```text
    The 0.002 path reproduces E0065's archived look-1 (update 192) raw state and NLLs bitwise; this is an enforced key of the passing ratio gate (E0065 archives no update-1 state).
    ```
13. Old:
    ```text
    A related inherited resume-gate check ("training consumes no global RNG") was false for the same reason and also made informational.
    ```
    New:
    ```text
    A second check ("training consumes no global RNG"), which the worker had added to the resume gate and which is in neither the plan nor E0068's runner, was false and was also made informational.
    ```
14. Old:
    ```text
    It is flagged for the batch-14 review: a worker should stop and report rather than relax a registered gate.
    ```
    New:
    ```text
    The batch-14 review upheld the run: in E0066's, E0068's and E0069's resume gates the raw, EMA and Adam states were bitwise equal although the global RNG states differed, so the global RNG does not steer the parameters. A worker should still stop and report rather than relax a registered gate.
    ```

**E0070 `result.md`**
15. Old:
    ```text
    - 0.9592137 is the highest development mean in the ledger so far, 0.0000748 above E0068's 0.9591389; the difference from E0068 is unresolved.
    ```
    New:
    ```text
    - 0.9592137 is level with E0068's 0.9591388: E0070 − E0068 is +0.000075 [−0.001836, 0.001931], unresolved, and E0070's raw arm (0.9564848) is below E0068's (0.9571507).
    ```
16. Old:
    ```text
    What the data do show is that E0070 is not resolved from E0068: at rate 0.001, the extra 6,144 graphs bought nothing measurable in F1.
    ```
    New:
    ```text
    What the data do show is that E0070 is not resolved from E0068: at rate 0.001 the extra 6,144 graphs, with their fresh batch stream, gave no measurable F1 gain (+0.0001 [−0.0018, +0.0019]).
    ```
17. Old:
    ```text
    so the development gain is not bought by fitting the original rows harder.
    ```
    New:
    ```text
    but those rows had 2,160 presentations here against 2,880 in E0066 and E0068 (E0068's values were 24.88 and 25.48), so this comparison mixes fit and exposure.
    ```
18. Old:
    ```text
    Adam moments after update 1 at 0.002 and at 0.001 are bitwise equal; the parameter change ratio is 2.0 within relative 10⁻⁵ plus rounding
    ```
    New:
    ```text
    Adam moments after update 276,481 at 0.002 and at 0.001 are bitwise equal; the parameter change at 0.001 is 0.5 times that at 0.002 within relative 10⁻⁵ plus one float32 ulp
    ```
19. Old:
    ```text
    One worker probe file (`.probe`) was removed before that rule was applied.
    ```
    New:
    ```text
    One worker probe file (`.probe`) was removed, contrary to the plan's rule; it held no evidence.
    ```
20. Old:
    ```text
    **Deviations.** `scientific_protocol_deviations` is empty and no registered gate was relaxed.
    ```
    New:
    ```text
    **Deviations.** `scientific_protocol_deviations` is empty and no registered gate was relaxed. The plan's resume-gate requirement that the global RNG be bitwise equal was recorded under an informational key; it held on both seeds.
    ```

**README.md**
21. Old: `dropping the most favourable graph leaves +0.0057;` New: `dropping the most favourable graph leaves +0.0057 and the three most favourable +0.0047;`
22. Old:
    ```text
    The wider pool narrowed the training-subset to development EMA gap from 4.1 and 2.0 nats to 1.4 and 0.9 and lowered seed 7's development NLL by 1.6 nats, without a resolved F1 gain.
    ```
    New:
    ```text
    The wider pool lowered seed 7's development NLL by 1.6 nats (seed 17 +0.2) without a resolved F1 gain; the training-subset to development EMA gap fell from 4.1 and 2.0 nats to 1.4 and 0.9, partly because those rows had 2,160 instead of 2,880 presentations.
    ```
23. Old: `the lower rate removes iterate noise; raw development NLL fell by 1.7–2.8 nats` New: `consistent with less iterate noise, though training loss also fell 3.2–3.5 nats; raw development NLL fell by 1.7–2.7 nats`
24. Old: `A registered global-RNG check was made informational (flagged for review).` New: `A registered global-RNG check was made informational; the batch-14 review upheld the run, because the global RNG does not steer the parameters.`
25. Old:
    ```text
    at rate 0.001 the extra 6,144 graphs added nothing measurable in F1, though the last-block EMA development NLL was the lowest of E0066–E0068 on both seeds
    ```
    New:
    ```text
    at rate 0.001 the extra 6,144 graphs, with a fresh stream, gave no measurable F1 gain (+0.0001 [−0.0018, +0.0019]), though the last-block EMA development NLL was the lowest of E0066–E0069 on both seeds and still falling
    ```
26. Old: `0.9591389 (E0068)` New: `0.9591388 (E0068)`
27. Old: `F1 0.9528417) are the registered raw secondary comparator.` New: `F1 0.9528416) are the registered raw secondary comparator.`
28. Set the review column of E0066–E0070 from `Pending (batch 14)` to `[Batch 14](reviews/batch-14.md)`.

## Recommendations (standing additions for batch 15)

- Gates are not relaxed. E0070's clause becomes standing. Every registered check is implemented under a gating key, not an informational one. A check that cannot pass as written ends the preflight as `preflight_failed`, and the coordinator commits a plan amendment before any fit.
- The coordinator's plan-arithmetic check also covers feasibility. Every equality or tolerance must be achievable; state the float32 rounding expected for any ratio test. Every reference must be archived, or the in-memory rebuild that produces it must be named. Every constant must be given at full precision; rounded means are never equality targets.
- Resume runners restore the global RNG, as the E0067 lineage does, and the resume gate gates on it.
- Nothing under an attempt directory is deleted, inherited code included. Probe files and resume-gate scratch states stay under the attempt directory and are sealed; nothing goes to the system temporary directory.
- Every mean is computed from exact per-seed values before rounding. Every "not tabulated" or "missing" claim is checked against the sealed keys (batch 13's addition, missed in E0066).
- Any training-subset NLL comparison states the presentation counts and reports the train-extra-03 subset alongside. A change in the subset-to-development gap is called over-fitting only at equal exposure.
- Every result reports the common-cutoff primary (candidate at the control's cutoffs), the end-of-budget EMA-NLL slope and the fixed-cutoff F1 slopes for both seeds. Any pool contrast states that it includes a batch-stream redraw.

## Batch 15: ranked follow-ups and closing rule

Register these before E0071's plan. Cost basis: E0070's second half took 15,932 s for 276,480 updates per seed, run in parallel. A 276,480-update resume takes about 4.5 h, and a 69,120-update cool-down about 1.2 h. The caps are 12 h, a 42,600 s run-stage deadline and 1 GiB.

**Why the budget axis at rate 0.001.** Only the rate and budget axes have given resolved gains in batch 14: E0066's budget step (+0.0027), E0068's rate (+0.0025) and E0070 − E0065 (+0.0053 over the same 276,480 updates). Pool, warm start and the factor interactions did not. E0070 is the only state whose EMA NLL still falls on both seeds at the end (−0.73 and −0.69 nats per 100,000 updates), with minima 29 and 16 looks before the end and seed 7's fixed-cutoff F1 still rising (+0.0002 per 10,000 updates). A chained continuation, judged directly against E0066, is the only route by which a second sub-margin step can be promoted.

1. **E0071: the rate-0.001 lineage continued, E0070's end state resumed for updates 552,961–829,440.**
   - **Start.** Load `E0070/attempt-01/{7,17}/fit/resumable_end_state.pt` (`6c76f5ea…`, `a506d69c…`; full digests in E0070's manifest).
   - **Gates.**
     - The raw hash equals E0070's `raw_state_sha256_by_epoch[2880]`, and the look-2,880 raw and EMA NLLs equal E0070's bitwise.
     - Adam has 552,960 steps at lr 0.001.
     - The global RNG, stream generator, permutation and position are restored.
     - Resume equality (192 continuous updates against 96 + save + reload + 96) is bitwise, with the global RNG as a gating key.
     - The batches of updates 552,961–829,440 equal passes 721–1,440 of `randperm(12288)` from `manual_seed(20261215 + seed)`, regenerated independently, with duals on even global passes 2,162–2,880.
     - The truncation arm (looks 0–2,880) reproduces E0070's EMA and raw selections and grids bitwise.
   - **Run.** Looks 2,881–4,320. Select at the earliest EMA-NLL minimum over 4,321 looks (E0065's 0–1,440, E0070's 1,441–2,880 and its own) and calibrate the cutoff on 0.01–0.99, ties toward the lowest. By the end the original 6,144 rows have 2,880 presentations and the train-extra-03 rows 1,440. Save resumable states at 622,080, 725,760, 760,320 (the start of the last 69,120 updates) and 829,440.
   - **Comparisons.** Promotion is judged against E0066 EMA. The matched reference is E0070; E0071 − E0070, the budget step at 0.001, is descriptive and reported with its interval.
   - **Descriptive addition.** Per-graph development NLL and NLL per cover link on the first 64 pilot rows, the first 64 train-extra-03 rows and the development graphs, at E0065's end state and at the selected state, to settle finding 4.
   - **Expectation.** +0.001 to +0.003 over E0070, that is +0.0035 to +0.0055 over E0066; the chance of qualifying is about 0.2–0.35. About 4.5 h.
2. **E0072: linear cool-down on E0070's 87.5% state.**
   - **Start and schedule.** Load `E0070/…/fit/resumable_state_483840.pt` (`55dd8567…`, `10001997…`). Continue E0070's stream with lr(u) = 0.001 × (552,961 − u) / 69,120 for u = 483,841–552,960.
   - **Gates.**
     - The raw hash equals E0070's look-2,520 hash.
     - The first update, at lr exactly 0.001, is bitwise equal to the constant-rate update.
     - The batches equal E0070's archived updates 483,841–552,960 exactly.
     - The truncation arm over looks 0–2,520 reproduces the selection that E0070's curves give over the same looks. Declared in advance: E0070's own selections (looks 2,851 and 2,864) lie in the replaced tail and cannot be reproduced.
   - **Run.** Select over 2,881 looks.
   - **Comparisons.** The matched reference is E0070; promotion is judged against E0066.
   - **Expectation.** 0 to +0.0015 over E0070, with under 10% chance of qualifying. Its value is as a factor for E0075. The precedents (E0035 +0.0016, E0043 −0.0002) are on older recipes, and E0068 shows the rate lever is live at this scale. About 1.2 h.
3. **E0073: the continuation at 0.0005.**
   - **Design.** As E0071, but at rate 0.0005 for updates 552,961–829,440.
   - **Gates.** The first-update ratio against 0.001 is 0.5 within the registered element-wise bound. The batches equal E0071's archived trace exactly.
   - **Comparisons.** The matched reference is E0071.
   - **Expectation.** −0.001 to +0.002 over E0071. It continues the step-down that gave +0.0025 (raw arm +0.0043) from 0.002 to 0.001. About 4.5 h.
4. **E0074: the 6,144-graph lineage continued, E0068's end state resumed for updates 552,961–829,440 at 0.001.**
   - **Start and stream.** Load `E0068/…/fit/resumable_end_state.pt` (`321ed60b…`, `f228216f…`) and continue E0066's and E0068's stream for global passes 2,881–4,320, giving every pool graph 4,320 presentations. The gates are as E0071's, with the stream gated against an independent regeneration from the saved generator state.
   - **Comparisons.** The matched reference is E0071; the contrast is the pool, with its stream, at 829,440 updates and rate 0.001.
   - **Expectation.** −0.002 to +0.001 against E0071. It shows whether data become binding at the longer budget (E0070 − E0068 was +0.0001 at 552,960 updates) and is an independent second continuation. About 4.5 h. Lowest priority.
5. **E0075: the closing rule, registered now.**
   - **Q15.** The factors among E0072–E0074 that were not promoted and whose contrast against their matched reference had a positive mean with both seeds positive. The factors are the cool-down (E0072, against E0070), the continuation rate 0.0005 (E0073, against E0071) and the 6,144 lineage (E0074, against E0071).
   - **If the continuation did not help** (E0071 − E0070 is not positive with both seeds positive), E0075 is batch 14's fallback cool-down on the incumbent, from E0066's 483,840 state (about 1.2 h). The coordinator puts the early-stop question to the user before it.
   - **Otherwise the base B is E0071's lineage, or the incumbent if any of E0071–E0074 was promoted.**
     - If Q15 is {cool-down}: resume B's state at the start of its last 69,120 updates and decay linearly to zero (about 1.2 h).
     - If Q15 contains a segment factor (rate 0.0005 or the 6,144 lineage): rerun B's last segment (updates 552,961–829,440) from its start state, E0070's end state or E0068's for the 6,144 lineage, with those factors, and with the cool-down over its last 69,120 updates if Q15 contains it (about 4.5 h).
     - If Q15 is empty: continue B for another 276,480 updates at 0.001, to 1,105,920, if B's EMA-NLL minimum lies in its last 144 looks (about 4.5 h); otherwise run the cool-down on B (about 1.2 h).
   - **Gates.** Start-state digests; stream identity against the archived or an independently regenerated trace; the truncation arm reproduces B's selections up to the branch point. Promotion is judged against the incumbent.
   - **Conditional branches.** (a) If E0071 is promoted, E0072 runs the cool-down on E0071's 760,320 state with E0071 as matched reference, and E0073 and E0074 stay as written; all are judged against E0071. (b) If E0071 − E0070 is negative on both seeds, E0073 and E0074 are dropped, E0072 runs, and the coordinator puts the early-stop question to the user before E0075.

**Not recommended now:**
- **Exposure-bias training.** The free versus true-prefix gap is 0.0055, so at most that much is recoverable.
- **Further warm starts.** E0069 was null.
- **More pool at 552,960 updates.** E0067 and E0070 gained nothing measurable.
- **A third branch or global block.** E0066's interaction with Q was −0.0004.
- **EMA variants.** E0060 was null.
- **Batch-size increases.** They cost about twice as much; revisit if E0073 is positive.
- **A stream-redraw replicate.** The seed-difference z-scores show no missing state variance, and E0070 − E0067 already replicates E0068's rate effect in sign (+0.0016).
- **The latent-bottleneck track.** The user deferred it.

## Items for the user

None is blocking.

1. **The 0.005 margin and sub-margin steps (not blocking).**
   - **Power.** With the bootstrap SE of the current second-half contrasts (0.0009–0.0012), the chance of qualifying is about 0.00–0.02 at a true +0.0025, 0.05–0.11 at +0.0035, 0.29–0.34 at +0.0045, 0.5 at +0.005 and 0.89–0.95 at +0.0065. E0067 (+0.0010), E0068 (+0.0025) and E0070 (+0.0026) could never qualify singly.
   - **The rule already allows stacking.** The margin applies to a candidate state against the incumbent, not per step, so a chained resume that carries two sub-margin steps is promotable. E0066 was promoted this way, and batch 15 is built on it.
   - **Recommendation.** Keep the margin for this campaign. A0001 showed some development gains of about 0.005 not holding on fresh graphs (E0048, E0051), and after about 70 records the 64 development graphs are heavily reused.
   - **If you want a change,** register it prospectively at a batch boundary: for example a margin of 0.003 with a lower bound above 0.001. It would not re-adjudicate E0068 or E0070. A future campaign could use a 256-graph development cohort (SE about 0.0005) with a margin matched to that power.
2. **Optional descriptive C0002 comparators (not blocking).** Freeze these, if any, in the C0002 manifest before the draw. They are descriptive only and never used for selection.
   - **Recommended: E0058 EMA,** the previous incumbent. It tests whether E0066's narrow promotion holds on fresh graphs.
   - **Recommended: the best sub-margin state at freeze time** (currently E0070 or E0068 EMA). It tests whether batch 14's rate gain holds.
   - **Optional: E0055 EMA,** which links C0002 to A0001's fresh-graph score (0.944751).
   - **Not recommended: E0059 and E0065 EMA.** Their development scores are within 0.0005 of each other and are bracketed by E0058 and E0066, so they add little.
   - **Data check.** C0002 must be checked against train-extra-03 as well as train-extra-01 and -02.
3. **Early stop after batch 15 (not blocking).** The count is 4 of 15. Batch 15 costs about 16–20 h. If E0071's continuation does not beat E0070, the remaining levers are thin, and you may prefer to stop after batch 15 and run C0002 rather than spend roughly 30 more hours to reach 15.
