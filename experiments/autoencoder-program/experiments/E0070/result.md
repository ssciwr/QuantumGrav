# E0070 second half on the 12,288-graph pool at Adam 0.001 (Q14 combination)

**Decision: not promoted; valid completion.** Resuming E0065's end state for the second 276,480 updates on E0067's 12,288-graph stream at Adam 0.001 (batch 14's closing rule applied to Q14 = {E0067, E0068}) changed mean development free ordered cover-link F1 on the EMA primary arm from 0.9565918 (E0066) to 0.9592137.

- The paired gain was **+0.002622**, with a 95% interval of [0.000888, 0.004400]: positive and resolved, but below the margin.
- Both seeds were positive: +0.003390 for seed 7 and +0.001854 for seed 17.
- The gain is 2.7 bootstrap SE below the 0.005 margin, so E0070 is not promoted. The count of consecutive valid non-improvements rises from three to four.
- 0.9592137 is level with E0068's 0.9591388: E0070 − E0068 is +0.000075 [−0.001836, 0.001931], unresolved, and E0070's raw arm (0.9564848) is below E0068's (0.9571507).

The coordinator re-verified the manifest (624 artifacts, none bad) and recomputed the primary from the sealed grids with the bootstrap `default_rng(20261202)`; it reproduced exactly (+0.002622 [0.000888, 0.004400], SE 0.000890), and the replayed E0066 control equals its archive. The recomputed E0070 − E0067 (+0.001589 [−0.000564, 0.003714]) and E0070 − E0068 (+0.000075 [−0.001836, 0.001931]) also equal the sealed values. The selections (EMA looks 2,851 and 2,864) are the earliest EMA-NLL minima of this record's own 2,881-look curves.

| Arm | Seed 7 look / cutoff / F1 | Seed 17 look / cutoff / F1 | Mean |
| --- | --- | --- | ---: |
| **E0070 EMA (primary)** | 2,851 / 0.52 / 0.9590985 | 2,864 / 0.65 / 0.9593289 | 0.9592137 |
| E0070 raw | 2,848 / 0.59 / 0.9569852 | 2,792 / 0.59 / 0.9559845 | 0.9564848 |
| E0070 EMA, looks 0–1,440 (truncation gate; E0065's state) | 1,365 / 0.61 / 0.9545268 | 1,436 / 0.60 / 0.9532804 | 0.9539036 |
| E0070 raw, looks 0–1,440 (truncation gate; E0065's state) | 1,323 / 0.54 / 0.9509863 | 1,414 / 0.57 / 0.9480814 | 0.9495339 |
| E0066 EMA (control, locked) | 2,817 / 0.61 / 0.9557089 | 2,837 / 0.59 / 0.9574747 | 0.9565918 |
| E0066 raw (locked) | 2,697 / 0.54 / 0.9511708 | 2,877 / 0.57 / 0.9545125 | 0.9528416 |

## Contrasts

| Contrast | Mean | 95% interval | Seed 7 / 17 |
| --- | ---: | --- | --- |
| **EMA − E0066 EMA (primary)** | +0.002622 | [0.000888, 0.004400] | +0.003390 / +0.001854 |
| Primary, split-half, control re-calibrated | +0.003795 | [0.001852, 0.005707] | +0.005548 / +0.002041 |
| Primary, split-half, control locked | +0.002283 | [0.000402, 0.004131] | +0.003390 / +0.001176 |
| Primary, leave-one-out, control re-calibrated | +0.003840 | [0.002074, 0.005608] | +0.004991 / +0.002688 |
| Primary, leave-one-out, control locked | +0.002507 | [0.000760, 0.004274] | +0.003159 / +0.001854 |
| Raw − E0066 raw (registered) | +0.003643 | [0.001709, 0.005635] | +0.005814 / +0.001472 |
| EMA − own raw | +0.002729 | [0.001352, 0.004105] | +0.002113 / +0.003344 |
| E0066 EMA − own raw (reference) | +0.003750 | [0.002073, 0.005460] | +0.004538 / +0.002962 |
| Raw matched − shuffled | +0.8248 | [0.8165, 0.8331] | +0.8255 / +0.8242 |

Graph-paired, the primary favours the candidate on 39 of 64 graphs. Removing the 1, 2, 3 or 5 most favourable graphs leaves +0.002284, +0.002037, +0.001824 and +0.001400; removing the least favourable raises it to +0.002946 … +0.003758. Every threshold convention (split-half and leave-one-out, control locked or re-calibrated) is positive with its interval above zero; the locked conventions (+0.0023, +0.0025) sit just below the primary and the re-calibrated ones (+0.0038) above it, all below the margin.

**Descriptive** (never a promotion input; graph-paired, `default_rng(20261202)`, each record's EMA at its own selected looks and cutoffs).

| Contrast | Mean | 95% interval | Seed 7 / 17 | Called |
| --- | ---: | --- | --- | --- |
| Interaction E0070 − E0067 − E0068 + E0066 (0 = additive) | −0.000958 | [−0.003241, 0.001348] | −0.001314 / −0.000601 | unresolved |
| E0070 − E0067 (rate 0.001 vs 0.002 on the 12,288-graph pool; E0068's rate effect on 6,144 was +0.002547) | +0.001589 | [−0.000564, 0.003714] | +0.001513 / +0.001666 | unresolved |
| E0070 − E0068 (12,288 vs 6,144 graphs at rate 0.001; E0067's pool effect at 0.002 was +0.001032) | +0.000075 | [−0.001836, 0.001931] | +0.000562 / −0.000412 | unresolved |
| E0070 − E0065 (the whole second half) | +0.005310 | [0.002742, 0.007845] | +0.004572 / +0.006049 | resolved |

The additive prediction for the primary was +0.003579 (E0067's +0.001032 plus E0068's +0.002547); the observed +0.002622 is 0.000958 below it, an interaction that the interval does not resolve from zero.

**Fragility.** Not applicable: the primary is 2.7 SE below the margin, outside the registered 1-SE window. The block was computed anyway and is in `analysis-extra.json`; the median-unbiased conditional estimate is null because the primary is below the margin.

## Reading

- **The two factors did not add.** The plan expected +0.001 to +0.005 with the additive prediction at +0.003579; the estimate, +0.002622, is inside the expected range but below additive. The rate effect on the larger pool (+0.0016) is smaller than on the 6,144-graph pool (+0.0025), and the pool effect at rate 0.001 (+0.0001) is smaller than at 0.002 (+0.0010). The interaction, −0.0010 [−0.0032, +0.0013], is unresolved: the data cannot distinguish sub-additivity from additivity. What the data do show is that E0070 is not resolved from E0068: at rate 0.001 the extra 6,144 graphs, with their fresh batch stream, gave no measurable F1 gain (+0.0001 [−0.0018, +0.0019]).
- **NLL tells a cleaner story than F1.** In the last block (looks 2,760–2,880) the EMA development NLL median was 28.13 and 27.79 nats (seeds 7 / 17), against E0066's 30.69 and 28.71, E0067's 29.05 and 28.95 and E0068's 29.35 and 28.30: E0070 is lowest on both seeds. The EMA minima were 27.77 (look 2,851) and 27.33 (look 2,864), against E0066's 30.32 and 28.35. The training-subset EMA NLL in that block was 25.73 and 27.00 against E0066's 26.57 and 26.73, but those rows had 2,160 presentations here against 2,880 in E0066 and E0068 (E0068's values were 24.88 and 25.48), so this comparison mixes fit and exposure. Both selections fall in the last 30 looks of the curve, so the run may still be improving at the end of the budget.
- **Iterate noise.** EMA − own raw was +0.0027, below E0066's +0.0038 (difference not tested), and the raw secondary, +0.0036 [0.0017, 0.0056], is positive on both seeds with its interval above zero. The lower rate narrowed the raw–EMA gap as in E0068, and here the raw arm improved more than the EMA arm. The raw secondary does not qualify a record.
- **Gradients.** In updates 276,481–552,960 no pre-clip gradient norm exceeded 10⁴ (maxima 1,901 and 2,409); the clip at 1,000 acted on 0.31% and 1.05% of second-half updates. All values were finite.
- **Errors.** At the selected cutoffs, pooled over seeds: 1,152 missed cover links (460 blocked, 692 never proposed), 654 spacelike false proposals, 61 comparable non-cover proposals and 21,890 correct accepts, against E0066's 1,222 (492, 730), 691, 70 and 21,820. These compare different cutoffs (0.52 and 0.65 against 0.61 and 0.59). The true-prefix minus free gap was +0.005520 [0.004344, 0.006820] against E0066's +0.005864; the paired difference, −0.000345 [−0.001032, 0.000343], is unresolved, and at E0066's cutoffs it is +0.000138 [−0.000567, 0.000837].
- **Cutoffs.** Seed 7's EMA cutoff, 0.52, and seed 17's, 0.65, are far apart (E0066: 0.61 and 0.59). The locked-threshold conventions still give +0.0023 and +0.0025, so the gain does not depend on the calibration.
- **Co-adaptation.** Zero-ablations at the selected EMA states are in the sealed summary (`ablation_details`); as before they measure co-adaptation, not attribution.
- **Next.** E0070 is batch 14's fifth record after E0066. The batch-14 review runs now, before any further experiment.

## Checks

All gates passed for both seeds; `all_checks_passed` is true and `qualifies` is false.

- **Loaded state.** The E0065 end-state files hash to the values in the plan and E0065's manifest (seed 7 `7fc51535…`, seed 17 `bcd91b7f…`), and the loaded states equal them.
- **First-update ratio.** Adam moments after update 276,481 at 0.002 and at 0.001 are bitwise equal; the parameter change at 0.001 is 0.5 times that at 0.002 within relative 10⁻⁵ plus one float32 ulp (worst element 0.498 of the bound on both seeds; maximum relative L2 deviation 6.73 × 10⁻⁴ and 6.27 × 10⁻⁴), under the tolerance pre-registered from E0068.
- **Stream and resume.** The stream equals E0067's archived stream (prefix in preflight and smoke, exact digests in the real fit), with per-pass orientation gated. Resume equality at rate 0.001 (continuous against save/reload) is bitwise.
- **Truncation gate.** Restricted to looks 0–1,440, the selections, cutoffs, checkpoints and grids equal E0065's exactly on both seeds.
- **Inherited checks.** Closure and input gate, dual checks, full-pool and pool gates, replays of E0066 with grids equal to the archive, post-fit identity checks for both seeds.
- **Consumed manifests.** All 31 consumed manifest digests equal the runner constants and are recorded in earlier results or plans (`manifest-digest-check.json`).
- **Test data.** The pilot test payloads and the A0001 cohort stayed unread (`pilot_test_payloads_or_scores_read: false`).

## Run and deviations

The [plan](plan.md) was pushed at launch commit `6541636` (SHA-256 `8a84dc97ba7886e9a2e86efded77d6ad0f5093c67b6eebafea2bb75f90859385`). A fresh Claude Sonnet 5.5 worker at low effort implemented it, ran the smoke test and preflight, and launched the detached `pipeline.py`, which ran the fits, scoring, analysis, report and seal unattended.

| Stage | Time |
| --- | ---: |
| Preflight | 323 s |
| Parallel fits | 15,932 s |
| Scoring | 120 s |
| Whole run clock | 16,424 s |

The pre-fit projections, multiplied by 1.2, were 18,554 s (seed 7) and 18,393 s (seed 17), against the 42,600 s deadline. The plan expected 4.3–4.5 hours for the fits; they took 4.4.

**Deviations.** `scientific_protocol_deviations` is empty and no registered gate was relaxed. The plan's resume-gate requirement that the global RNG be bitwise equal was recorded under an informational key; it held on both seeds.
- One smoke pipeline failed and is preserved (`smoke-test-failed-01`, `repair-log.json` R01): a smoke-only assertion that the E0067 and E0068 reference curves had the smoke run's shorter look count. The reference curves are now asserted to have 2,881 looks and truncated for block medians, a no-op in the real run.
- The runner was built from E0067's runner plus E0068's rate and ratio-gate hunks, rather than the reverse; the resulting code is the registered combination.
- The resume-equality scratch state is written to and cleaned up in a system temp directory, so nothing under the attempt directory is deleted. One worker probe file (`.probe`) was removed, contrary to the plan's rule; it held no evidence.
- `pipeline-status.json` and `pipeline.log` are excluded from the sealed manifest because they change after sealing.

## Archive

The coordinator re-verified `E0070/attempt-01/artifact-manifest.json` under `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`.
- Its SHA-256 is `1a414a8f5b4aa4861c752d9a38237951fd83164dcd22243eefbe8bc98bbaa5b2`.
- It covers 624 artifacts totalling 305,163,228 bytes, all verified.
- Its base and launch commits are both `6541636372f0d85bef531b3ce13b4bb2b7b30f05`.

| Checkpoint | SHA-256 |
| --- | --- |
| Seed 7 EMA (look 2,851) | `23e7ff2e0fb84577cec640e939fb0afae377fbe414692da10cdd199f1ed80d1d` |
| Seed 17 EMA (look 2,864) | `802f8c5d07fee603e7494046a6ea58d45fb805b8354cad234e8148d13b143aed` |
| Seed 7 raw (look 2,848) | `8be0d48895293f8f727433b7e1606071d9d65ffcba822205c52d6fa7cce747f4` |
| Seed 17 raw (look 2,792) | `96d5e776c476a04a80dd490d116a522a6b2db3a6231eabf35e88fb5b887394e2` |

| Resumable state | Seed 7 | Seed 17 |
| --- | --- | --- |
| Update 414,720 (75%) | `6b1eb4e2c7f08630f5b23fc00d05ee50f9013097bf0f3809b224da572c796375` | `5b465af7413e044c8335810989bf5c0d2b5297f3ca75c5f81a288ca78e37eb8e` |
| Update 483,840 (87.5%) | `55dd8567059ecdcdc38997a14135c14b7c3ba6230b2a811cefc8514c9380814b` | `1000199796412eb6df627a13e589c65a2ef963d7dcb56bc76e2379c0b203bd46` |
| Update 552,960 (end) | `6c76f5ea42f3eddefc829dd9eeb3fcfddadb24ec2c0391883d99418cfb6c5ff3` | `a506d69c260be96b5239f43197bbefd636270b4e9c23b4238593f584ad4da73e` |

| Source | SHA-256 |
| --- | --- |
| `run_experiment.py` | `abb720ef76c8f7ddf49f2b295508cf4cb7ea6070091f6bde4a0fc9f8a7b6582b` |
| `launch.py` | `738bd920e9bc05d3374fef751af169b41b87fa96aed047c10eae24f831082ea1` |
| `seal.py` | `8b0e9a53c3ad84a4b341d992cf976a5eaf84b7b0f34edb42a103960169da1204` |
| `verify_seal.py` | `b710ee4f695e6dc1512ba0a24f488cb25410057e2ad1344df2962d1b5ed50e1f` |
| `analysis_extra.py` | `7f07dab829aea1b2c1f33c8fcc3064080e85445923fd99b73b3ca69d6a20ea4d` |
| `pipeline.py` | `f86f2d3f220dddf74fed9bd67f727d16b46f005bab9fe0425563f10fdf71f0f7` |
| `build_runner.py` | `8b052c2c03cb3b5724ec195d8b3072b3fd9c4fc6941d8a941babb75ee118ebff` |
| `check_digests.py` | `d631a85f53fa550c5404844092998270715168ccbd400d7a794b3c1e5f4e7652` |
