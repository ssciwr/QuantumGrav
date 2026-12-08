# E0067 second half on the 12,288-graph pool, resumed from E0065's end state

**Decision: not promoted; valid completion.** Drawing updates 276,481–552,960 from the 12,288-graph pool (E0065's 6,144 graphs plus train-extra-03) with a fresh per-seed stream, instead of continuing the 6,144-graph stream, raised mean development free ordered cover-link F1 on the EMA primary arm from 0.9565918 (E0066) to 0.9576243.

- The paired gain was **+0.001032**, with a 95% interval of [−0.000871, 0.002889]: unresolved.
- Both seeds were positive: +0.001877 for seed 7 and +0.000188 for seed 17.
- The gain is 4.1 bootstrap SE below the 0.005 margin, so E0067 is not promoted. The count of consecutive valid non-improvements rises from zero to one.
- The mean is positive and both seeds are positive, so under batch 14's closing rule E0067 enters E0070's set Q14.

The coordinator re-verified the manifest (402 artifacts, none bad), recomputed the primary from the sealed grids, and recomputed the E0067 − E0065 descriptive contrast, all with the bootstrap `default_rng(20261202)`. All reproduced exactly. The selections (EMA looks 2,795 and 2,566) are the earliest EMA-NLL minima of this record's own curves, and both lie in looks 1,441–2,880.

| Arm | Seed 7 look / cutoff / F1 | Seed 17 look / cutoff / F1 | Mean |
| --- | --- | --- | ---: |
| **E0067 EMA (primary)** | 2,795 / 0.58 / 0.9575854 | 2,566 / 0.64 / 0.9576631 | 0.9576243 |
| E0067 raw | 2,836 / 0.51 / 0.9535617 | 2,529 / 0.52 / 0.9544461 | 0.9540039 |
| E0067 EMA, truncated to looks 0–1,440 | 1,365 / 0.61 / 0.9545268 | 1,436 / 0.60 / 0.9532804 | 0.9539036 |
| E0067 raw, truncated | 1,323 / 0.54 / 0.9509863 | 1,414 / 0.57 / 0.9480814 | 0.9495339 |
| E0066 EMA (control, locked) | 2,817 / 0.61 / 0.9557089 | 2,837 / 0.59 / 0.9574747 | 0.9565918 |
| E0066 raw (locked) | 2,697 / 0.54 / 0.9511708 | 2,877 / 0.57 / 0.9545125 | 0.9528416 |

The truncated arms equal E0065's selections exactly (same checkpoint digests, grids equal to E0065's sealed grids).

## Contrasts

| Contrast | Mean | 95% interval | Seed 7 / 17 |
| --- | ---: | --- | --- |
| **EMA − E0066 EMA (primary)** | +0.001032 | [−0.000871, 0.002889] | +0.001877 / +0.000188 |
| Primary, split-half, control re-calibrated | +0.001294 | [−0.000503, 0.003151] | +0.001827 / +0.000762 |
| Primary, split-half, control locked | −0.000217 | [−0.002052, 0.001658] | −0.000332 / −0.000103 |
| Primary, leave-one-out, control re-calibrated | +0.001807 | [−0.000030, 0.003703] | +0.003709 / −0.000094 |
| Primary, leave-one-out, control locked | +0.000474 | [−0.001373, 0.002261] | +0.001877 / −0.000928 |
| Raw − E0066 raw (registered) | +0.001162 | [−0.001327, 0.003655] | +0.002391 / −0.000066 |
| EMA − own raw | +0.003620 | [0.001860, 0.005439] | +0.004024 / +0.003217 |
| Raw matched − shuffled | +0.8220 | [0.8139, 0.8301] | +0.8218 / +0.8221 |

Per graph the primary favours the candidate 40 to 23 (1 tie) on seed 7 and 30 to 31 (3 ties) on seed 17; graph-paired, 35 to 29.

**Descriptive: the second half against E0065** (EMA, each record at its own selected looks and cutoffs).

| Contrast | Mean | 95% interval | Seed 7 / 17 |
| --- | ---: | --- | --- |
| E0067 − E0065 (second half on 12,288 graphs) | +0.003721 | [0.000962, 0.006516] | +0.003059 / +0.004383 |
| E0066 − E0065 (second half on 6,144 graphs; reference) | +0.002688 | [0.000301, 0.005069] | +0.001182 / +0.004194 |

The difference between these two is the primary contrast, +0.001032, unresolved.

**Fragility.** Not applicable: the primary is 4.1 SE below the margin, not within 1 SE. For the record, leave-one-out means range from +0.00075 to +0.00146, and removing the five most favourable graphs gives −0.00013.

## Reading

- **More data in the second half did not resolve a gain.** The registered expectation was 0 to +0.003; the estimate, +0.0010, is inside it, and its interval includes zero. Seed 7 carries almost all of it; seed 17 is level (+0.0002, 30 graphs to 31). Both control-locked threshold diagnostics fall to about zero (−0.0002 and +0.0005), so part of the point estimate is cutoff calibration.
- **The wider pool lowered development NLL on seed 7 and narrowed the measured train–development gap.** Over looks 2,760–2,880, EMA development NLL medians were 29.05 and 28.95, against E0066's 30.69 and 28.71. The EMA training-subset NLL on the first 64 original pool rows rose (27.68 and 28.09, against 26.57 and 26.73), so the training-subset to development gap fell from 4.1 and 2.0 nats to 1.4 and 0.9. Those 64 rows had 2,160 presentations here against 2,880 in E0066, so part of the narrowing is less exposure rather than less over-fitting; the first 64 train-extra-03 rows, after at most one presentation (look 1,441), already sat 5.6 and 4.8 nats below development NLL. Training loss was higher (35.26 and 35.86, against 34.51 and 35.29), with the new rows 0.5–0.6 nats above the original rows. The selected EMA states have development NLL 28.68 (seed 7, against E0066's 30.32) and 28.41 (seed 17, against 28.35). The NLL gain on seed 7 did not become a resolved F1 gain.
- **F1 slopes.** Over looks 2,640–2,880, seed 7's EMA curves were still rising (+0.00018 and +0.00023 per 10,000 updates at cutoffs 0.52 and 0.54, against E0066's −0.00006); seed 17's were flat (−0.00010 and +0.00001 at 0.58 and 0.64, against −0.00008 and +0.00007). The raw curves rose on both seeds (+0.00028 to +0.00036). These slopes are at the fixed curve cutoffs, not the selected ones.
- **Errors.** The true-prefix minus free gap was +0.005918 [0.004562, 0.007386], against E0066's +0.005864; the paired difference is +0.000053 [−0.000735, 0.000913], unresolved (+0.000109 at E0066's cutoffs). Pooled over seeds at the selected cutoffs: 1,214 missed cover links (475 blocked, 739 never proposed), 651 spacelike false proposals, 69 comparable non-cover proposals and 21,828 correct accepts, against E0066's 1,222 (492, 730), 691, 70 and 21,820. These compare different cutoffs; at E0066's cutoffs E0067 has 1,209 missed (483, 726), 668 spacelike and 21,833 correct accepts.
- **Co-adaptation.** At the selected EMA states, zeroing `branch_out` costs 0.81 (seed 7) and 0.47 (seed 17) F1, `second_glob2` 0.39 and 0.64, `second_glob` 0.32 and 0.35, and `branch2_out` 0.24 and 0.44, worse on every graph. As before this measures co-adaptation, not attribution.
- **Clip.** In the resumed segment the clip at 1,000 acted on 214 updates on seed 7 (0.08%, maximum 1,602) and 598 on seed 17 (0.22%, maximum 1,904), against E0066's 164 and 606. None was above 10⁴; all values were finite.

## Checks

All gates passed for both seeds; `all_checks_passed` is true and `qualifies` is false.

- **Loaded state.** E0065's end-state files match the plan and E0065's manifest. The raw state hashes (`c33870dd…`, `94cb3716…`) equal E0065's archived look-1,440 hashes. Raw and EMA development NLL at look 1,440 equal E0065's bitwise. All 31 Adam tensors have 276,480 steps.
- **Stream and resume.** The new stream is seeded `20261215 + seed`; updates 276,481–276,672 equal an independently regenerated stream; pass 1,441 is original orientation. 192 continuous updates and 96 + save/reload + 96 are bitwise equal in raw, EMA, Adam, stream state, permutation, position and final-look NLL.
- **Inherited checks.** Closure and input gate, dual checks (self-dual count 0), full-pool and pool gates, replays of E0066 and E0065 with grids equal to their archives, post-fit identity checks for both seeds. The grid argmax agrees with the calibrated cutoff for all eight selections.
- **Truncation arm.** Reproduces E0065's EMA and raw selections exactly.
- **Ablations.** Every ablation restores exactly (rescore maximum difference 0.0).
- **Consumed manifests.** Every consumed manifest's digest is recorded in the sealed summary; those named in the plan match.
- **Test data.** The pilot test payloads and the A0001 cohort stayed unread (`pilot_test_payloads_or_scores_read: false`).

## Run and deviations

The [plan](plan.md) was pushed at launch commit `5fadf6c` (SHA-256 `3093364420ad312036708c3b62092863b3eccec4e641b71203aea9c07b946020`). A fresh Claude Sonnet 5.5 worker at low effort implemented it, ran the smoke test and preflight, and launched the fits. A second fresh Sonnet worker at low effort ran scoring, analysis and sealing after the fits finished.

| Stage | Time |
| --- | ---: |
| Parallel fits | 15,583 s (15,446 s seed 7, 15,453 s seed 17) |
| Scoring | 123 s |
| Whole run clock | 18,158 s |

The pre-fit projection, multiplied by 1.2, was 22,309 s, against the 42,600 s deadline.

**Deviations.** None is scientific.
- The plan's E0066 raw mean 0.9528417 is a rounding of 0.95284163. The first smoke preflight failed its 5 × 10⁻⁸ equality check, so the tolerance became 10⁻⁷. The per-seed values are asserted exactly against E0066's sealed summary. The failed smoke directory is preserved as `smoke-test-failed-01` (`repair-log.json` R01).
- The global RNG state is restored on resume.
- The smoke test's `analysis-extra.json` lacks its non-evidential marker. It is smoke-only and not evidence.
- The first worker stopped on a tool outage after launching the fits, so a second worker ran scoring and sealing. There was no refit and no source change.

## Archive

The coordinator re-verified `E0067/attempt-01/artifact-manifest.json` under `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`.
- Its SHA-256 is `4757bc3d0c2e57c8c6407694fc1105c7d431b10a90feb976f7f2d545ffaf78f5`.
- It covers 402 artifacts totalling 291,193,936 bytes, all verified.
- Its base and launch commits are both `5fadf6c6e4965687a387824ba4304fd05ec27509`.

| Checkpoint | SHA-256 |
| --- | --- |
| Seed 7 EMA (look 2,795) | `84598bbd30e64e5f1a26257716d9ee78b437b3d1ea47324429c9771bdbfe8cac` |
| Seed 17 EMA (look 2,566) | `75b886628a7cd1bad3a5aea3351cdc7cbed5d5bfdb99e01cdc170c7021162928` |
| Seed 7 raw (look 2,836) | `478c7ec98da7ef1e9ff943dc062b354ca0f5be674d608ac69d1be00e5f587d2f` |
| Seed 17 raw (look 2,529) | `b28ebc4706fe27d053f85bf89d1767831dcea751a866d632e3b139926473f677` |

| Resumable state | Seed 7 | Seed 17 |
| --- | --- | --- |
| Update 414,720 (75%) | `8137e3a1d48888df461d32ba670825c9fd5aee8d836a6cf6d2039f45bec9a2b5` | `b9dbafd6b832e1d861da81555370ec1f99657620739bf82855944b2cc3dfb1f6` |
| Update 483,840 (87.5%) | `ff6298232330f8c6781174e54dcac34c40199363a47dbd6088296d9cbb775810` | `1907d46e8e844e2215a851f86f760bebf5a00dbfa5c036e88bdff67aba0e1a4f` |
| Update 552,960 (end) | `a5be3379f10b48b68dc0d39c759dac886754e92f89a3c533850d6d0697ed0487` | `7b4b60e727a08f8521afbd76e25433538f3c1ed1f7ccd4e859ae5d62aadb0303` |

| Source | SHA-256 |
| --- | --- |
| `run_experiment.py` | `1ec476d59e8b9c7b017c864d25f36b877534034a206806be95ed5a7872f3bcbc` |
| `launch.py` | `d4f0e239b1331c72fb7b15d16d0297f7c7ebb654f7c39846b8883a9e23f6e420` |
| `seal.py` | `bf99e4748887dac802f7ff246ccf108de140df4b41b8bbe24f790c479f7233df` |
| `verify_seal.py` | `eba6655b8a870079d5b2457a103a8690f556de4cb551f7e44984e7a4e327f19b` |
| `analysis_extra.py` | `f1e0f760aeab23652c9d3611f8f500d0009726d7e827152336a1b4ebfa90d60e` |
