# E0068 second-half rate 0.001, resumed from E0065's end state

**Decision: not promoted; valid completion.** Halving the Adam rate from 0.002 to 0.001 for updates 276,481–552,960, on E0066's stream from E0065's end state, raised mean development free ordered cover-link F1 on the EMA primary arm from 0.9565918 (E0066) to 0.9591388.

- The paired gain was **+0.002547**, with a 95% interval of [0.000700, 0.004398]: resolved, but below the margin.
- Both seeds were positive: +0.002827 for seed 7 and +0.002267 for seed 17.
- The gain is 2.6 bootstrap SE below the 0.005 margin, so E0068 is not promoted. The count of consecutive valid non-improvements rises from one to two.
- The mean is positive and both seeds are positive, so under batch 14's closing rule E0068 enters E0070's set Q14, which now holds two factors (E0067 and E0068).

The coordinator re-verified the manifest (539 artifacts, none bad) and recomputed the primary from the sealed grids with the bootstrap `default_rng(20261202)`; it reproduced exactly, and the replayed E0066 control equals its archive. The selections (EMA looks 2,777 and 2,842) are the earliest EMA-NLL minima of this record's own curves, and both lie in looks 1,441–2,880.

| Arm | Seed 7 look / cutoff / F1 | Seed 17 look / cutoff / F1 | Mean |
| --- | --- | --- | ---: |
| **E0068 EMA (primary)** | 2,777 / 0.65 / 0.9585363 | 2,842 / 0.63 / 0.9597414 | 0.9591388 |
| E0068 raw | 2,749 / 0.57 / 0.9559220 | 2,789 / 0.52 / 0.9583793 | 0.9571507 |
| E0068 EMA, truncated to looks 0–1,440 | 1,365 / 0.61 / 0.9545268 | 1,436 / 0.60 / 0.9532804 | 0.9539036 |
| E0068 raw, truncated | 1,323 / 0.54 / 0.9509863 | 1,414 / 0.57 / 0.9480814 | 0.9495339 |
| E0066 EMA (control, locked) | 2,817 / 0.61 / 0.9557089 | 2,837 / 0.59 / 0.9574747 | 0.9565918 |
| E0066 raw (locked) | 2,697 / 0.54 / 0.9511708 | 2,877 / 0.57 / 0.9545125 | 0.9528416 |

The truncated arms equal E0065's selections exactly (same checkpoint digests, grids equal to E0065's sealed grids).

## Contrasts

| Contrast | Mean | 95% interval | Seed 7 / 17 |
| --- | ---: | --- | --- |
| **EMA − E0066 EMA (primary)** | +0.002547 | [0.000700, 0.004398] | +0.002827 / +0.002267 |
| Primary, split-half, control re-calibrated | +0.003647 | [0.001587, 0.005751] | +0.004530 / +0.002763 |
| Primary, split-half, control locked | +0.002135 | [0.000264, 0.004019] | +0.002372 / +0.001898 |
| Primary, leave-one-out, control re-calibrated | +0.003880 | [0.001928, 0.005861] | +0.004660 / +0.003101 |
| Primary, leave-one-out, control locked | +0.002547 | [0.000700, 0.004398] | +0.002827 / +0.002267 |
| Raw − E0066 raw (registered) | +0.004309 | [0.002112, 0.006459] | +0.004751 / +0.003867 |
| EMA − own raw | +0.001988 | [0.000380, 0.003662] | +0.002614 / +0.001362 |
| E0066 EMA − own raw (reference) | +0.003750 | [0.002073, 0.005460] | +0.004538 / +0.002962 |
| Raw matched − shuffled | +0.8251 | [0.8166, 0.8336] | +0.8236 / +0.8266 |

Per graph the primary favours the candidate 35 to 28 (1 tie) on seed 7 and 34 to 27 (3 ties) on seed 17; graph-paired, 35 to 29. The raw secondary favours the candidate 38 to 26, graph-paired. Every threshold diagnostic stays positive with its interval above zero; the leave-one-out cutoffs for the candidate equal the full-data ones, so the control-locked leave-one-out row equals the primary.

**Descriptive: the second half against E0065** (EMA, each record at its own selected looks and cutoffs).

| Contrast | Mean | 95% interval | Seed 7 / 17 |
| --- | ---: | --- | --- |
| E0068 − E0065 (second half at rate 0.001) | +0.005235 | [0.002862, 0.007668] | +0.004010 / +0.006461 |
| E0066 − E0065 (second half at rate 0.002; reference) | +0.002688 | [0.000301, 0.005069] | +0.001182 / +0.004194 |

The difference between these two is the primary contrast, +0.002547, resolved. The E0068 − E0065 contrast is descriptive and is not a promotion input.

**Fragility.** Not applicable: the primary is 2.6 SE below the margin, not within 1 SE. The block was computed anyway and is in `analysis-extra.json`.

## Reading

- **The lower second-half rate helped, more than registered.** The expectation was −0.002 to +0.002; the estimate, +0.0025, is just above it and resolved, with both seeds and every threshold diagnostic positive. The control-locked diagnostics (+0.0021 and +0.0025) stay close to the primary, so little of it is cutoff calibration.
- **The gain is consistent with less iterate noise, though not only that.** The EMA arm, which already averages iterate noise, also gained, and training loss fell by 3.2–3.5 nats (next bullet), so better optimisation at the lower rate contributes too; this record does not separate the two. The raw arm gained more (+0.0043) than the EMA arm, and EMA − own raw fell from E0066's +0.0038 to +0.0020 (both resolved; the difference between them is not tested). Over looks 2,760–2,880 the raw development NLL medians were 32.15 and 31.26, against E0066's 34.90 and 32.97, and the EMA medians 29.35 and 28.30, against 30.69 and 28.71: the raw−EMA NLL gap narrowed from about 4.2 nats to about 2.9. The selected EMA states have development NLL 29.01 (seed 7, against E0066's 30.32) and 28.00 (seed 17, against 28.35).
- **It fits the training rows more, and the train–development gap widened a little.** Training loss medians were 31.06 and 32.09, against 34.51 and 35.29. The EMA training-subset NLL on the first 64 original pool rows fell to 24.88 and 25.48 (against 26.57 and 26.73), so the training-subset to development EMA gap rose from 4.1 and 2.0 nats to 4.5 and 2.8. This is the opposite of E0067's wider pool, which narrowed the gap.
- **F1 slopes.** Over looks 2,640–2,880, seed 7's EMA curves were still rising (+0.00012 and +0.00007 per 10,000 updates at cutoffs 0.52 and 0.54, against E0066's −0.00006); seed 17's were flat (−0.00001 and +0.00004 at 0.58 and 0.64, against −0.00008 and +0.00007). These slopes are at the fixed curve cutoffs, not the selected ones.
- **Errors.** At the selected cutoffs the true-prefix minus free gap was +0.004924 [0.003756, 0.006181], against E0066's +0.005864; the paired difference is −0.000940 [−0.001606, −0.000263], resolved. At E0066's cutoffs it is −0.000303 [−0.001189, 0.000601], unresolved, so the narrower gap is largely the higher selected cutoffs. Pooled over seeds at the selected cutoffs: 1,195 missed cover links (416 blocked, 779 never proposed), 606 spacelike false proposals, 63 comparable non-cover proposals and 21,847 correct accepts, against E0066's 1,222 (492, 730), 691, 70 and 21,820. These compare different cutoffs (0.65 and 0.63 against 0.61 and 0.59); at E0066's cutoffs E0068 has 1,166 missed (468, 698), 671 spacelike, 61 comparable non-cover and 21,876 correct accepts.
- **Co-adaptation.** At the selected EMA states, zeroing `branch_out` costs 0.74 (seed 7) and 0.42 (seed 17) F1, `second_glob2` 0.40 and 0.69, `second_glob` 0.37 and 0.42, and `branch2_out` 0.20 and 0.51, worse on every graph. As before this measures co-adaptation, not attribution.
- **Clip.** In the resumed segment the pre-clip gradient norm had medians 460 (seed 7) and 517 (seed 17), against 423 and 473 in E0066's same segment (401 and 440 over E0065's first half). The clip at 1,000 acted on 693 updates on seed 7 (0.25%, maximum 2,318) and 2,810 on seed 17 (1.02%, maximum 2,193), against E0066's 164 and 606. None was above 10⁴; all values were finite. At the lower rate the gradient norms grew, so the clip acted more often; it remains a small fraction of updates.
- **Next.** Q14 now holds E0067 (wider second-half pool) and E0068 (lower second-half rate). Both act only after update 276,480, so batch 14's closing rule makes E0070 one second-half branch from E0065's end state combining them. E0069 (rate warm start) runs first; E0066's interaction was −0.0004, unresolved, so the third-branch replacement does not apply.

## Checks

All gates passed for both seeds; `all_checks_passed` is true and `qualifies` is false.

- **Loaded state.** E0065's end-state files match the plan and E0065's manifest. The raw state hashes (`c33870dd…`, `94cb3716…`) equal E0065's archived look-1,440 hashes. Raw and EMA development NLL at look 1,440 equal E0065's bitwise. All 31 Adam tensors have 276,480 steps; the loaded group has `lr` 0.002, set to 0.001 after loading.
- **First-update ratio.** From the loaded state, update 276,481 at 0.001 and at 0.002 gives bitwise-equal Adam moments and step counts. The parameter change at 0.001 is half that at 0.002 within relative 10⁻⁵ plus one float32 ulp of the parameter (see deviations); the worst element uses 0.499 of that bound. The maximum relative L2 deviation per tensor is 8.6 × 10⁻⁴ (seed 7) and 3.5 × 10⁻⁴ (seed 17), from float32 rounding of the add.
- **Stream and resume.** Updates 276,481–276,672 equal E0066's and E0059's archived traces; pass 1,441 is original orientation. 192 continuous updates and 96 + save/reload + 96 at 0.001 are bitwise equal in raw, EMA, Adam state including `lr`, stream state, permutation, position and next-batch indices. After the fit, the trace and orientation logs of updates 276,481–552,960 equal E0066's archived files; every tensor has 552,960 Adam steps and the optimizer log shows `lr` 0.001 on all 276,480 second-half updates.
- **Inherited checks.** Closure and input gate, dual checks (self-dual count 0), full-pool and pool gates, replays of E0066 and E0065 with grids equal to their archives, post-fit identity checks for both seeds. The grid argmax agrees with the calibrated cutoff for all eight selections.
- **Truncation arm.** Reproduces E0065's EMA and raw selections exactly.
- **Ablations.** Every ablation restores exactly (rescore maximum difference 0.0).
- **Consumed manifests.** All 26 consumed manifest digests equal the runner constants and are recorded in the owning records' results or earlier plans (`manifest-digest-check.json`); those named in the plan match.
- **Test data.** The pilot test payloads and the A0001 cohort stayed unread (`pilot_test_payloads_or_scores_read: false`).
- **Order.** The plan was committed at 14:09Z; the first smoke run started at 14:17Z.

## Run and deviations

The [plan](plan.md) was pushed at launch commit `35036d6` (SHA-256 `ebadf28869672d6cdbc872f0b402d3c3c098571768b094d092d07864729d40c0`). A fresh Claude Sonnet 5.5 worker at low effort implemented it, ran the smoke test and preflight, and launched the detached `pipeline.py`, which ran the fits, scoring, analysis, report and seal unattended.

| Stage | Time |
| --- | ---: |
| Preflight | 168 s |
| Parallel fits | 15,864 s |
| Scoring | 102 s |
| Whole run clock | 16,162 s |

The pre-fit projection, multiplied by 1.2, was 34,821 s (smoke-based, which includes start-up; the preflight-based value was 16,348 s), against the 42,600 s deadline.

**Deviations.** None is scientific (`scientific_protocol_deviations` is empty).
- The plan's first-update ratio tolerance, "relative 10⁻⁵", cannot hold per tensor because the float32 parameter add rounds. The gate used relative 10⁻⁵ plus one float32 ulp of the parameter, with the moments required bitwise equal.
- The first smoke run failed a smoke-only identity check (its 4-pass orientation file was compared with E0066's 1,440-pass file). The smoke comparison became a prefix comparison; the real-run check (exact equality) is unchanged. The failed smoke directory is preserved as `smoke-test-failed-01` (`repair-log.json`).
- `seal.py` gained `--failed` and `--smoke`. `pipeline-status.json` and `pipeline.log` are excluded from the sealed manifest because they change after sealing.
- HEAD moved from the launch commit to `2a4a78c` during the run (coordinator state commits only); `launch.json` records both.
- Like E0066's, this runner does not restore the global RNG state on resume, although the plan says it loads it. The resume gate's raw, EMA and Adam states were bitwise equal with unequal global RNG states, so the global RNG does not steer the parameters (batch-14 review).

## Archive

The coordinator re-verified `E0068/attempt-01/artifact-manifest.json` under `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`.
- Its SHA-256 is `2674df0f5c26497f30d5fade000a525631e895e4b157ee15a450e0cbc6be505b`.
- It covers 539 artifacts totalling 291,527,649 bytes, all verified.
- Its base and launch commits are both `35036d6128e0375f626be1190c1ad6c20d6d061d`.

| Checkpoint | SHA-256 |
| --- | --- |
| Seed 7 EMA (look 2,777) | `ff3416c980c38bd825b1b81ae2d562bbc8ce2df50210fa592b420fd6556dea6c` |
| Seed 17 EMA (look 2,842) | `f4994bf80360994ede599165531264a811d8e4d03aafeee7c8154605ebed0a86` |
| Seed 7 raw (look 2,749) | `109433cde41be28d5412278e2931b03b5ad4884a587272ed3a21817565dbb454` |
| Seed 17 raw (look 2,789) | `472d52bfe7d6c61dcd5b603c0354be8dea88e1fec3d387f1caba536fa27e7d75` |

| Resumable state | Seed 7 | Seed 17 |
| --- | --- | --- |
| Update 414,720 (75%) | `e775d6b32705e90e3e655d06f2217b0aa24d9c528691934655ef67160c10c272` | `fa2100c55e9b26d650796d80ed31642ecbed31e354069c979e9cae9b1ff58084` |
| Update 483,840 (87.5%) | `3ac408309144668d30d14194639bbc1f60f6fb7f75441cc5a9a3183d6fe79e28` | `6bf1e1577368ba0f19cd24aeba9ebf6c6d26016e85f9824767b131aa8baf5126` |
| Update 552,960 (end) | `321ed60bfe9b704709e388bddb27cab4e2be21075af333fef34e7f67481fac68` | `f228216fd570d7dec5d8e0d8b1cd015158984eb3e78396a5658227d9dcbdeaa3` |

| Source | SHA-256 |
| --- | --- |
| `run_experiment.py` | `66e7f3beabaeb886f70ca6794a40e4f3aa675eb4b0f8503d11cd8e7949f9b2c1` |
| `launch.py` | `e746c89afb58d6ccc5cc179f41db6859416d0f09f556b7c07d3b5be4ddfcf574` |
| `seal.py` | `63738481a174d42e889b2ab94ef7bceca09d48e626a29758196d2a6a3f1d2b90` |
| `verify_seal.py` | `94b57beb4298f99e92fb20c4f050afbb0327f4e9723cd43b9290c98f4df6900e` |
| `analysis_extra.py` | `070efc22dc4058d2783cec2998776084d9500118373e9bc2ecf00f7653f92552` |
| `pipeline.py` | `9ab06da59de7cd59b853b5008d0f08a88322eb25c3336fd6b1f010578dc06078` |
| `build_runner.py` | `22cdf34a0fa85794b2a7e456adf4f615946452bd850c260b8e46662662be4a6b` |
| `check_digests.py` | `ac445151e826a2b5f141c58b02f14f2cdac8d5fe272027a109fe34fd98880109` |
