# E0064 constant learning rate 0.004 on E0058's recipe

## Question and control

E0053 doubled the constant Adam rate from 0.001 to 0.002 on E0051's recipe and gained +0.0026 with split seeds; E0058 repeated the doubling on E0055's recipe and was promoted at +0.005473 [0.002190, 0.008697], narrowly (the batch-12 review put the conditional estimate near +0.002). The clip at 10 is active on every update, so with Adam's normalisation the step size scales with the rate. EMA over raw rose with the rate (+0.0044 in E0053, +0.0038 in E0058), and E0063 showed the averaging absorbs more noise when the iterates are noisier.

Does a constant Adam rate of 0.004, instead of 0.002, improve free ordered cover-link F1 on E0058's recipe? This is E0064, follow-up 4 of [batch 13](../../proposals/batch-13.md). It tests whether the rate lever is exhausted.

**Control.** E0058's EMA states, the incumbent.

**The single factor.** Adam's learning rate goes from 0.002 to 0.004, constant, in the single group of 25 tensors. Everything else is E0058's recipe:
- the model (25 tensors) and its initialisation;
- the 6,144-graph pool and its per-seed permutation stream, 1,440 passes of 192 batches of 32;
- duals on even passes, giving each graph 1,440 presentations, 720 per orientation (276,480 × 32 / 6,144 = 1,440);
- no weight decay, clip 10, default betas and eps;
- 276,480 updates, a look every 192 updates, 1,441 looks;
- the loss, EMA 0.99 and the scoring rules.

The clip stays at 10: E0063's factor is not carried, because it was not promoted.

## Primary rule

The EMA-primary amendment applies.

**Candidate.** The EMA state at its earliest EMA development-NLL minimum over all 1,441 looks, its cutoff calibrated on 0.01–0.99, ties toward the lowest.

**Control.** E0058 EMA, locked:

| Seed | Checkpoint SHA-256 | Look | Cutoff | F1 |
| --- | --- | ---: | ---: | ---: |
| 7 | `512b18fcfb839a07d636dfed1cc43c5fd8f8f8521851e0be3d301124787d939b` | 1439 | 0.52 | 0.9501421 |
| 17 | `2d8ff0ef8d9aaf8f1173e87af380868fef960845b178d06e0a4904d141d10ba0` | 1376 | 0.58 | 0.9505489 |

The mean is 0.9503455.

**Registered secondary.** E0064 raw minus E0058 raw at its locked values: seed 7 at look 1360, cutoff 0.54 (`26a2b337055e58591ce20ff4e9a5a43040b8c75a82f4ff609a324d356a038fd9`); seed 17 at look 1305, cutoff 0.54 (`10f0cf699a54d8eb8bee4fd14ce67843cb303c7df57699c3023ce7f9c27da2cc`). The raw mean is 0.9465153.

**Descriptive.** The rate curve across three primary contrasts at matched recipes: E0053 (0.001 → 0.002 on E0051's recipe, +0.002566), E0058 (0.001 → 0.002 on E0055's, +0.005473) and this record (0.002 → 0.004 on E0058's). Report it as a comparison of contrasts, not as a new test.

## Inputs and ownership

- **Checkout.** The ordinary local QuantumGrav checkout on `autoencoder-audit-fixes`. Record the launch commit and this plan's SHA-256. Create no worktree and switch no branch.
- **Worker.** Claude Sonnet 5.5 at low effort. Reload `AGENTS_claude.md` and `guidelines_claude.md`.
- **Ownership.** The worker owns new source under `experiments/autoencoder-program/experiments/E0064/`. The coordinator owns Git and the ledger. Never stage, move or delete `analysis/`.
- **Reference code.** Build from E0058's `run_experiment.py` (SHA-256 `7fda825dc87c72089daad0765402c6d5677cbd59d122b8a9a3ed466f8f269e8a`) with its `launch.py`, `seal.py` and `verify_seal.py`. E0058's runner already has the rate-change gates (update-1 gradient equality, the step-norm ratio, gradient-norm and clip logging, the numerical-failure writer); keep them, with the ratio's expected value now 2 against E0058. E0063's runner (`17d0ce8f322647f804e762b786a18934cf62da413d16d1df17e5017b1a70853f`) is E0058's model with the current gate infrastructure (manifest listing, time-projection gate, curve at E0058's archived cutoffs, E0058 as in-memory control); it is the simplest base, with the clip restored to 10 and the rate set to 0.004. Change only the rate, the labels and the descriptive outputs below. Generate no data; keep historical sources and archives read-only.
- **Locked manifests.** Verify these against their recorded digests. Every other manifest E0058's runner consumes must also be verified against its digest as recorded in that record's `result.md` (or, for B0000 and the train-extra data, where E0061–E0063's reports found them); list each one in the report. If any consumed manifest has no recorded digest, stop and report.

  | Manifest | SHA-256 |
  | --- | --- |
  | `E0058/attempt-01/artifact-manifest.json` | `e1a71f2d3fca22787b4a22c00dbedb37a470cee55d2a0b253a9fda0397c1ea94` |
  | `E0057/attempt-01/artifact-manifest.json` | `d229c61718024f66c5a0d63aae6a26dc2199e3076944f15baffc370d211ab4c2` |
  | `E0056/attempt-01/artifact-manifest.json` | `af2b6e2fce80fb0f2f7991ccc9573e0bc18716f49fd301972054f10c79515961` |
  | `E0055/attempt-01/artifact-manifest.json` | `c188ffecf0f2e8e7f2f5cf3f27be5a5280e041b50e762b9c54adc2ed2aa8e827` |
  | `E0053/attempt-01/artifact-manifest.json` | `2bf7c47385b6a99ec37ad0504c2a6807fe74103adbaac52a6b4c37bc064ba6ed` |

- **Grid layout.** E0058's grids are 64 × 99; E0055's are 99 × 64. Orient by shape. Save this record's grids as 64 × 99.
- **Run setup.** Deterministic CPU, one thread per seed, the two seeds as parallel processes. The same 64 development recipients in exact order. Keep the historical test payloads, their metrics and the A0001 cohort unread.

## Standing additions

As in [batch 13](../../proposals/batch-13.md): the training-subset NLL (raw and EMA, first 64 pool rows, original orientation, every 12th look and at the selected looks); the resumable end state per seed; the resume-equality gate in preflight (192 continuous updates against 96 + 96 with a save and reload), at the new rate. If the primary lands within 1 SE of the 0.005 margin, report the jackknife minimum, leave-k-out (k = 1, 2, 3, 5), per-seed intervals, both cross-fit conventions and the median-unbiased conditional estimate.

## Ordered execution and gates

1. **Storage and provenance.** Check the mount (distinct device, ≥ 1 GiB free, write probe inside `E0064/attempt-01/`). Set every `experiment_id` to E0064 before the first launch. Scan the copied sources for stale E0058 or E0063 labels, for any `glob2` or `branch2` code, for any clip value other than 10 in the training path, and for any remaining hard-coded 0.002 rate in the training path. Save launch snapshots, hashes, environment and command lines. Preserve every failed launch directory. If this plan is inconsistent or impossible as written, **stop before launch and report.**
2. **Smoke test.** The complete path at a tiny budget in `smoke-test/`, marked `"non_evidential": true`.
3. **Preflight.**
   - **Start identity against E0058,** built with E0058's sealed runner, all bitwise: the model state and frozen decoder, the encoder output, the development residual matrix, look-0 raw and EMA NLL, the look-0 state hash against E0058's archive, and the global RNG state.
   - **Optimizer.** One Adam group of exactly 25 tensors with `lr` equal to 0.004 and zero weight decay; clip `max_norm` 10.
   - **Update 1.** The pre-clip and post-clip gradients of all 25 tensors and the loss vector are bitwise equal to E0058's rebuilt in memory, because the rate does not enter them; log the pre-clip norm and clip coefficient. Report each tensor's update-1 step-norm ratio to E0058's; it is expected to be 2 up to float rounding. The parameters after update 1 differ; this divergence is declared.
   - **Batches.** The batches and orientation of the first 192 updates equal E0058's archived trace. E0058 rebuilt for 192 updates reproduces its archived look-1 hash and NLLs.
   - **Inherited checks:** frozen tensors, closure and input gates; perturb-and-restore on all 25 parameters; replay of E0058 raw and EMA at their locked cutoffs with grids equal to the archive.
   - **Resume-equality gate.**
   - **Time projection.** The rate does not change the cost per update; E0058 took about 10,400 s per seed. Stop and report before the real fit if the projection exceeds 42,600 s.
   - Halt on any unresolved gate.
4. **Fit.** Each seed once, continuously, 276,480 Adam calls, validating every 192 updates for 1,441 looks. Write every fit output before any post-fit assertion. **Numerical instability is a valid failure of the factor:** log any non-finite loss, gradient or parameter, write the numerical-failure record, seal and report; do not retry. Save the EMA and raw states at the selected looks and the resumable end state.
   - **Post-fit checks:** the full trace and orientation log equal E0058's archive; 1,440 passes, 720 presentations per orientation; every parameter took 276,480 steps at a constant 0.004 with zero decay; the decoder stayed bitwise frozen.
   - **Descriptive outputs:** free F1 every 6th look, raw and EMA, at E0058's archived curve cutoffs, 0.54 and 0.64; training loss and development NLL per look; the training-subset NLL; the pre-clip gradient norm per update and, per look, its median, maximum and count above 10⁴; norms of `branch_out`, `first_glob`, `second_glob`, `second_wide` and the third pass every 12th look.
   - Expect about 3 hours. Stay alive with a blocking foreground loop until the fit ends, then score and seal yourself. No retry without a coordinator decision.
5. **Select and score.** Primary EMA and secondary raw selections over all 1,441 looks; score E0058 EMA and raw at their locked cutoffs; callback equivalence, target substitution, cyclic shuffle and cover validity.
   - **Diagnostics** (E0051's definitions) on the selected EMA states: the free versus true-prefix gap against E0058's, paired, and the error taxonomy.
6. **Analyse and seal.**
   - **Primary.** E0064 EMA minus E0058 EMA: graph-paired seed means, 10,000 bootstrap resamples with `default_rng(20261202)`, seed deltas, and the count of graphs favouring the candidate.
   - **Secondaries:** raw minus E0058 raw (registered); EMA minus own raw, against E0058's own EMA minus raw; raw matched minus shuffled.
   - **Threshold diagnostics.** Split-half (`default_rng(20261204)`) and leave-one-out, both conventions, for the primary and the raw secondary.
   - **Curves and NLL.** Raw and EMA development NLL, training loss and training-subset NLL medians over looks 300–360, 660–720 and 1,320–1,440, against E0058's; per-seed minima and looks; F1 slopes over looks 960–1,440 and 1,200–1,440 at 0.54 and 0.64, against E0058's; the pre-clip norm distribution (percentiles 1, 50, 90, 99, 99.9 and the maximum) against E0058's.
   - **Seal.** Sealer stdout outside the manifest; `base_commit` and `launch_commit` in the manifest; checkpoint SHA-256s listed; seal and read back.
   - **Report.** Commands, paths, digests, runtime, bytes, every gate, all contrasts, the diagnostics, deviations and the first unresolved failure. Send it once and leave no background watchers.

## Counting

Promote only if the primary EMA gain is at least 0.005, both seeds favour the candidate, and the paired interval's lower bound is positive. Promotion resets the count to zero; any other valid completion, a numerically unstable fit included, raises it from five to six. A non-promoted result with a positive mean and both seeds positive enters E0065's set Q, which now holds E0061's second pair-scorer branch, E0062's second global block and E0063's outlier-guard clip.
