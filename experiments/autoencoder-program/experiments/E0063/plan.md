# E0063 gradient clip as an outlier guard (maximum norm 10 → 1,000), on E0058's recipe

## Question and control

Every record since the clip was introduced clips at a maximum norm of 10, and in E0058 that clip was active on all 276,480 updates: the pre-clip norm never fell to 10 (1st percentile 262 and 271, median 435 and 463). So the clip does not guard against outliers. It rescales every gradient to unit-norm-times-10 before Adam, which reweights each update by the inverse of its own norm. Adam is invariant to a constant gradient scale, but not to this per-update reweighting: large-norm batches are shrunk relative to small-norm ones, and the moment estimates see a normalised stream.

From E0058's training traces (not development scores), a maximum norm of 1,000 lies above the 99th percentile (868 and 875) and below the 99.9th (1,294 and 1,292); it would have acted on 1,162 and 1,109 of E0058's updates (0.4%). The rare spikes (maxima 2.5 × 10⁵ and 1.3 × 10⁵) stay guarded.

Does clipping only outliers, at a maximum norm of 1,000 instead of 10, improve free ordered cover-link F1 on E0058's recipe? This is E0063, follow-up 3 of [batch 13](../../proposals/batch-13.md).

**Control.** E0058's EMA states, the incumbent.

**The single factor.** `clip_grad_norm_`'s `max_norm` goes from 10 to 1,000. Same call, same place, same norm type (2), same parameter list. Everything else is E0058's recipe:
- the model (25 tensors) and its initialisation;
- the 6,144-graph pool and its per-seed permutation stream, 1,440 passes of 192 batches of 32;
- duals on even passes, giving each graph 1,440 presentations, 720 per orientation (276,480 × 32 / 6,144 = 1,440);
- constant Adam at 0.002 with zero weight decay and default betas and eps;
- 276,480 updates, a look every 192 updates, 1,441 looks;
- the loss, EMA 0.99 and the scoring rules.

**Declared in advance.** Adam's first step is nearly scale-invariant (the first moment over the root of the second is the sign of the gradient, up to eps), so the update-1 step should be almost the same as E0058's even though the clipped gradient is about 40 times larger. The runs diverge from update 2 onward as the per-update reweighting differs. Adam's eps (1e-8) matters less with larger gradients; this is part of the factor.

## Primary rule

The EMA-primary amendment applies.

**Candidate.** The EMA state at its earliest EMA development-NLL minimum over all 1,441 looks, its cutoff calibrated on 0.01–0.99, ties toward the lowest.

**Control.** E0058 EMA, locked:

| Seed | Checkpoint SHA-256 | Look | Cutoff | F1 |
| --- | --- | ---: | ---: | ---: |
| 7 | `512b18fcfb839a07d636dfed1cc43c5fd8f8f8521851e0be3d301124787d939b` | 1439 | 0.52 | 0.9501421 |
| 17 | `2d8ff0ef8d9aaf8f1173e87af380868fef960845b178d06e0a4904d141d10ba0` | 1376 | 0.58 | 0.9505489 |

The mean is 0.9503455.

**Registered secondary.** E0063 raw minus E0058 raw at its locked values: seed 7 at look 1360, cutoff 0.54 (`26a2b337055e58591ce20ff4e9a5a43040b8c75a82f4ff609a324d356a038fd9`); seed 17 at look 1305, cutoff 0.54 (`10f0cf699a54d8eb8bee4fd14ce67843cb303c7df57699c3023ce7f9c27da2cc`). The raw mean is 0.9465153.

## Inputs and ownership

- **Checkout.** The ordinary local QuantumGrav checkout on `autoencoder-audit-fixes`. Record the launch commit and this plan's SHA-256. Create no worktree and switch no branch.
- **Worker.** Claude Sonnet 5.5 at low effort. Reload `AGENTS_claude.md` and `guidelines_claude.md`.
- **Ownership.** The worker owns new source under `experiments/autoencoder-program/experiments/E0063/`. The coordinator owns Git and the ledger. Never stage, move or delete `analysis/`.
- **Reference code.** Build from E0058's `run_experiment.py` (SHA-256 `7fda825dc87c72089daad0765402c6d5677cbd59d122b8a9a3ed466f8f269e8a`) with its `launch.py`, `seal.py` and `verify_seal.py`; E0058 already has the gradient-norm and clip logging and the numerical-failure writer. Change only the clip value, the control (E0058, built in memory with E0058's sealed runner), the labels and the descriptive outputs below. E0062's runner (`8e4542ed72f31b08168c90c8c482599eacbebfe18363ca3dd090ecff268e90c2`) has the manifest-listing check, the time-projection gate and the curve at E0058's archived cutoffs; port those, but not its second global block. Generate no data; keep historical sources and archives read-only.
- **Locked manifests.** Verify these against their recorded digests. Every other manifest E0058's runner consumes must also be verified against its digest as recorded in that record's `result.md` (or, for B0000 and the train-extra data, where E0061's and E0062's reports found them); list each one in the report. If any consumed manifest has no recorded digest, stop and report.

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

As in [batch 13](../../proposals/batch-13.md): the training-subset NLL (raw and EMA, first 64 pool rows, original orientation, every 12th look and at the selected looks); the resumable end state per seed; the resume-equality gate in preflight (192 continuous updates against 96 + 96 with a save and reload), at the new clip. If the primary lands within 1 SE of the 0.005 margin, report the jackknife minimum, leave-k-out (k = 1, 2, 3, 5), per-seed intervals, both cross-fit conventions and the median-unbiased conditional estimate.

## Ordered execution and gates

1. **Storage and provenance.** Check the mount (distinct device, ≥ 1 GiB free, write probe inside `E0063/attempt-01/`). Set every `experiment_id` to E0063 before the first launch. Scan the copied sources for stale E0058 or E0062 labels, for any `glob2` or `branch2` code, and for any remaining hard-coded clip value of 10 in the training path. Save launch snapshots, hashes, environment and command lines. Preserve every failed launch directory. If this plan is inconsistent or impossible as written, **stop before launch and report.**
2. **Smoke test.** The complete path at a tiny budget in `smoke-test/`, marked `"non_evidential": true`.
3. **Preflight.**
   - **Start identity against E0058,** built with E0058's sealed runner, all bitwise: the model state and frozen decoder, the encoder output, the development residual matrix, look-0 raw and EMA NLL, the look-0 state hash against E0058's archive, and the global RNG state.
   - **Optimizer.** One Adam group of exactly 25 tensors at 0.002 with zero weight decay; the clip's `max_norm` is 1,000.
   - **Update 1.** The pre-clip gradients of all 25 tensors and the loss vector are bitwise equal to E0058's rebuilt in memory. Log the pre-clip norm and both clip coefficients (E0058's at 10; E0063's at 1,000, which is 1 if the norm is at most 1,000). Report each tensor's update-1 step-norm ratio to E0058's (expected close to 1, see above) and the maximum absolute parameter difference after update 1. The divergence is declared.
   - **Batches.** The batches and orientation of the first 192 updates equal E0058's archived trace. E0058 rebuilt for 192 updates reproduces its archived look-1 hash and NLLs.
   - **Inherited checks:** frozen tensors, closure and input gates; perturb-and-restore on all 25 parameters; replay of E0058 raw and EMA at their locked cutoffs with grids equal to the archive.
   - **Resume-equality gate.**
   - **Time projection.** The clip value does not change the cost per update; E0058 took about 10,400 s per seed. Stop and report before the real fit if the projection exceeds 42,600 s.
   - Halt on any unresolved gate.
4. **Fit.** Each seed once, continuously, 276,480 Adam calls, validating every 192 updates for 1,441 looks. Write every fit output before any post-fit assertion. **Numerical instability is a valid failure of the factor:** log any non-finite loss, gradient or parameter, write the numerical-failure record, seal and report; do not retry. Save the EMA and raw states at the selected looks and the resumable end state.
   - **Post-fit checks:** the full trace and orientation log equal E0058's archive; 1,440 passes, 720 presentations per orientation; every parameter took 276,480 steps at a constant 0.002 with zero decay and `max_norm` 1,000; the decoder stayed bitwise frozen.
   - **Descriptive outputs:** free F1 every 6th look, raw and EMA, at E0058's archived curve cutoffs, 0.54 and 0.64; training loss and development NLL per look; the training-subset NLL; the pre-clip gradient norm per update (as E0058's `pre_clip_grad_norms.json`) and, per look, its median and maximum, the count above 10⁴, and the **clip-active fraction** (updates with norm above 1,000); norms of `branch_out`, `first_glob`, `second_glob`, `second_wide` and the third pass every 12th look.
   - Expect about 3 hours. Stay alive with a blocking foreground loop until the fit ends, then score and seal yourself. No retry without a coordinator decision.
5. **Select and score.** Primary EMA and secondary raw selections over all 1,441 looks; score E0058 EMA and raw at their locked cutoffs; callback equivalence, target substitution, cyclic shuffle and cover validity.
   - **Diagnostics** (E0051's definitions) on the selected EMA states: the free versus true-prefix gap against E0058's, paired, and the error taxonomy.
6. **Analyse and seal.**
   - **Primary.** E0063 EMA minus E0058 EMA: graph-paired seed means, 10,000 bootstrap resamples with `default_rng(20261202)`, seed deltas, and the count of graphs favouring the candidate.
   - **Secondaries:** raw minus E0058 raw (registered); EMA minus own raw, against E0058's own EMA minus raw; raw matched minus shuffled.
   - **Threshold diagnostics.** Split-half (`default_rng(20261204)`) and leave-one-out, both conventions, for the primary and the raw secondary.
   - **Curves and NLL.** Raw and EMA development NLL, training loss and training-subset NLL medians over looks 300–360, 660–720 and 1,320–1,440, against E0058's; per-seed minima and looks; F1 slopes over looks 960–1,440 and 1,200–1,440 at 0.54 and 0.64, against E0058's; the pre-clip norm distribution (percentiles 1, 50, 90, 99, 99.9 and the maximum) against E0058's.
   - **Seal.** Sealer stdout outside the manifest; `base_commit` and `launch_commit` in the manifest; checkpoint SHA-256s listed; seal and read back.
   - **Report.** Commands, paths, digests, runtime, bytes, every gate, all contrasts, the diagnostics, deviations and the first unresolved failure. Send it once and leave no background watchers.

## Counting

Promote only if the primary EMA gain is at least 0.005, both seeds favour the candidate, and the paired interval's lower bound is positive. Promotion resets the count to zero; any other valid completion, a numerically unstable fit included, raises it from four to five. A non-promoted result with a positive mean and both seeds positive enters E0065's set Q, which now holds E0061's second pair-scorer branch and E0062's second global block.
