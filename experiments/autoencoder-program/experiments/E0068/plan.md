# E0068 second-half rate 0.001, resumed from E0065's sealed end state

## Question and control

E0066 resumed E0065's end state for updates 276,481–552,960 at the constant rate 0.002 and was promoted at +0.006246. Over its last looks the EMA F1 curves were nearly flat (seed 7 −0.00006 per 10,000 updates over looks 2,640–2,880), while the EMA arm stayed +0.003750 above its own raw arm, so the raw iterates remain noisy at 0.002. E0064 showed that raising the constant rate to 0.004 hurts (−0.002479); a lower rate has not been tried at this budget. E0043's second-half linear decay was a valid non-improvement on a much smaller recipe.

Does halving the Adam rate to 0.001 for the second half (updates 276,481–552,960), on E0066's stream, improve free ordered cover-link F1 over the incumbent? This is E0068, follow-up 3 of [batch 14](../../proposals/batch-14.md).

**Control and matched reference.** E0066's EMA states, the incumbent. E0066 is also the matched reference: same start state (E0065's end state), same recipe, same batch stream, same number of updates and looks. Only the rate in the second half differs.

**The factor, relative to the incumbent.** The Adam rate is 0.001 instead of 0.002 for updates 276,481–552,960. At update 276,481 the step ratio to E0066 is exactly 0.5 (same moments, same gradient). Nothing else changes.

**How it is run.** Load E0065's resumable end state (update 276,480, look 1,440), exactly as E0066 did: raw and EMA parameters, Adam state (moments and step counts), the batch-order generator, its pass position and the global RNG state. After `optimizer.load_state_dict(...)`, set the single param group's `lr` to 0.001 (loading restores 0.002; E0066's runner line 366 is where this happens). Continue for 276,480 updates, 276,481–552,960, with looks 1,441–2,880 every 192 updates. Looks 0–1,440 are E0065's sealed record, referenced by digest, not recomputed or copied. Everything else continues E0065's recipe exactly: model, 31 tensors, Adam betas (0.9, 0.999), eps 10⁻⁸, zero decay, clip `max_norm` 1,000, loss, EMA 0.99 and scoring rules.

**Pool and stream.** E0066's: the 6,144-graph pool and its per-seed permutation stream continued from E0065's end state, passes 1,441–2,880 of 192 batches of 32, duals on even passes.
- **Arithmetic.** 276,480 updates × 32 / 6,144 = 1,440 passes in the second half; each graph has 1,440 presentations in it (720 per orientation), and 2,880 over the whole run (1,440 per orientation), as in E0066.
- **Trace.** The stream depends only on seed and pool, so the batch indices and orientations of updates 276,481–552,960 must equal E0066's archived `actual_update_trace.json` and `per_pass_orientation.json`, and E0059's archived trace for the same updates.
- **Checkpoints.** A pass is 192 updates, one look. The resumable states after updates 414,720 and 483,840 fall at the ends of global passes 2,160 and 2,520, and the end state at the end of pass 2,880. They store `lr` 0.001.

## Primary rule

The EMA-primary amendment applies.

**Candidate.** The EMA state at its earliest EMA development-NLL minimum over all 2,881 looks (E0065's sealed looks 0–1,440 and this record's looks 1,441–2,880). Calibrate its cutoff on 0.01–0.99, with ties going to the lowest. If the minimum lies in looks 0–1,440, the candidate is E0065's selected EMA state, which E0065's sealed grids already score.

**Control.** E0066 EMA, locked:

| Seed | Checkpoint SHA-256 | Look | Cutoff | F1 |
| --- | --- | ---: | ---: | ---: |
| 7 | `a14b38b6e368ddf962b71c6a827c3975d87c63ab8d1227d8dfe9ae1654e923ed` | 2817 | 0.61 | 0.9557089 |
| 17 | `d49f7eaa233e7ac844fb0a0453e9b1cd059c4dc8cc405a531e0da02adc876bfe` | 2837 | 0.59 | 0.9574747 |

The mean is 0.9565918.

**Registered secondary.** E0068 raw (earliest raw-NLL minimum over 2,881 looks) minus E0066 raw at its locked values:
- seed 7 at look 2697, cutoff 0.54 (`c19c9542c95e50b5e90acbe87797d888b0a47a86d06d15da58822428a2bcb91a`), F1 0.9511708;
- seed 17 at look 2877, cutoff 0.57 (`c5a3bb10904882aa5301b7e8e0604413156badf8a9ab7cb9d1053e47910c92df`), F1 0.9545125.

The raw mean is 0.9528416 (exactly 0.95284163). Assert the per-seed values exactly against E0066's sealed summary; compare the mean with tolerance 10⁻⁷.

**Truncation arm (validity gate).** Selection restricted to looks 0–1,440 must reproduce E0065's EMA selections (looks 1,365 and 1,436, cutoffs 0.61 and 0.60) and its raw selections (looks 1,323 and 1,414, cutoffs 0.54 and 0.57). Its grids must equal E0065's sealed grids.

**Descriptive** (never used for selection or promotion). All are EMA and graph-paired, with `default_rng(20261202)`:
- E0068 − E0065: the second half at rate 0.001, against E0066 − E0065's +0.002688 at rate 0.002.
- E0068 EMA − own raw, against E0066's +0.003750 (does the lower rate shrink the EMA advantage?).

The primary contrast is itself the matched rate contrast at fixed start, stream, budget and recipe.

## Inputs and ownership

- **Checkout.** The ordinary local QuantumGrav checkout on `autoencoder-audit-fixes`. Record the launch commit and this plan's SHA-256. Create no worktree and switch no branch.
- **Worker.** Claude Sonnet 5.5 at low effort. Reload `AGENTS_claude.md` and `guidelines_claude.md`.
- **Ownership.** The worker owns new source under `experiments/autoencoder-program/experiments/E0068/`. The coordinator owns Git and the ledger. Never stage, move or delete `analysis/`.
- **Reference code.**
  - Build from E0066's `run_experiment.py` (SHA-256 `e69e240c9880cdbe916ebb9377f4df79db86f62293e1b079d6768c411eff5c3c`) with its `launch.py` (`b3e314e9…`), `seal.py` (`b552d902…`), `verify_seal.py` (`5202cbaa…`) and `analysis_extra.py` (`defff7a8…`). It already loads E0065's end state, gates the stream against E0059's trace, writes the resumable states and runs the 2,881-look bookkeeping and the truncation arm.
  - Change only: the second-half rate (0.001 after loading the Adam state), the control (E0066 EMA and raw at their locked values, replayed from E0066's archive), the stream gates (add E0066's archived trace), and the descriptive contrasts above. E0067's `run_experiment.py` (`1ec476d5…`) already replays E0066 as the control and may be consulted for that part.
  - Write a detached `pipeline.py` (below).
  - Generate no data. Keep historical sources and archives read-only. Never write into E0065's, E0066's or E0059's archive.
- **Locked inputs.** Verify these against their recorded digests. Every other manifest the runner consumes must also be verified against its digest as recorded in that record's `result.md` (or, for B0000 and the train-extra data, where E0061–E0067's reports found them). List each one in the report. If any consumed manifest has no recorded digest, stop and report.

  | Input | SHA-256 |
  | --- | --- |
  | `E0066/attempt-01/artifact-manifest.json` | `019d7015ad76b7ab8472199ef6ede5f1b1c5bfd2d5243211c4e526f3632fa65f` |
  | `E0066/attempt-01/7/fit/actual_update_trace.json` | `0e34396b2a7baa273997994d4d2a559c76e62969ebc45067d1d0b76c99437664` |
  | `E0066/attempt-01/17/fit/actual_update_trace.json` | `cbfe3b55d048f7fbedfd47d91d3d543897b497fd5f01186a5301085c120ec225` |
  | `E0066/attempt-01/{7,17}/fit/per_pass_orientation.json` | `c0f0c657f5d1f758658a9697e079be25eb3e5256e2eb2370c2819c6b87dc2e02` |
  | `E0065/attempt-01/artifact-manifest.json` | `7174330a4fdfb4e83622addd607d38c93bd0024615e327b316b805e48dc4f75b` |
  | `E0065/attempt-01/7/fit/resumable_end_state.pt` | `7fc51535b5bc719c9be714e34e8ef45045f6a49f43cd9640f113d4b9488f623e` |
  | `E0065/attempt-01/17/fit/resumable_end_state.pt` | `bcd91b7fbcd005622a82b3ef8ee92c1032919cd56e89632c30acd916004b1886` |
  | `E0059/attempt-01/artifact-manifest.json` | `152e13d3aab9838cd1965f9ea9a8c124e9033360a7f6ac51e3a7c8025cf61b96` |
  | `E0063/attempt-01/artifact-manifest.json` | `3b6ab297d4a339ee4a54c85615a13492a7f563fc211e7f6085bd6b2ec34bedfb` |
  | `E0062/attempt-01/artifact-manifest.json` | `59351f3f4cd7269f3c4a81699b787f4021e572098761bb4955777b8d2f6c17f7` |
  | `E0061/attempt-01/artifact-manifest.json` | `6492c7dffcd18fc41d34174600de5da1266e9e7f1804e1d68650e47b059f1e4f` |
  | `E0058/attempt-01/artifact-manifest.json` | `e1a71f2d3fca22787b4a22c00dbedb37a470cee55d2a0b253a9fda0397c1ea94` |
  | `E0057/attempt-01/artifact-manifest.json` | `d229c61718024f66c5a0d63aae6a26dc2199e3076944f15baffc370d211ab4c2` |
  | `E0056/attempt-01/artifact-manifest.json` | `af2b6e2fce80fb0f2f7991ccc9573e0bc18716f49fd301972054f10c79515961` |
  | `E0055/attempt-01/artifact-manifest.json` | `c188ffecf0f2e8e7f2f5cf3f27be5a5280e041b50e762b9c54adc2ed2aa8e827` |
  | `E0053/attempt-01/artifact-manifest.json` | `2bf7c47385b6a99ec37ad0504c2a6807fe74103adbaac52a6b4c37bc064ba6ed` |

  The two end-state files are listed in E0065's manifest; confirm that their entries match these digests. The trace and orientation files and the four E0066 control checkpoints are listed in E0066's manifest; confirm that their entries match the digests above.
- **Grid layout.** Grids from E0056 onward are 64 × 99; E0055's are 99 × 64. Orient by shape. Save this record's grids as 64 × 99.
- **Run setup.** Deterministic CPU, one thread per seed, the two seeds as parallel processes. Use the same 64 development recipients in exact order. Keep the historical test payloads, their metrics and the A0001 cohort unread.

## Standing additions

As in [batch 14](../../proposals/batch-14.md):
- **Training-subset NLL.** Raw and EMA, on the first 64 pool rows in their original orientation, every 12th look and at the selected looks.
- **Resumable states.** After updates 414,720 (75%) and 483,840 (87.5%), and at the end (552,960).
- **Deadline.** The pre-fit projection is multiplied by 1.2 in the deadline gate.
- **Diagnostics.** The error taxonomy and the free versus true-prefix gap, at the selected cutoffs and at E0066's cutoffs (0.61, 0.59).
- **Fragility.** The fragility block applies if the primary lands within 1 SE of the 0.005 margin. It covers the jackknife minimum, leave-k-out for k = 1, 2, 3, 5 (most and least favourable), per-seed intervals, both cross-fit conventions and the median-unbiased conditional estimate.
- **Attempt directory.** Never delete anything under the attempt directory; rename a failed smoke directory instead.

## Ordered execution and gates

Steps 1–3 are the worker's interactive part. Steps 4–6 run in the detached `pipeline.py`.

1. **Storage and provenance.**
   - Create `E0068/attempt-01/` and write `pipeline-status.json` (`stage: "worker"`, `started_utc`) first.
   - Check the mount: a distinct device, at least 1 GiB free, and a write probe inside `E0068/attempt-01/`.
   - Set every `experiment_id` to E0068 before the first launch.
   - Scan the copied sources for stale E0066 labels (other than intended references), any clip value other than 1,000 in the candidate path, and any rate other than 0.001 in the candidate's second-half training path (0.002 may appear only in the loaded state, in E0066 replays and in the first-update ratio gate).
   - Save launch snapshots, hashes, environment and command lines. Preserve every failed launch directory.
   - If this plan is inconsistent or impossible as written, **stop before launch and report.**
2. **Smoke test.** Run the complete path, including `pipeline.py`'s select, analyse, report and seal stages, at a tiny budget in `smoke-test/` (for example, load E0065's end state and run 768 updates). Mark it `"non_evidential": true`, including its `analysis-extra.json`.
3. **Preflight.**
   - **Loaded state.** As in E0066. For each seed, load E0065's end state.
     - Its raw parameters hash to E0065's archived look-1,440 raw hashes (`c33870dd…` for seed 7, `94cb3716…` for seed 17; full values in E0065's `ema_validation_curve.json`).
     - Its update counter is 276,480 and its look counter 1,440.
     - Every one of the 31 tensors has 276,480 Adam steps.
     - Evaluating it gives E0065's look-1,440 EMA and raw development NLL bitwise.
   - **Optimizer.** One Adam group of exactly 31 tensors; after loading, `lr` is 0.001, zero decay, betas and eps unchanged; clip `max_norm` 1,000.
   - **First-update ratio.** For each seed, from the loaded state, take update 276,481 twice on its scheduled batch: once at 0.001 and once (on a separate copy) at 0.002. The Adam moments after the step must be bitwise equal between the two, and for every tensor the parameter change at 0.001 must be 0.5 times the change at 0.002 within relative 10⁻⁵ (rounding of the add). Report the maximum deviation.
   - **Stream.** The batch indices and orientations of updates 276,481–276,672 equal E0066's and E0059's archived traces for the same updates. Pass 1,441 is original orientation and pass 1,442 is dual.
   - **Resume equality.** For each seed, run 192 continuous updates from the loaded state (at 0.001) against 96 + save + reload + 96. Raw, EMA, Adam state including `lr`, stream generator state, permutation, position and next-batch indices must be bitwise equal.
   - **Inherited checks.** Frozen tensors, closure and input gates. Replay E0066's selected EMA and raw states at their locked cutoffs, with grids equal to E0066's sealed grids. Replay E0065's selected EMA and raw states, with grids equal to E0065's sealed grids.
   - **Time projection.** E0066 took 15,014 s per seed for 276,480 updates, and E0067 15,583 s for its fit stage. Project from the smoke and preflight timing and multiply by 1.2. If the result exceeds 42,600 s, stop and report before the real fit.
   - Halt on any unresolved gate: write the reason to `worker-report.md`, set `stage: "preflight_failed"` with `last_error`, and launch nothing.
4. **Fit** (pipeline).
   - Launch `pipeline.py` detached (`nohup .venv/bin/python …/pipeline.py … > …/attempt-01/pipeline.log 2>&1 &`). It sets `stage: "pipeline"`, `pid` and `heartbeat_utc`, refreshes the heartbeat at least every 10 minutes and at every stage change, and runs the two seeds' fits as parallel child processes, waiting for both.
   - Run each seed once, continuously from the loaded state, for 276,480 Adam calls (updates 276,481–552,960) at 0.001, validating every 192 updates (looks 1,441–2,880).
   - Write every fit output before any post-fit assertion.
   - A non-finite value is a valid failure: write the numerical-failure record and the report, seal, set `stage: "failed_sealed"`; do not retry.
   - Save the EMA and raw states needed for the selected looks, the resumable states at updates 414,720 and 483,840, and the end state.
   - **Post-fit checks.**
     - The trace and orientation log of updates 276,481–552,960 equal E0066's archived trace and orientation files (and so E0059's).
     - Passes 1,441–2,880 each cover all 6,144 rows once; with E0065's first half, every graph has 2,880 presentations, 1,440 per orientation, duals on even passes.
     - Every tensor has 552,960 Adam steps; the per-update optimizer log shows `lr` 0.001 on all 276,480 second-half updates, zero decay and `max_norm` 1,000.
     - The decoder stayed bitwise frozen.
   - **Descriptive outputs.**
     - Free F1 every 6th look, raw and EMA, at two cutoff pairs as in E0066's curves: 0.54 and 0.64, and 0.52 and 0.58.
     - Training loss and development NLL per look.
     - The training-subset NLLs.
     - The pre-clip gradient norm per update and, per look, its median, maximum, count above 10⁴ and clip-active fraction.
     - Norms of `branch_out`, `branch2_out`, `branch_in`, `branch2_in`, `first_glob`, `second_glob`, `first_glob2`, `second_glob2` and `second_wide` every 12th look.
     - Per look, the mean raw-to-EMA parameter distance (descriptive, for the noise reading).
   - Expect about 4.2–4.5 hours for the fits.
5. **Select and score** (pipeline).
   - Make the primary EMA and secondary raw selections over all 2,881 looks, using E0065's sealed NLL curves for looks 0–1,440 and this record's for looks 1,441–2,880. Calibrate each selected state's cutoff on 0.01–0.99.
   - Run the truncation arm (looks 0–1,440) as a validity gate, as above.
   - Score E0066 EMA and raw at their locked cutoffs. Run callback equivalence, target substitution, cyclic shuffle and cover validity.
   - **Ablation (descriptive).** At each selected state, separately zero `branch2_out`, `branch_out`, `second_glob2` and `second_glob`, score at the selected cutoff, and restore exactly.
   - **Diagnostics** (E0051's definitions) on the selected EMA states, at the selected cutoffs and at E0066's: the free versus true-prefix gap against E0066's, paired, and the error taxonomy.
6. **Analyse, report and seal** (pipeline).
   - **Primary.** E0068 EMA minus E0066 EMA: graph-paired seed means, 10,000 bootstrap resamples with `default_rng(20261202)`, seed deltas, and the count of graphs favouring the candidate.
   - **Secondaries.** Raw minus E0066 raw (registered); EMA minus own raw; raw matched minus shuffled.
   - **Descriptive.** E0068 − E0065 from the sealed grids (verify the grids against their manifest).
   - **Threshold diagnostics.** Split-half (`default_rng(20261204)`) and leave-one-out, both conventions, for the primary and the raw secondary.
   - **Curves and NLL.**
     - Raw and EMA development NLL, training loss and training-subset NLLs: medians over looks 1,320–1,440, 2,040–2,160 and 2,760–2,880, against E0066's.
     - Per-seed minima and their looks.
     - F1 slopes over looks 2,400–2,880 and 2,640–2,880 at both curve cutoff pairs, against E0066's.
   - **Report.** `pipeline.py` writes the full `worker-report.md` before sealing, with the worker's pre-launch notes at its top: commands, paths, digests, runtime, bytes, every gate, the selection table, all contrasts, the diagnostics, deviations and the first unresolved failure.
   - **Seal.** Keep the sealer stdout outside the manifest. Put `base_commit` and `launch_commit` in the manifest and list the checkpoint SHA-256s. Seal, read back with `verify_seal.py`, and only then set `stage: "sealed"`. On any failed gate or exception: write a failure record and the report, seal what exists, set `stage: "failed_sealed"` with `last_error`. Never retry. Leave no background processes.

## Counting

Promote only if all three hold:
- the primary EMA gain is at least 0.005;
- both seeds favour the candidate;
- the paired interval's lower bound is positive.

Promotion resets the count to zero and makes E0068 the incumbent. Any other valid completion, a numerically unstable fit included, raises the count from one to two. If E0068 is not promoted, it enters E0070's set Q14 when its primary mean is positive and both seeds are positive.
