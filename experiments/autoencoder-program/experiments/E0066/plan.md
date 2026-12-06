# E0066 E0065's recipe at 552,960 updates, resumed from E0065's sealed end state

## Question and control

E0065 combined batch 13's three sub-margin factors (a second pair-scorer branch, a second global block and the clip at 1,000) on E0058's recipe and gained +0.003558 [0.000281, 0.006812], resolved but below the margin. E0059 doubled E0058's budget to 552,960 updates and gained +0.003096. The two levers have not been combined; additively they predict about +0.0067, and every measured capacity × budget interaction so far has been positive (E0057's resolved +0.0077).

Does E0065's recipe at 552,960 updates improve free ordered cover-link F1 over the incumbent? This is E0066, follow-up 1 of [batch 14](../../proposals/batch-14.md).

**Control.** E0058's EMA states, the incumbent.

**The factor, relative to the incumbent.** E0065's recipe (31 tensors: E0058's 25, `branch2_in`, `branch2_out`, `first_glob2`, `second_glob2`; constant Adam 0.002, zero decay, clip 1,000) at 552,960 updates instead of E0058's recipe at 276,480.

**How it is run.** E0065 saved a resumable end state after update 276,480 (look 1,440). E0066 loads it and continues for 276,480 more updates, 276,481–552,960, with looks 1,441–2,880 every 192 updates. Looks 0–1,440 are E0065's sealed record, referenced by digest, not recomputed or copied. Everything continues E0065's recipe exactly:
- the 6,144-graph pool and its per-seed permutation stream, continued for passes 1,441–2,880 of 192 batches of 32; duals on even passes, giving each graph 2,880 presentations, 1,440 per orientation (552,960 × 32 / 6,144 = 2,880);
- E0065's model, optimizer, clip, loss, EMA 0.99 and scoring rules.

The batch stream depends only on seed and pool, so updates 276,481–552,960 must replay E0059's archived trace for the same updates.

## Primary rule

The EMA-primary amendment applies.

**Candidate.** The EMA state at its earliest EMA development-NLL minimum over all 2,881 looks (E0065's sealed looks 0–1,440 and this record's looks 1,441–2,880), its cutoff calibrated on 0.01–0.99, ties toward the lowest. If the minimum lies in looks 0–1,440, the candidate is E0065's selected EMA state, which E0065's sealed grids already score.

**Control.** E0058 EMA, locked:

| Seed | Checkpoint SHA-256 | Look | Cutoff | F1 |
| --- | --- | ---: | ---: | ---: |
| 7 | `512b18fcfb839a07d636dfed1cc43c5fd8f8f8521851e0be3d301124787d939b` | 1439 | 0.52 | 0.9501421 |
| 17 | `2d8ff0ef8d9aaf8f1173e87af380868fef960845b178d06e0a4904d141d10ba0` | 1376 | 0.58 | 0.9505489 |

The mean is 0.9503455.

**Registered secondary.** E0066 raw (earliest raw-NLL minimum over 2,881 looks) minus E0058 raw at its locked values: seed 7 at look 1360, cutoff 0.54 (`26a2b337055e58591ce20ff4e9a5a43040b8c75a82f4ff609a324d356a038fd9`); seed 17 at look 1305, cutoff 0.54 (`10f0cf699a54d8eb8bee4fd14ce67843cb303c7df57699c3023ce7f9c27da2cc`). The raw mean is 0.9465153.

**Truncation arm (validity gate).** Selection restricted to looks 0–1,440 must reproduce E0065's EMA selections (looks 1,365 and 1,436, cutoffs 0.61 and 0.60) and raw selections (looks 1,323 and 1,414, cutoffs 0.54 and 0.57), with grids equal to E0065's sealed grids.

**Descriptive** (never used for selection or promotion), all EMA, graph-paired, `default_rng(20261202)`:
- E0066 − E0059 EMA (E0059 at its selections: seed 7 look 2,867 cutoff 0.55, seed 17 look 2,873 cutoff 0.59): batch 13's factors at a matched 552,960-update budget and stream;
- E0066 − E0065 EMA: the budget step on E0065's recipe;
- the 2 × 2 interaction E0066 − E0065 − E0059 + E0058, with its interval, called resolved or unresolved.

## Inputs and ownership

- **Checkout.** The ordinary local QuantumGrav checkout on `autoencoder-audit-fixes`. Record the launch commit and this plan's SHA-256. Create no worktree and switch no branch.
- **Worker.** Claude Sonnet 5.5 at low effort. Reload `AGENTS_claude.md` and `guidelines_claude.md`.
- **Ownership.** The worker owns new source under `experiments/autoencoder-program/experiments/E0066/`. The coordinator owns Git and the ledger. Never stage, move or delete `analysis/`.
- **Reference code.** Build from E0065's `run_experiment.py` (SHA-256 `fbc39c54e93f99642635698dba2efbb739658e52b2b81fb2eda6721be3555fcc`) with its `launch.py`, `seal.py`, `verify_seal.py` and `analysis_extra.py`. E0065's runner already writes and gates the resumable state; add a resume path that loads it. E0059's runner (`10364a9f06b99757649a7891a2498fc71790f4f46233b47e77e3f81d4c2dbb54`) shows the 2,881-look bookkeeping, the truncation arm and the prefix gate. E0058's sealed runner (`7fda825dc87c72089daad0765402c6d5677cbd59d122b8a9a3ed466f8f269e8a`) builds the in-memory control. Generate no data; keep historical sources and archives read-only; never write into E0065's or E0059's archive.
- **Locked inputs.** Verify these against their recorded digests. Every other manifest the runner consumes must also be verified against its digest as recorded in that record's `result.md` (or, for B0000 and the train-extra data, where E0061–E0065's reports found them); list each one in the report. If any consumed manifest has no recorded digest, stop and report.

  | Input | SHA-256 |
  | --- | --- |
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

  The two end-state files are listed in E0065's manifest; confirm their entries match these digests.
- **Grid layout.** Grids from E0056 onward are 64 × 99; E0055's are 99 × 64. Orient by shape. Save this record's grids as 64 × 99.
- **Run setup.** Deterministic CPU, one thread per seed, the two seeds as parallel processes. The same 64 development recipients in exact order. Keep the historical test payloads, their metrics and the A0001 cohort unread.

## Standing additions

As in [batch 14](../../proposals/batch-14.md):
- the training-subset NLL (raw and EMA, first 64 pool rows, original orientation, every 12th look and at the selected looks);
- resumable states after updates 414,720 (75%) and 483,840 (87.5%) and at the end (552,960);
- the pre-fit projection multiplied by 1.2 in the deadline gate;
- the error taxonomy and the free versus true-prefix gap at the selected cutoffs and at E0058's cutoffs (0.52, 0.58);
- the fragility block if the primary lands within 1 SE of the 0.005 margin (the jackknife minimum, leave-k-out for k = 1, 2, 3, 5, per-seed intervals, both cross-fit conventions and the median-unbiased conditional estimate);
- never delete anything under the attempt directory; rename a failed smoke directory instead.

## Ordered execution and gates

1. **Storage and provenance.** Check the mount (distinct device, ≥ 1 GiB free, write probe inside `E0066/attempt-01/`). Set every `experiment_id` to E0066 before the first launch. Scan the copied sources for stale E0065 labels (other than intended references), any clip value other than 1,000 in the candidate path, and any rate other than 0.002. Save launch snapshots, hashes, environment and command lines. Preserve every failed launch directory. If this plan is inconsistent or impossible as written, **stop before launch and report.**
2. **Smoke test.** The complete path at a tiny budget in `smoke-test/` (for example: load E0065's end state and run 768 updates), marked `"non_evidential": true`.
3. **Preflight.**
   - **Loaded state.** For each seed, load E0065's end state. Its raw parameters hash to E0065's archived look-1,440 raw hashes (`c33870dd…` for seed 7, `94cb3716…` for seed 17, full values from E0065's `ema_validation_curve.json`). Its update counter is 276,480 and its look counter 1,440. Every one of the 31 tensors has 276,480 Adam steps. Report the EMA state's hash and that evaluating it gives E0065's look-1,440 EMA development NLL bitwise; likewise the raw NLL.
   - **Optimizer.** One Adam group of exactly 31 tensors at 0.002 with zero decay; clip `max_norm` 1,000.
   - **Resume equality from the loaded state.** For each seed, 192 continuous updates against 96 + save + reload + 96: raw, EMA, Adam state, stream generator state, permutation, position and next-batch indices bitwise equal.
   - **Stream.** The batch indices and orientation of updates 276,481–276,672 equal E0059's archived trace for the same updates.
   - **Inherited checks:** frozen tensors, closure and input gates; replay of E0058 raw and EMA at their locked cutoffs with grids equal to the archive; replay of E0065's selected EMA and raw states (from E0065's archive) with grids equal to E0065's sealed grids.
   - **Time projection.** E0065 took 14,757 s per seed for 276,480 updates. Project from the smoke and preflight timing, multiply by 1.2, and stop and report before the real fit if the result exceeds 42,600 s.
   - Halt on any unresolved gate.
4. **Fit.** Each seed once, continuously from the loaded state, for 276,480 Adam calls (updates 276,481–552,960), validating every 192 updates (looks 1,441–2,880). Write every fit output before any post-fit assertion. A non-finite value is a valid failure: write the numerical-failure record, seal and report; do not retry. Save the EMA and raw states needed for the selected looks, the resumable states at updates 414,720 and 483,840, and the end state.
   - **Post-fit checks:** the trace and orientation log of updates 276,481–552,960 equal E0059's archive; passes 1,441–2,880 each cover all 6,144 rows once; with E0065's first half, every graph has 2,880 presentations, 1,440 per orientation; every tensor has 552,960 Adam steps at a constant 0.002 with zero decay and `max_norm` 1,000; the decoder stayed bitwise frozen.
   - **Descriptive outputs:** free F1 every 6th look, raw and EMA, at two cutoff pairs: 0.54 and 0.64 (E0055's EMA cutoffs, at which E0058's and E0065's sealed curves were recorded; `cutoff_source` in their `free_f1_curve.json`) and 0.52 and 0.58 (E0058's EMA cutoffs, at which E0059's sealed curve was recorded); training loss and development NLL per look; the training-subset NLL; the pre-clip gradient norm per update and, per look, its median, maximum, count above 10⁴ and clip-active fraction; norms of `branch_out`, `branch2_out`, `branch_in`, `branch2_in`, `first_glob`, `second_glob`, `first_glob2`, `second_glob2` and `second_wide` every 12th look.
   - Expect about 4.3 hours. Stay alive with a blocking foreground loop until the fit ends, then score and seal yourself. No retry without a coordinator decision.
5. **Select and score.**
   - Primary EMA and secondary raw selections over all 2,881 looks, using E0065's sealed NLL curves for looks 0–1,440 and this record's for looks 1,441–2,880. Calibrate each selected state's cutoff on 0.01–0.99.
   - The truncation arm (looks 0–1,440) as a validity gate, as above.
   - Score E0058 EMA and raw at their locked cutoffs; callback equivalence, target substitution, cyclic shuffle and cover validity.
   - **Ablation (descriptive).** At each selected state, separately zero `branch2_out`, `branch_out`, `second_glob2` and `second_glob`, score at the selected cutoff, and restore exactly.
   - **Diagnostics** (E0051's definitions) on the selected EMA states, at the selected cutoffs and at E0058's: the free versus true-prefix gap against E0058's, paired, and the error taxonomy.
6. **Analyse and seal.**
   - **Primary.** E0066 EMA minus E0058 EMA: graph-paired seed means, 10,000 bootstrap resamples with `default_rng(20261202)`, seed deltas, and the count of graphs favouring the candidate.
   - **Secondaries:** raw minus E0058 raw (registered); EMA minus own raw; raw matched minus shuffled.
   - **Descriptive:** E0066 − E0059, E0066 − E0065 and the interaction, from the sealed grids (verify each against its manifest).
   - **Threshold diagnostics.** Split-half (`default_rng(20261204)`) and leave-one-out, both conventions, for the primary and the raw secondary.
   - **Curves and NLL.** Raw and EMA development NLL, training loss and training-subset NLL medians over looks 1,320–1,440, 2,040–2,160 and 2,760–2,880, against E0059's; per-seed minima and looks; F1 slopes over looks 2,400–2,880 and 2,640–2,880 at 0.52 and 0.58, against E0059's at the same cutoffs, and at 0.54 and 0.64 for continuity with E0065's curve.
   - **Seal.** Sealer stdout outside the manifest; `base_commit` and `launch_commit` in the manifest; checkpoint SHA-256s listed; seal and read back.
   - **Report.** Commands, paths, digests, runtime, bytes, every gate, all contrasts, the diagnostics, deviations and the first unresolved failure. Send it once and leave no background watchers.

## Counting

Promote only if the primary EMA gain is at least 0.005, both seeds favour the candidate, and the paired interval's lower bound is positive. Promotion resets the count to zero and makes E0066 the incumbent; any other valid completion, a numerically unstable fit included, raises it from seven to eight. If E0066 is not promoted and its primary mean is below +0.0035, batch 14's conditional branch applies and the coordinator puts the early-stop question to the user before E0067.
