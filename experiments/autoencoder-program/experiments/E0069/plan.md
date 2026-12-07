# E0069 rate warm start: Adam 0.004 for updates 1–69,120, then 0.002, fresh at 552,960 updates

## Question and control

E0064 showed that a constant rate of 0.004 hurts on E0058's recipe (−0.002479, both seeds negative), although its EMA development NLL at looks 300–360 was 3.5–4.0 nats below E0058's, and E0068 that a lower second-half rate helps on the incumbent (+0.002547, resolved, sub-margin). The early phase has not been tested separately: a higher rate only while the model is far from its basin may speed early progress without the late iterate noise that hurt E0064.

Does a rate warm start, Adam 0.004 for updates 1–69,120 and 0.002 for updates 69,121–552,960, improve free ordered cover-link F1 over the incumbent? This is E0069, follow-up 4 of [batch 14](../../proposals/batch-14.md). E0066's interaction was −0.0004 and unresolved, so the proposal's third-branch replacement does not apply.

**Control and matched reference.** E0066's EMA states, the incumbent. E0066 is also the matched reference: E0065's fresh run (updates 1–276,480) continued by E0066 (updates 276,481–552,960) is one continuous constant-0.002 run of the same recipe, on the same per-seed stream, at the same budget and looks. Only the rate on updates 1–69,120 differs.

**The factor, relative to the incumbent.** The Adam rate is 0.004 instead of 0.002 for updates 1–69,120 (passes 1–360, the first 12.5% of the budget). At update 69,121 the single param group's `lr` is set to 0.002 and stays there; Adam moments and step counts carry over unchanged. Nothing else changes.

**How it is run.** Fresh, from E0065's construction for each seed (same generators, so the look-0 state equals E0065's bitwise), for 552,960 updates with looks 0–2,880 every 192 updates. Because the rate differs from update 1, no look of E0065 or E0066 can be reused or replayed: every look is this record's own. Everything else is E0065's recipe exactly: model, 31 tensors, Adam betas (0.9, 0.999), eps 10⁻⁸, zero decay, clip `max_norm` 1,000, loss, EMA 0.99 from look 0, and scoring rules.

**Pool and stream.** E0065's and E0066's: the 6,144-graph pool and its per-seed permutation stream, passes 1–2,880 of 192 batches of 32, duals on even passes.
- **Arithmetic.** 552,960 updates × 32 / 6,144 = 2,880 passes; each graph has 2,880 presentations (1,440 per orientation). The warm phase is 69,120 × 32 / 6,144 = 360 passes (180 per orientation), ending at look 360.
- **Trace.** The stream depends only on seed and pool, so the batch indices and orientations of updates 1–276,480 must equal E0065's archived trace and orientation files, updates 276,481–552,960 E0066's, and updates 1–552,960 E0059's.
- **Checkpoints.** A pass is 192 updates, one look. Resumable states after updates 69,120 (end of the warm phase, pass 360), 276,480 (50%, pass 1,440), 414,720 (75%, pass 2,160), 483,840 (87.5%, pass 2,520) and at the end (pass 2,880). Each stores the `lr` in force for the next update (0.002 for all five).

## Primary rule

The EMA-primary amendment applies.

**Candidate.** The EMA state at its earliest EMA development-NLL minimum over this record's 2,881 looks (0–2,880). Calibrate its cutoff on 0.01–0.99, with ties going to the lowest.

**Control.** E0066 EMA, locked:

| Seed | Checkpoint SHA-256 | Look | Cutoff | F1 |
| --- | --- | ---: | ---: | ---: |
| 7 | `a14b38b6e368ddf962b71c6a827c3975d87c63ab8d1227d8dfe9ae1654e923ed` | 2817 | 0.61 | 0.9557089 |
| 17 | `d49f7eaa233e7ac844fb0a0453e9b1cd059c4dc8cc405a531e0da02adc876bfe` | 2837 | 0.59 | 0.9574747 |

The mean is 0.9565918.

**Registered secondary.** E0069 raw (earliest raw-NLL minimum over 2,881 looks) minus E0066 raw at its locked values:
- seed 7 at look 2697, cutoff 0.54 (`c19c9542c95e50b5e90acbe87797d888b0a47a86d06d15da58822428a2bcb91a`), F1 0.9511708;
- seed 17 at look 2877, cutoff 0.57 (`c5a3bb10904882aa5301b7e8e0604413156badf8a9ab7cb9d1053e47910c92df`), F1 0.9545125.

The raw mean is 0.9528416 (exactly 0.95284163). Assert the per-seed values exactly against E0066's sealed summary; compare the mean with tolerance 10⁻⁷.

**No truncation gate.** There is no shared prefix with any sealed record after look 0, so the validity gates are start identity (look 0) and stream identity, below.

**Descriptive** (never used for selection or promotion). All are EMA and graph-paired, with `default_rng(20261202)`:
- **Half budget.** E0069's own selection restricted to looks 0–1,440 (EMA and raw, cutoffs calibrated as above) minus E0065 EMA and raw at its sealed selections (EMA looks 1,365 and 1,436, cutoffs 0.61 and 0.60; raw looks 1,323 and 1,414, cutoffs 0.54 and 0.57), from E0065's sealed grids: the warm start at 276,480 updates.
- **E0069 − E0064**, both EMA at their sealed selections, noting that E0064 is on E0058's recipe at 276,480 updates (context only).
- **E0069 EMA − own raw,** against E0066's +0.003750.
- **Curve gap at matched looks.** E0069 − E0066/E0065 EMA and raw development NLL and fixed-cutoff free F1 at looks 360, 720, 1,440, 2,160 and 2,880 (E0065's curves for looks ≤ 1,440, E0066's after).

## Inputs and ownership

- **Checkout.** The ordinary local QuantumGrav checkout on `autoencoder-audit-fixes`. Record the launch commit and this plan's SHA-256. Create no worktree and switch no branch.
- **Worker.** Claude Sonnet 5.5 at low effort. Reload `AGENTS_claude.md` and `guidelines_claude.md`.
- **Ownership.** The worker owns new source under `experiments/autoencoder-program/experiments/E0069/`. The coordinator owns Git and the ledger. Never stage, move or delete `analysis/`.
- **Reference code.**
  - Build the model, generators and fresh fit loop from E0065's `run_experiment.py` (SHA-256 `fbc39c54e93f99642635698dba2efbb739658e52b2b81fb2eda6721be3555fcc`).
  - Take the 2,881-look bookkeeping, resumable-state writing, E0066 control replay, stream gates and the detached pipeline pattern from E0068's sources: `run_experiment.py` (`66e7f3beabaeb886f70ca6794a40e4f3aa675eb4b0f8503d11cd8e7949f9b2c1`), `pipeline.py` (`9ab06da59de7cd59b853b5008d0f08a88322eb25c3336fd6b1f010578dc06078`), `seal.py` (`63738481…`), `verify_seal.py` (`94b57beb…`), `analysis_extra.py` (`070efc22…`), `launch.py` (`e746c89a…`) and `check_digests.py` (`ac445151…`).
  - Change only: fresh start instead of loading a state, the rate schedule (0.004 on updates 1–69,120, 0.002 from update 69,121), the extra resumable states at 69,120 and 276,480, the stream gates over all 552,960 updates, and the descriptive contrasts above.
  - Generate no data. Keep historical sources and archives read-only. Never write into any other record's archive.
- **Locked inputs.** Verify these against their recorded digests. Every other manifest the runner consumes must also be verified against its digest as recorded in that record's `result.md` (or, for B0000 and the train-extra data, where E0061–E0068's reports found them). List each one in the report. If any consumed manifest has no recorded digest, stop and report.

  | Input | SHA-256 |
  | --- | --- |
  | `E0066/attempt-01/artifact-manifest.json` | `019d7015ad76b7ab8472199ef6ede5f1b1c5bfd2d5243211c4e526f3632fa65f` |
  | `E0066/attempt-01/7/fit/actual_update_trace.json` | `0e34396b2a7baa273997994d4d2a559c76e62969ebc45067d1d0b76c99437664` |
  | `E0066/attempt-01/17/fit/actual_update_trace.json` | `cbfe3b55d048f7fbedfd47d91d3d543897b497fd5f01186a5301085c120ec225` |
  | `E0066/attempt-01/{7,17}/fit/per_pass_orientation.json` | `c0f0c657f5d1f758658a9697e079be25eb3e5256e2eb2370c2819c6b87dc2e02` |
  | `E0065/attempt-01/artifact-manifest.json` | `7174330a4fdfb4e83622addd607d38c93bd0024615e327b316b805e48dc4f75b` |
  | `E0065/attempt-01/7/fit/actual_update_trace.json` | `82a0c9034691a226cbc96e011b89f8ca8d9662ff2143a878acc24de8092366e0` |
  | `E0065/attempt-01/17/fit/actual_update_trace.json` | `d3fbd81d0bab35d14c4d6684428478be621808c9167ba2a3333cc6855f2e33f3` |
  | `E0065/attempt-01/{7,17}/fit/per_pass_orientation.json` | `891b4a084c55d8b3dba1168c36ee6bbdaabd60ec538fea21d7d92f763aeedecd` |
  | `E0059/attempt-01/artifact-manifest.json` | `152e13d3aab9838cd1965f9ea9a8c124e9033360a7f6ac51e3a7c8025cf61b96` |
  | `E0059/attempt-01/7/fit/actual_update_trace.json` | `0465ce98b9d8454ebdd39f1cb62018cbb68171d7080478a19fd4a23eb52da55f` |
  | `E0059/attempt-01/17/fit/actual_update_trace.json` | `a19ec93eb97e9afd0927149d2a5d927d471f84729f463949fb41e4abac93a3e8` |
  | `E0059/attempt-01/{7,17}/fit/per_pass_orientation.json` | `ce17d195d1e8bf82cb5bb47d8f9ce3db42404e218dfb1c7db4013e8da3be658e` |
  | `E0064/attempt-01/artifact-manifest.json` | `975e746ab50ed0482e8f2559fd2dba8730fa8f3f8ebbac1ded072af2f117250c` |
  | `E0063/attempt-01/artifact-manifest.json` | `3b6ab297d4a339ee4a54c85615a13492a7f563fc211e7f6085bd6b2ec34bedfb` |
  | `E0062/attempt-01/artifact-manifest.json` | `59351f3f4cd7269f3c4a81699b787f4021e572098761bb4955777b8d2f6c17f7` |
  | `E0061/attempt-01/artifact-manifest.json` | `6492c7dffcd18fc41d34174600de5da1266e9e7f1804e1d68650e47b059f1e4f` |
  | `E0058/attempt-01/artifact-manifest.json` | `e1a71f2d3fca22787b4a22c00dbedb37a470cee55d2a0b253a9fda0397c1ea94` |
  | `E0057/attempt-01/artifact-manifest.json` | `d229c61718024f66c5a0d63aae6a26dc2199e3076944f15baffc370d211ab4c2` |
  | `E0056/attempt-01/artifact-manifest.json` | `af2b6e2fce80fb0f2f7991ccc9573e0bc18716f49fd301972054f10c79515961` |
  | `E0055/attempt-01/artifact-manifest.json` | `c188ffecf0f2e8e7f2f5cf3f27be5a5280e041b50e762b9c54adc2ed2aa8e827` |
  | `E0053/attempt-01/artifact-manifest.json` | `2bf7c47385b6a99ec37ad0504c2a6807fe74103adbaac52a6b4c37bc064ba6ed` |

  The E0065 and E0059 trace and orientation files are listed in their manifests; confirm that the entries match these digests. The E0066 files and the four E0066 control checkpoints are listed in E0066's manifest; confirm likewise. E0064 is consumed only for the descriptive contrast.
- **Grid layout.** Grids from E0056 onward are 64 × 99; E0055's are 99 × 64. Orient by shape. Save this record's grids as 64 × 99.
- **Run setup.** Deterministic CPU, one thread per seed, the two seeds as parallel processes. Use the same 64 development recipients in exact order. Keep the historical test payloads, their metrics and the A0001 cohort unread.

## Standing additions

As in [batch 14](../../proposals/batch-14.md):
- **Training-subset NLL.** Raw and EMA, on the first 64 pool rows in their original orientation, every 12th look and at the selected looks.
- **Resumable states.** As listed above (69,120, 276,480, 414,720, 483,840, 552,960).
- **Deadline.** The pre-fit projection is multiplied by 1.2 in the deadline gate.
- **Diagnostics.** The error taxonomy and the free versus true-prefix gap, at the selected cutoffs and at E0066's cutoffs (0.61, 0.59).
- **Fragility.** The fragility block applies if the primary lands within 1 SE of the 0.005 margin: the jackknife minimum, leave-k-out for k = 1, 2, 3, 5 (most and least favourable), per-seed intervals, both cross-fit conventions and the median-unbiased conditional estimate.
- **Attempt directory.** Never delete anything under the attempt directory; rename a failed smoke directory instead.

## Ordered execution and gates

Steps 1–3 are the worker's interactive part. Steps 4–6 run in the detached `pipeline.py`.

1. **Storage and provenance.**
   - Create `E0069/attempt-01/` and write `pipeline-status.json` (`stage: "worker"`, `started_utc`) first.
   - Check the mount: a distinct device, at least 1 GiB free, and a write probe inside `E0069/attempt-01/`.
   - Set every `experiment_id` to E0069 before the first launch.
   - Scan the copied sources for stale E0065/E0068 labels (other than intended references), any clip value other than 1,000 in the candidate path, any state loading in the candidate path, and any rate other than 0.004 (updates 1–69,120) or 0.002 (updates 69,121 onward) in the candidate's training path (0.001 may appear only in references to E0068).
   - Save launch snapshots, hashes, environment and command lines. Preserve every failed launch directory.
   - If this plan is inconsistent or impossible as written, **stop before launch and report.**
2. **Smoke test.** Run the complete path, including `pipeline.py`'s select, analyse, report and seal stages, at a tiny budget in `smoke-test/`, with the rate switch moved inside it (for example 768 updates with the switch after update 384, and a resumable state at the switch). Mark it `"non_evidential": true`, including its `analysis-extra.json`.
3. **Preflight.**
   - **Start identity.** For each seed, the freshly built model's look-0 raw state hashes to E0065's archived look-0 raw hash (`88cedc56108cc1797e9daaa7ef9a49c21604b4805f0565800e29b2ee0de49dae` for seed 7, `817639777ce413b3e087269f78ea3f1b0b9730160cec4ed78fac4a52f81a14e3` for seed 17; `raw_state_sha256_by_epoch[0]` in E0065's `ema_validation_curve.json`), and its look-0 EMA and raw development NLL equal E0065's bitwise (96.37401580810547 for seed 7, 105.31871032714844 for seed 17). The global RNG state at the first update equals E0065's runner's.
   - **Optimizer.** One Adam group of exactly 31 tensors in E0065's order; `lr` 0.004 at construction, zero decay, betas and eps unchanged; clip `max_norm` 1,000.
   - **First-update ratio.** For each seed, from the fresh state, take update 1 on its scheduled batch twice, at 0.004 and (on a separate copy) at 0.002. The Adam moments after the step must be bitwise equal, and for every tensor the parameter change at 0.004 must be 2.0 times the change at 0.002 within relative 10⁻⁵ plus one float32 ulp of the parameter (E0068's tolerance). Report the maximum deviation. The 0.002 copy's parameters must equal E0065's state after update 1 if E0065's runner can rebuild it in memory; report whether this was checked.
   - **Rate switch.** In a short in-memory run, the schedule function returns 0.004 for update 69,120 and 0.002 for update 69,121 (test both values directly), and the optimizer's `lr` after the switch is exactly 0.002 with moments and step counts untouched by the switch.
   - **Stream.** The batch indices and orientations of updates 1–192 equal E0065's and E0059's archived traces. Pass 1 is original orientation and pass 2 is dual.
   - **Resume equality.** For each seed, run 192 continuous updates straddling a rate switch (for the gate, switch after 96 updates) against 96 + save + reload + 96. Raw, EMA, Adam state including `lr`, stream generator state, permutation, position and next-batch indices must be bitwise equal.
   - **Inherited checks.** Frozen tensors, closure and input gates. Replay E0066's selected EMA and raw states at their locked cutoffs, with grids equal to E0066's sealed grids. Replay E0065's selected EMA and raw states, with grids equal to E0065's sealed grids.
   - **Time projection.** E0065's fresh fit took 14,757 s per seed for 276,480 updates; E0066 15,014 s and E0068 14,786–14,917 s per seed for the resumed second half. The full 552,960-update fit should take about 29,500–31,700 s; times 1.2 that is about 35,400–38,100 s. Project from the smoke and preflight timing and multiply by 1.2. If the result exceeds 42,600 s, stop and report before the real fit.
   - Halt on any unresolved gate: write the reason to `worker-report.md`, set `stage: "preflight_failed"` with `last_error`, and launch nothing.
4. **Fit** (pipeline).
   - Launch `pipeline.py` detached (`nohup .venv/bin/python …/pipeline.py … > …/attempt-01/pipeline.log 2>&1 &`). It sets `stage: "pipeline"`, `pid` and `heartbeat_utc`, refreshes the heartbeat at least every 10 minutes and at every stage change, and runs the two seeds' fits as parallel child processes, waiting for both.
   - Run each seed once, continuously from the fresh state, for 552,960 Adam calls, validating at look 0 and every 192 updates (looks 0–2,880).
   - Write every fit output before any post-fit assertion.
   - A non-finite value is a valid failure: write the numerical-failure record and the report, seal, set `stage: "failed_sealed"`; do not retry.
   - Save the EMA and raw states needed for the selected looks (including the half-budget selections), the five resumable states, and the end state.
   - **Post-fit checks.**
     - The trace and orientation log of updates 1–276,480 equal E0065's archived files, updates 276,481–552,960 E0066's, and all 552,960 E0059's.
     - Passes 1–2,880 each cover all 6,144 rows once; every graph has 2,880 presentations, 1,440 per orientation, duals on even passes.
     - Every tensor has 552,960 Adam steps; the per-update optimizer log shows `lr` 0.004 on updates 1–69,120 and 0.002 on updates 69,121–552,960, zero decay and `max_norm` 1,000.
     - The decoder stayed bitwise frozen.
   - **Descriptive outputs.**
     - Free F1 every 6th look, raw and EMA, at both curve cutoff pairs used by E0066–E0068: 0.54 and 0.64, and 0.52 and 0.58.
     - Training loss and development NLL per look.
     - The training-subset NLLs.
     - The pre-clip gradient norm per update and, per look, its median, maximum, count above 10⁴ and clip-active fraction (above 1,000); report the warm phase (looks 1–360) and the rest separately.
     - Norms of `branch_out`, `branch2_out`, `branch_in`, `branch2_in`, `first_glob`, `second_glob`, `first_glob2`, `second_glob2` and `second_wide` every 12th look.
     - Per look, the mean raw-to-EMA parameter distance.
   - Expect about 8.2–8.8 hours for the fits.
5. **Select and score** (pipeline).
   - Make the primary EMA and secondary raw selections over all 2,881 looks, and the descriptive half-budget selections over looks 0–1,440. Calibrate each selected state's cutoff on 0.01–0.99.
   - Score E0066 EMA and raw at their locked cutoffs. Run callback equivalence, target substitution, cyclic shuffle and cover validity.
   - **Ablation (descriptive).** At each selected state, separately zero `branch2_out`, `branch_out`, `second_glob2` and `second_glob`, score at the selected cutoff, and restore exactly.
   - **Diagnostics** (E0051's definitions) on the selected EMA states, at the selected cutoffs and at E0066's: the free versus true-prefix gap against E0066's, paired, and the error taxonomy.
6. **Analyse, report and seal** (pipeline).
   - **Primary.** E0069 EMA minus E0066 EMA: graph-paired seed means, 10,000 bootstrap resamples with `default_rng(20261202)`, seed deltas, and the count of graphs favouring the candidate.
   - **Secondaries.** Raw minus E0066 raw (registered); EMA minus own raw; raw matched minus shuffled.
   - **Descriptive.** The contrasts listed under the primary rule, from sealed grids verified against their manifests.
   - **Threshold diagnostics.** Split-half (`default_rng(20261204)`) and leave-one-out, both conventions, for the primary and the raw secondary.
   - **Curves and NLL.**
     - Raw and EMA development NLL, training loss and training-subset NLLs: medians over looks 300–360, 660–720, 1,320–1,440, 2,040–2,160 and 2,760–2,880, against E0065's (to look 1,440) and E0066's (after).
     - Per-seed minima and their looks.
     - F1 slopes over looks 2,400–2,880 and 2,640–2,880 at both curve cutoff pairs, against E0066's.
   - **Report.** `pipeline.py` writes the full `worker-report.md` before sealing, with the worker's pre-launch notes at its top: commands, paths, digests, runtime, bytes, every gate, the selection table, all contrasts, the diagnostics, deviations and the first unresolved failure.
   - **Seal.** Keep the sealer stdout outside the manifest. Put `base_commit` and `launch_commit` in the manifest and list the checkpoint and resumable-state SHA-256s. Seal, read back with `verify_seal.py`, and only then set `stage: "sealed"`. On any failed gate or exception: write a failure record and the report, seal what exists, set `stage: "failed_sealed"` with `last_error`. Never retry. Leave no background processes.

## Counting

Promote only if all three hold:
- the primary EMA gain is at least 0.005;
- both seeds favour the candidate;
- the paired interval's lower bound is positive.

Promotion resets the count to zero and makes E0069 the incumbent. Any other valid completion, a numerically unstable fit included, raises the count from two to three. If E0069 is not promoted, it enters Q14 when its primary mean is positive and both seeds are positive. Expected −0.001 to +0.003.

**E0070 consequence (from the proposal).** If E0069 is not in Q14, Q14 = {E0067, E0068}, both acting only after update 276,480, so E0070 is one second-half branch from E0065's end state combining the 12,288-graph second-half pool with rate 0.001 (gate start identity). If E0069 enters Q14, a factor acts before update 276,480, so E0070 is a fresh run at the incumbent's budget combining all three.
