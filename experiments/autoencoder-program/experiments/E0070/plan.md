# E0070 second half on the 12,288-graph pool at rate 0.001, resumed from E0065's sealed end state

## Question and control

Batch 14's closing rule (follow-up 5 of [batch 14](../../proposals/batch-14.md)) defines Q14 as the factors among E0067–E0069 that were not promoted and whose paired contrast against their matched reference had a positive mean with both seeds positive. Q14 = {E0067, E0068}:
- E0067, the second half (updates 276,481–552,960) drawn from the 12,288-graph pool with a fresh per-seed stream: +0.001032 [−0.000871, 0.002889], seeds +0.001877 / +0.000188, unresolved. It narrowed the training-subset to development EMA gap (4.1 and 2.0 nats to 1.4 and 0.9).
- E0068, the second half at Adam rate 0.001 instead of 0.002: +0.002547 [0.000700, 0.004398], seeds +0.002827 / +0.002267, resolved. It reduced iterate noise and widened the same gap (to 4.5 and 2.8 nats).
- E0069 (rate warm start) had seed 7 negative and is not in Q14.

Both factors act only after update 276,480, so the rule makes E0070 one second-half branch from E0065's end state that applies them together. Does the combination improve free ordered cover-link F1 over the incumbent? The two factors act on different symptoms (more data against over-fitting, lower rate against iterate noise), so an additive or better outcome is plausible; the additive prediction is +0.003579 over E0066. Expected +0.001 to +0.005.

**Control and matched reference.** E0066's EMA states, the incumbent. E0066 is also the matched reference for the pair (same start state, recipe, budget and looks; it has neither factor). E0067 (pool only) and E0068 (rate only) are the single-factor arms of the 2 × 2 at fixed start, budget and recipe.

**The factors, relative to the incumbent.** For updates 276,481–552,960:
- the pool is E0067's 12,288 graphs with E0067's registered stream, instead of continuing the 6,144-graph stream;
- the Adam rate is 0.001 instead of 0.002.

Nothing else changes.

**How it is run.** Load E0065's resumable end state (update 276,480, look 1,440), exactly as E0067 did: keep the raw and EMA parameters, the Adam state (moments and step counts) and the global RNG state; discard the loaded batch-order generator and its pass position. After `optimizer.load_state_dict(...)`, set the single param group's `lr` to 0.001, as E0068 did. Continue for 276,480 updates, 276,481–552,960, with looks 1,441–2,880 every 192 updates. Looks 0–1,440 are E0065's sealed record, referenced by digest, not recomputed or copied. Everything else continues E0065's recipe exactly: model, 31 tensors, Adam betas (0.9, 0.999), eps 10⁻⁸, zero decay, clip `max_norm` 1,000, loss, EMA 0.99 and scoring rules.

**Pool and stream (E0067's, registered).**
- **Pool.** 12,288 rows. Rows 0–6,143 are E0065's 6,144-graph pool in its row order (pilot 384, train-extra-01, train-extra-02). Rows 6,144–12,287 are train-extra-03 (seeds 105761–111904) in the order E0054's runner loads them.
- **Stream.** The per-seed generator `torch.Generator(device='cpu').manual_seed(20261215 + seed)`, as in E0067. Each pass is `torch.randperm(12288, generator=...)`, cut into 384 batches of 32. Duals go on even global passes.
- **Arithmetic.** 276,480 updates × 32 / 12,288 = 720 passes, global passes 1,441–2,160. In the second half each graph is presented 720 times, 360 per orientation. Over the whole run each of the original 6,144 graphs is presented 2,160 times (1,080 per orientation) and each train-extra-03 graph 720 times (360 per orientation), as in E0067.
- **Trace.** The stream depends only on seed and pool, not on the rate, so the batch indices and orientations of updates 276,481–552,960 must equal E0067's archived `actual_update_trace.json` and `per_pass_orientation.json` exactly.
- **Checkpoints.** A pass is 384 updates, or two looks. The resumable states after updates 414,720 and 483,840 fall at the ends of second-half passes 360 and 540, and the end state at the end of pass 720. They store `lr` 0.001.

## Primary rule

The EMA-primary amendment applies.

**Candidate.** The EMA state at its earliest EMA development-NLL minimum over all 2,881 looks (E0065's sealed looks 0–1,440 and this record's looks 1,441–2,880). Calibrate its cutoff on 0.01–0.99, with ties going to the lowest. If the minimum lies in looks 0–1,440, the candidate is E0065's selected EMA state, which E0065's sealed grids already score.

**Control.** E0066 EMA, locked:

| Seed | Checkpoint SHA-256 | Look | Cutoff | F1 |
| --- | --- | ---: | ---: | ---: |
| 7 | `a14b38b6e368ddf962b71c6a827c3975d87c63ab8d1227d8dfe9ae1654e923ed` | 2817 | 0.61 | 0.9557089 |
| 17 | `d49f7eaa233e7ac844fb0a0453e9b1cd059c4dc8cc405a531e0da02adc876bfe` | 2837 | 0.59 | 0.9574747 |

The mean is 0.9565918.

**Registered secondary.** E0070 raw (earliest raw-NLL minimum over 2,881 looks) minus E0066 raw at its locked values:
- seed 7 at look 2697, cutoff 0.54 (`c19c9542c95e50b5e90acbe87797d888b0a47a86d06d15da58822428a2bcb91a`), F1 0.9511708;
- seed 17 at look 2877, cutoff 0.57 (`c5a3bb10904882aa5301b7e8e0604413156badf8a9ab7cb9d1053e47910c92df`), F1 0.9545125.

The raw mean is 0.95284163. Assert the per-seed values exactly against E0066's sealed summary; compare the mean with tolerance 10⁻⁷.

**Truncation arm (validity gate).** Selection restricted to looks 0–1,440 must reproduce E0065's EMA selections (looks 1,365 and 1,436, cutoffs 0.61 and 0.60) and its raw selections (looks 1,323 and 1,414, cutoffs 0.54 and 0.57). Its grids must equal E0065's sealed grids.

**Descriptive** (never used for selection or promotion). All are EMA, graph-paired, each record at its own selected states and cutoffs, from sealed grids, with `default_rng(20261202)`, reported with intervals and called resolved or unresolved:
- **Interaction:** E0070 − E0067 − E0068 + E0066, against 0 (additive). The additive prediction for the primary is +0.003579.
- E0070 − E0067: the rate effect on the 12,288-graph pool, against E0068's +0.002547 on the 6,144-graph pool.
- E0070 − E0068: the pool effect at rate 0.001, against E0067's +0.001032 at rate 0.002.
- E0070 − E0065: the whole second half, against E0066's +0.002688, E0067's +0.003721 and E0068's +0.005235.
- E0070 EMA − own raw, against E0066's +0.003750, E0067's +0.003620 and E0068's +0.001988.

E0067's and E0068's selected EMA states (seed 7 / 17):
- E0067: looks 2,795 / 2,566, cutoffs 0.58 / 0.64, `84598bbd…` / `75b88662…`, F1 0.9575854 / 0.9576631;
- E0068: looks 2,777 / 2,842, cutoffs 0.65 / 0.63, `ff3416c9…` / `f4994bf8…`, F1 0.9585363 / 0.9597414.

Read their grids from their sealed archives and verify them against their manifests; do not rescore them.

## Inputs and ownership

- **Checkout.** The ordinary local QuantumGrav checkout on `autoencoder-audit-fixes`. Record the launch commit and this plan's SHA-256. Create no worktree and switch no branch.
- **Worker.** Claude Sonnet at low effort. Reload `AGENTS_claude.md` and `guidelines_claude.md`.
- **Ownership.** The worker owns new source under `experiments/autoencoder-program/experiments/E0070/`. The coordinator owns Git and the ledger. Never stage, move or delete `analysis/`.
- **Reference code.**
  - Build from E0068's `run_experiment.py` (SHA-256 `66e7f3beabaeb886f70ca6794a40e4f3aa675eb4b0f8503d11cd8e7949f9b2c1`) and its `pipeline.py` (`9ab06da59de7cd59b853b5008d0f08a88322eb25c3336fd6b1f010578dc06078`), `launch.py` (`e746c89a…`), `seal.py` (`63738481…`), `verify_seal.py` (`94b57beb…`), `analysis_extra.py` (`070efc22…`), `build_runner.py` (`22cdf34a…`) and `check_digests.py` (`ac445151…`). They already load E0065's end state, set `lr` 0.001 after loading, run the first-update ratio gate, replay E0066 as the control, write the resumable states, run the 2,881-look bookkeeping, the truncation arm and the detached pipeline.
  - Take the 12,288-graph pool, the train-extra-03 loading and manifest check, the `20261215 + seed` stream, the discarded loaded order generator, the stream gates and the split training-loss and train-extra-03 subset outputs from E0067's `run_experiment.py` (`1ec476d59e8b9c7b017c864d25f36b877534034a206806be95ed5a7872f3bcbc`).
  - Replace E0068's E0066/E0059-trace stream gates with gates against E0067's archived trace (below), and add the descriptive contrasts above.
  - Generate no data. Keep historical sources and archives read-only. Never write into any earlier record's archive.
- **Locked inputs.** Verify these against their recorded digests. Every other manifest the runner consumes must also be verified against its digest as recorded in that record's `result.md` (or, for B0000 and the train-extra data, where E0061–E0068's reports found them). List each one in the report. If any consumed manifest has no recorded digest, stop and report.

  | Input | SHA-256 |
  | --- | --- |
  | `E0068/attempt-01/artifact-manifest.json` | `2674df0f5c26497f30d5fade000a525631e895e4b157ee15a450e0cbc6be505b` |
  | `E0067/attempt-01/artifact-manifest.json` | `4757bc3d0c2e57c8c6407694fc1105c7d431b10a90feb976f7f2d545ffaf78f5` |
  | `E0067/attempt-01/7/fit/actual_update_trace.json` | `3263a1bfbbc210d8ba2dcd0416f290b1cf948d379361b168ab8eb307147ed8d1` |
  | `E0067/attempt-01/17/fit/actual_update_trace.json` | `2da6c72b5899ed11709e486e8170236cca2c73ff981fd785aa0126f4cfa25915` |
  | `E0067/attempt-01/7/fit/per_pass_orientation.json` | `098e6b5a52b81be795b1dc9f6445be1d92b57781e65e9257df547a40c19cb9a5` |
  | `E0067/attempt-01/17/fit/per_pass_orientation.json` | `f8d3ad5ab2be1f1a4347c000b1b275ae544ba34ef003aa1b6561078243049c09` |
  | `E0066/attempt-01/artifact-manifest.json` | `019d7015ad76b7ab8472199ef6ede5f1b1c5bfd2d5243211c4e526f3632fa65f` |
  | `E0065/attempt-01/artifact-manifest.json` | `7174330a4fdfb4e83622addd607d38c93bd0024615e327b316b805e48dc4f75b` |
  | `E0065/attempt-01/7/fit/resumable_end_state.pt` | `7fc51535b5bc719c9be714e34e8ef45045f6a49f43cd9640f113d4b9488f623e` |
  | `E0065/attempt-01/17/fit/resumable_end_state.pt` | `bcd91b7fbcd005622a82b3ef8ee92c1032919cd56e89632c30acd916004b1886` |
  | `data/train-extra-03/artifact-manifest.json` | `0c1b6da92e845ea0ce508722d2a2a2c63da8703b431ac7f02d77ba0e670ef725` |
  | `E0054/attempt-01/artifact-manifest.json` | `d9ce367545e73d90015f9ffa2d20ce5a356ff4067872ada85cc9a97f06223257` |
  | `E0039/attempt-01/artifact-manifest.json` | `15176a67cc3030c36963c101546ec2ee94a6b7330eedea32ee84063d1fa111db` |
  | `E0059/attempt-01/artifact-manifest.json` | `152e13d3aab9838cd1965f9ea9a8c124e9033360a7f6ac51e3a7c8025cf61b96` |
  | `E0063/attempt-01/artifact-manifest.json` | `3b6ab297d4a339ee4a54c85615a13492a7f563fc211e7f6085bd6b2ec34bedfb` |
  | `E0062/attempt-01/artifact-manifest.json` | `59351f3f4cd7269f3c4a81699b787f4021e572098761bb4955777b8d2f6c17f7` |
  | `E0061/attempt-01/artifact-manifest.json` | `6492c7dffcd18fc41d34174600de5da1266e9e7f1804e1d68650e47b059f1e4f` |
  | `E0058/attempt-01/artifact-manifest.json` | `e1a71f2d3fca22787b4a22c00dbedb37a470cee55d2a0b253a9fda0397c1ea94` |
  | `E0057/attempt-01/artifact-manifest.json` | `d229c61718024f66c5a0d63aae6a26dc2199e3076944f15baffc370d211ab4c2` |
  | `E0056/attempt-01/artifact-manifest.json` | `af2b6e2fce80fb0f2f7991ccc9573e0bc18716f49fd301972054f10c79515961` |
  | `E0055/attempt-01/artifact-manifest.json` | `c188ffecf0f2e8e7f2f5cf3f27be5a5280e041b50e762b9c54adc2ed2aa8e827` |
  | `E0053/attempt-01/artifact-manifest.json` | `2bf7c47385b6a99ec37ad0504c2a6807fe74103adbaac52a6b4c37bc064ba6ed` |

  The end-state files are listed in E0065's manifest, the four E0066 control checkpoints in E0066's, the four E0067 trace and orientation files and E0067's selected EMA checkpoints in E0067's, and E0068's selected EMA checkpoints in E0068's; confirm that every such entry matches the digest given here or in those records' `result.md`.
- **Grid layout.** Grids from E0056 onward are 64 × 99; E0055's are 99 × 64. Orient by shape. Save this record's grids as 64 × 99.
- **Run setup.** Deterministic CPU, one thread per seed, the two seeds as parallel processes. Use the same 64 development recipients in exact order. Keep the historical test payloads, their metrics and the A0001 cohort unread.

## Standing additions

As in [batch 14](../../proposals/batch-14.md):
- **Training-subset NLL.** Raw and EMA, on the first 64 pool rows in their original orientation, every 12th look and at the selected looks. Descriptive: the same on the first 64 train-extra-03 rows (pool rows 6,144–6,207), as in E0067.
- **Resumable states.** After updates 414,720 (75%) and 483,840 (87.5%), and at the end (552,960).
- **Deadline.** The pre-fit projection is multiplied by 1.2 in the deadline gate.
- **Diagnostics.** The error taxonomy and the free versus true-prefix gap, at the selected cutoffs and at E0066's cutoffs (0.61, 0.59).
- **Fragility.** The fragility block applies if the primary lands within 1 SE of the 0.005 margin. It covers the jackknife minimum, leave-k-out for k = 1, 2, 3, 5 (most and least favourable), per-seed intervals, both cross-fit conventions and the median-unbiased conditional estimate.
- **Attempt directory.** Never delete anything under the attempt directory; rename a failed smoke directory instead.
- **Gates are not relaxed.** If any registered gate cannot pass as written, stop and report (`preflight_failed`); do not make it informational or loosen it. The two tolerances E0068 needed are registered here in advance: the first-update ratio uses relative 10⁻⁵ plus one float32 ulp of the parameter, and smoke-only trace and orientation checks compare against the prefix of the archived files.

## Ordered execution and gates

Steps 1–3 are the worker's interactive part. Steps 4–6 run in the detached `pipeline.py`.

1. **Storage and provenance.**
   - Create `E0070/attempt-01/` and write `pipeline-status.json` (`stage: "worker"`, `started_utc`) first.
   - Check the mount: a distinct device, at least 1 GiB free, and a write probe inside `E0070/attempt-01/`.
   - Set every `experiment_id` to E0070 before the first launch.
   - Scan the copied sources for stale E0068 or E0067 labels (other than intended references), any clip value other than 1,000 in the candidate path, any rate other than 0.001 in the candidate's second-half training path (0.002 may appear only in the loaded state, in replays and in the first-update ratio gate), and any 6,144-row pool constant, loaded-order-generator use or E0066/E0059-trace gate left in the second-half training path.
   - Save launch snapshots, hashes, environment and command lines. Preserve every failed launch directory.
   - If this plan is inconsistent or impossible as written, **stop before launch and report.**
2. **Smoke test.** Run the complete path, including `pipeline.py`'s select, analyse, report and seal stages, at a tiny budget in `smoke-test/` (for example, load E0065's end state and run 768 updates, two passes of the new stream). Mark it `"non_evidential": true`, including its `analysis-extra.json`.
3. **Preflight.**
   - **Loaded state.** For each seed, load E0065's end state.
     - Its raw parameters hash to E0065's archived look-1,440 raw hashes (`c33870dd…` for seed 7, `94cb3716…` for seed 17; full values in E0065's `ema_validation_curve.json`).
     - Its update counter is 276,480 and its look counter 1,440.
     - Every one of the 31 tensors has 276,480 Adam steps.
     - Evaluating it gives E0065's look-1,440 EMA and raw development NLL bitwise.
   - **Optimizer.** One Adam group of exactly 31 tensors; after loading, `lr` is 0.001, zero decay, betas and eps unchanged; clip `max_norm` 1,000.
   - **Pool.** As in E0067:
     - rows 0–6,143 are bitwise equal to E0065's loaded pool;
     - every train-extra-03 file matches its manifest, and rows 6,144–12,287 load as their generated covers in E0054's order;
     - the dual of each new row is its flipped, transposed original;
     - a dual-presented batch of new rows passes the training path with a finite loss.
   - **Stream.**
     - The generator is seeded `20261215 + seed`, and the loaded order generator is not used.
     - The batch indices and orientations of updates 276,481–276,864 equal the first 384 entries of E0067's archived trace and orientation files for that seed.
     - Pass 1,441 is original orientation and pass 1,442 is dual.
   - **First-update ratio.** For each seed, from the loaded state, take update 276,481 twice on its scheduled (E0067) batch: once at 0.001 and once (on a separate copy) at 0.002. The Adam moments and step counts after the step must be bitwise equal between the two, and every element's parameter change at 0.001 must be 0.5 times the change at 0.002 within relative 10⁻⁵ plus one float32 ulp of the parameter. Report the maximum deviation.
   - **Resume equality.** For each seed, run 192 continuous updates from the loaded state (at 0.001, on the new stream) against 96 + save + reload + 96. Raw, EMA, Adam state including `lr`, stream generator state, permutation, position, next-batch indices and the global RNG state must be bitwise equal.
   - **Inherited checks.** Frozen tensors, closure and input gates. Replay E0066's selected EMA and raw states at their locked cutoffs, with grids equal to E0066's sealed grids. Replay E0065's selected EMA and raw states, with grids equal to E0065's sealed grids.
   - **Time projection.** E0067's fits took 15,583 s and E0068's 15,864 s. Project from the smoke and preflight timing and multiply by 1.2. If the result exceeds 42,600 s, stop and report before the real fit.
   - Halt on any unresolved gate: write the reason to `worker-report.md`, set `stage: "preflight_failed"` with `last_error`, and launch nothing.
4. **Fit** (pipeline).
   - Launch `pipeline.py` detached (`nohup .venv/bin/python …/pipeline.py … > …/attempt-01/pipeline.log 2>&1 &`). It sets `stage: "pipeline"`, `pid` and `heartbeat_utc`, refreshes the heartbeat at least every 10 minutes and at every stage change, and runs the two seeds' fits as parallel child processes, waiting for both.
   - Run each seed once, continuously from the loaded state, for 276,480 Adam calls (updates 276,481–552,960) at 0.001 on the 12,288-graph stream, validating every 192 updates (looks 1,441–2,880).
   - Write every fit output before any post-fit assertion.
   - A non-finite value is a valid failure: write the numerical-failure record and the report, seal, set `stage: "failed_sealed"`; do not retry.
   - Save the EMA and raw states needed for the selected looks, the resumable states at updates 414,720 and 483,840, and the end state.
   - **Post-fit checks.**
     - The trace and orientation log of updates 276,481–552,960 equal E0067's archived trace and orientation files exactly.
     - Each of the 720 passes covers all 12,288 rows exactly once; in the second half every graph has 720 presentations, 360 per orientation, duals on even global passes.
     - Every tensor has 552,960 Adam steps; the per-update optimizer log shows `lr` 0.001 on all 276,480 second-half updates, zero decay and `max_norm` 1,000.
     - The decoder stayed bitwise frozen.
   - **Descriptive outputs.**
     - Free F1 every 6th look, raw and EMA, at two cutoff pairs as in E0066's curves: 0.54 and 0.64, and 0.52 and 0.58.
     - Training loss and development NLL per look; training loss per look split by original rows (0–6,143) and new rows (6,144–12,287).
     - The training-subset NLLs.
     - The pre-clip gradient norm per update and, per look, its median, maximum, count above 10⁴ and clip-active fraction.
     - Norms of `branch_out`, `branch2_out`, `branch_in`, `branch2_in`, `first_glob`, `second_glob`, `first_glob2`, `second_glob2` and `second_wide` every 12th look.
     - Per look, the mean raw-to-EMA parameter distance.
   - Expect about 4.3–4.5 hours for the fits.
5. **Select and score** (pipeline).
   - Make the primary EMA and secondary raw selections over all 2,881 looks, using E0065's sealed NLL curves for looks 0–1,440 and this record's for looks 1,441–2,880. Calibrate each selected state's cutoff on 0.01–0.99.
   - Run the truncation arm (looks 0–1,440) as a validity gate, as above.
   - Score E0066 EMA and raw at their locked cutoffs. Run callback equivalence, target substitution, cyclic shuffle and cover validity.
   - **Ablation (descriptive).** At each selected state, separately zero `branch2_out`, `branch_out`, `second_glob2` and `second_glob`, score at the selected cutoff, and restore exactly.
   - **Diagnostics** (E0051's definitions) on the selected EMA states, at the selected cutoffs and at E0066's: the free versus true-prefix gap against E0066's, paired, and the error taxonomy.
6. **Analyse, report and seal** (pipeline).
   - **Primary.** E0070 EMA minus E0066 EMA: graph-paired seed means, 10,000 bootstrap resamples with `default_rng(20261202)`, seed deltas, and the count of graphs favouring the candidate.
   - **Secondaries.** Raw minus E0066 raw (registered); EMA minus own raw; raw matched minus shuffled.
   - **Descriptive.** The interaction and the contrasts against E0067, E0068 and E0065 listed above, from the sealed grids (verify each against its manifest).
   - **Threshold diagnostics.** Split-half (`default_rng(20261204)`) and leave-one-out, both conventions, for the primary and the raw secondary.
   - **Curves and NLL.**
     - Raw and EMA development NLL, training loss and training-subset NLLs: medians over looks 1,320–1,440, 2,040–2,160 and 2,760–2,880, against E0066's, E0067's and E0068's.
     - Per-seed minima and their looks.
     - F1 slopes over looks 2,400–2,880 and 2,640–2,880 at both curve cutoff pairs, against E0066's.
   - **Report.** `pipeline.py` writes the full `worker-report.md` before sealing, with the worker's pre-launch notes at its top: commands, paths, digests, runtime, bytes, every gate, the selection table, all contrasts, the diagnostics, deviations and the first unresolved failure.
   - **Seal.** Keep the sealer stdout outside the manifest. Put `base_commit` and `launch_commit` in the manifest and list the checkpoint SHA-256s. Seal, read back with `verify_seal.py`, and only then set `stage: "sealed"`. On any failed gate or exception: write a failure record and the report, seal what exists, set `stage: "failed_sealed"` with `last_error`. Never retry. Leave no background processes.

## Counting

Promote only if all three hold:
- the primary EMA gain is at least 0.005;
- both seeds favour the candidate;
- the paired interval's lower bound is positive.

Promotion resets the count to zero and makes E0070 the incumbent. Any other valid completion, a numerically unstable fit included, raises the count from three to four. E0070 is batch 14's fifth record after E0066; the batch-14 review runs after it is recorded, before any further experiment.
