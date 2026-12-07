# E0067 a second-half pool of 12,288 graphs, resumed from E0065's sealed end state

## Question and control

E0066 resumed E0065's end state for updates 276,481–552,960 on the same 6,144-graph pool and was promoted at +0.006246. By its end each pool graph had been presented 2,880 times. Its training-subset to development EMA gap widened (4.1 and 2.0 nats against E0059's 3.5 and 1.7), and its F1 curves flattened. E0054's null for the 12,288-graph pool was at 138,240 updates, where data was not binding. At 552,960 updates it may be.

Does drawing the second half (updates 276,481–552,960) from a 12,288-graph pool, instead of the 6,144-graph pool, improve free ordered cover-link F1 over the incumbent? This is E0067, follow-up 2 of [batch 14](../../proposals/batch-14.md).

**Control and matched reference.** E0066's EMA states, the incumbent. E0066 is also the matched reference: same start state (E0065's end state), same recipe, same number of updates and looks. Only the second-half pool and its stream differ.

**The factor, relative to the incumbent.** Updates 276,481–552,960 draw from 12,288 graphs (the 6,144-graph pool plus train-extra-03) with a fresh, registered per-seed permutation stream, instead of continuing the 6,144-graph stream.

**How it is run.** Load E0065's resumable end state (update 276,480, look 1,440), exactly as E0066 did. Keep the raw and EMA parameters, the Adam state and the global RNG state. Discard the loaded batch-order generator and its pass position. Continue for 276,480 updates, 276,481–552,960, with looks 1,441–2,880 every 192 updates. Looks 0–1,440 are E0065's sealed record, referenced by digest, not recomputed or copied. Everything else continues E0065's recipe exactly: model, 31 tensors, constant Adam 0.002, zero decay, clip `max_norm` 1,000, loss, EMA 0.99 and scoring rules.

**Pool and stream (registered).**
- **Pool.** 12,288 rows. Rows 0–6,143 are E0065's 6,144-graph pool in its row order (pilot 384, train-extra-01, train-extra-02). Rows 6,144–12,287 are train-extra-03 (seeds 105761–111904) in the order E0054's runner loads them.
- **Stream.** A new per-seed generator `torch.Generator(device='cpu').manual_seed(20261215 + seed)`. The constant 20261215 is used by no earlier record. Each pass is `torch.randperm(12288, generator=...)`, cut into 384 batches of 32.
- **Arithmetic.** 276,480 updates × 32 / 12,288 = 720 passes, global passes 1,441–2,160. Duals go on even global passes (the same parity as second-half passes 2, 4, …, 720). In the second half each graph is presented 720 times, 360 per orientation. Over the whole run, each of the original 6,144 graphs is presented 2,160 times (1,080 per orientation), and each train-extra-03 graph 720 times (360 per orientation). E0066 presented each of its 6,144 graphs 2,880 times.
- **Checkpoints.** A pass is 384 updates, or two looks. The resumable states after updates 414,720 and 483,840 fall at the ends of second-half passes 360 and 540, and the end state at the end of pass 720.

## Primary rule

The EMA-primary amendment applies.

**Candidate.** The EMA state at its earliest EMA development-NLL minimum over all 2,881 looks (E0065's sealed looks 0–1,440 and this record's looks 1,441–2,880). Calibrate its cutoff on 0.01–0.99, with ties going to the lowest. If the minimum lies in looks 0–1,440, the candidate is E0065's selected EMA state, which E0065's sealed grids already score.

**Control.** E0066 EMA, locked:

| Seed | Checkpoint SHA-256 | Look | Cutoff | F1 |
| --- | --- | ---: | ---: | ---: |
| 7 | `a14b38b6e368ddf962b71c6a827c3975d87c63ab8d1227d8dfe9ae1654e923ed` | 2817 | 0.61 | 0.9557089 |
| 17 | `d49f7eaa233e7ac844fb0a0453e9b1cd059c4dc8cc405a531e0da02adc876bfe` | 2837 | 0.59 | 0.9574747 |

The mean is 0.9565918.

**Registered secondary.** E0067 raw (earliest raw-NLL minimum over 2,881 looks) minus E0066 raw at its locked values:
- seed 7 at look 2697, cutoff 0.54 (`c19c9542c95e50b5e90acbe87797d888b0a47a86d06d15da58822428a2bcb91a`);
- seed 17 at look 2877, cutoff 0.57 (`c5a3bb10904882aa5301b7e8e0604413156badf8a9ab7cb9d1053e47910c92df`).

The raw mean is 0.9528417.

**Truncation arm (validity gate).** Selection restricted to looks 0–1,440 must reproduce E0065's EMA selections (looks 1,365 and 1,436, cutoffs 0.61 and 0.60) and its raw selections (looks 1,323 and 1,414, cutoffs 0.54 and 0.57). Its grids must equal E0065's sealed grids.

**Descriptive** (never used for selection or promotion). All are EMA and graph-paired, with `default_rng(20261202)`:
- E0067 − E0065: the second half on the 12,288-graph pool, against E0066 − E0065's +0.002688 on the 6,144-graph pool.

The primary contrast is itself the matched pool contrast at fixed start, budget and recipe.

## Inputs and ownership

- **Checkout.** The ordinary local QuantumGrav checkout on `autoencoder-audit-fixes`. Record the launch commit and this plan's SHA-256. Create no worktree and switch no branch.
- **Worker.** Claude Sonnet 5.5 at low effort. Reload `AGENTS_claude.md` and `guidelines_claude.md`.
- **Ownership.** The worker owns new source under `experiments/autoencoder-program/experiments/E0067/`. The coordinator owns Git and the ledger. Never stage, move or delete `analysis/`.
- **Reference code.**
  - Build from E0066's `run_experiment.py` (SHA-256 `e69e240c9880cdbe916ebb9377f4df79db86f62293e1b079d6768c411eff5c3c`) with its `launch.py`, `seal.py`, `verify_seal.py` and `analysis_extra.py`. It already loads E0065's end state, writes the resumable states and runs the 2,881-look bookkeeping and the truncation arm.
  - Take the train-extra-03 loading, its manifest check and the 12,288-row order from E0054's runner (`55a926425ececd1521d05e33736c49855522e2a33ef7deb1676f5ac2e61b58a0`).
  - Replace E0066's E0059-trace stream gates with the registered stream gates below.
  - Generate no data. Keep historical sources and archives read-only. Never write into E0065's or E0066's archive.
- **Locked inputs.** Verify these against their recorded digests. Every other manifest the runner consumes must also be verified against its digest as recorded in that record's `result.md` (or, for B0000 and the train-extra data, where E0061–E0066's reports found them). List each one in the report. If any consumed manifest has no recorded digest, stop and report.

  | Input | SHA-256 |
  | --- | --- |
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

  The two end-state files are listed in E0065's manifest; confirm that their entries match these digests. The four E0066 control checkpoints are listed in E0066's manifest; confirm that their entries match the digests above.
- **Grid layout.** Grids from E0056 onward are 64 × 99; E0055's are 99 × 64. Orient by shape. Save this record's grids as 64 × 99.
- **Run setup.** Deterministic CPU, one thread per seed, the two seeds as parallel processes. Use the same 64 development recipients in exact order. Keep the historical test payloads, their metrics and the A0001 cohort unread.

## Standing additions

As in [batch 14](../../proposals/batch-14.md):
- **Training-subset NLL.** Raw and EMA, on the first 64 pool rows in their original orientation, every 12th look and at the selected looks. Descriptive: the same on the first 64 train-extra-03 rows (pool rows 6,144–6,207).
- **Resumable states.** After updates 414,720 (75%) and 483,840 (87.5%), and at the end (552,960).
- **Deadline.** The pre-fit projection is multiplied by 1.2 in the deadline gate.
- **Diagnostics.** The error taxonomy and the free versus true-prefix gap, at the selected cutoffs and at E0066's cutoffs (0.61, 0.59).
- **Fragility.** The fragility block applies if the primary lands within 1 SE of the 0.005 margin. It covers the jackknife minimum, leave-k-out for k = 1, 2, 3, 5 (most and least favourable), per-seed intervals, both cross-fit conventions and the median-unbiased conditional estimate.
- **Attempt directory.** Never delete anything under the attempt directory; rename a failed smoke directory instead.

## Ordered execution and gates

1. **Storage and provenance.**
   - Check the mount: a distinct device, at least 1 GiB free, and a write probe inside `E0067/attempt-01/`.
   - Set every `experiment_id` to E0067 before the first launch.
   - Scan the copied sources for stale E0066 labels (other than intended references), any clip value other than 1,000 in the candidate path, any rate other than 0.002, and any 6,144-row pool constant or E0059-trace gate left in the second-half training path.
   - Save launch snapshots, hashes, environment and command lines. Preserve every failed launch directory.
   - If this plan is inconsistent or impossible as written, **stop before launch and report.**
2. **Smoke test.** Run the complete path at a tiny budget in `smoke-test/` (for example, load E0065's end state and run 768 updates, two passes of the new stream). Mark it `"non_evidential": true`.
3. **Preflight.**
   - **Loaded state.** As in E0066. For each seed, load E0065's end state.
     - Its raw parameters hash to E0065's archived look-1,440 raw hashes (`c33870dd…` for seed 7, `94cb3716…` for seed 17; full values in E0065's `ema_validation_curve.json`).
     - Its update counter is 276,480 and its look counter 1,440.
     - Every one of the 31 tensors has 276,480 Adam steps.
     - Evaluating it gives E0065's look-1,440 EMA and raw development NLL bitwise.
   - **Optimizer.** One Adam group of exactly 31 tensors at 0.002 with zero decay; clip `max_norm` 1,000.
   - **Pool.**
     - Rows 0–6,143 are bitwise equal to E0065's loaded pool.
     - Every train-extra-03 file matches its manifest, and rows 6,144–12,287 load as their generated covers in E0054's order.
     - The dual of each new row is its flipped, transposed original.
     - A dual-presented batch of new rows passes the training path with a finite loss.
   - **Stream.**
     - The generator is seeded `20261215 + seed`.
     - The batch indices of updates 276,481–276,864 equal the first 384 batches of 32 of an independently regenerated `randperm(12288)` from that seed.
     - Pass 1,441 is original orientation and pass 1,442 is dual.
     - The loaded order generator is not used.
   - **Resume equality on the new stream.** For each seed, run 192 continuous updates from the loaded state against 96 + save + reload + 96. Raw, EMA, Adam state, stream generator state, permutation, position and next-batch indices must be bitwise equal.
   - **Inherited checks.** Frozen tensors, closure and input gates. Replay E0066's selected EMA and raw states at their locked cutoffs, with grids equal to E0066's sealed grids. Replay E0065's selected EMA and raw states, with grids equal to E0065's sealed grids.
   - **Time projection.** E0066 took 15,014 s per seed for 276,480 updates. Project from the smoke and preflight timing and multiply by 1.2. If the result exceeds 42,600 s, stop and report before the real fit.
   - Halt on any unresolved gate.
4. **Fit.**
   - Run each seed once, continuously from the loaded state, for 276,480 Adam calls (updates 276,481–552,960), validating every 192 updates (looks 1,441–2,880).
   - Write every fit output before any post-fit assertion.
   - A non-finite value is a valid failure: write the numerical-failure record, seal and report; do not retry.
   - Save the EMA and raw states needed for the selected looks, the resumable states at updates 414,720 and 483,840, and the end state.
   - **Post-fit checks.**
     - The archived trace is regenerated independently from `20261215 + seed`.
     - Each of the 720 passes covers all 12,288 rows exactly once.
     - In the second half every graph has 720 presentations, 360 per orientation, and duals are on even global passes.
     - Every tensor has 552,960 Adam steps at a constant 0.002 with zero decay and `max_norm` 1,000.
     - The decoder stayed bitwise frozen.
   - **Descriptive outputs.**
     - Free F1 every 6th look, raw and EMA, at two cutoff pairs as in E0066's curves: 0.54 and 0.64, and 0.52 and 0.58.
     - Training loss and development NLL per look.
     - The training-subset NLLs.
     - The pre-clip gradient norm per update and, per look, its median, maximum, count above 10⁴ and clip-active fraction.
     - The training loss per look split by original rows (0–6,143) and new rows (6,144–12,287).
     - Norms of `branch_out`, `branch2_out`, `branch_in`, `branch2_in`, `first_glob`, `second_glob`, `first_glob2`, `second_glob2` and `second_wide` every 12th look.
   - Expect about 4.2–4.5 hours. Stay alive with a blocking foreground loop until the fit ends, then score and seal yourself. No retry without a coordinator decision.
5. **Select and score.**
   - Make the primary EMA and secondary raw selections over all 2,881 looks, using E0065's sealed NLL curves for looks 0–1,440 and this record's for looks 1,441–2,880. Calibrate each selected state's cutoff on 0.01–0.99.
   - Run the truncation arm (looks 0–1,440) as a validity gate, as above.
   - Score E0066 EMA and raw at their locked cutoffs. Run callback equivalence, target substitution, cyclic shuffle and cover validity.
   - **Ablation (descriptive).** At each selected state, separately zero `branch2_out`, `branch_out`, `second_glob2` and `second_glob`, score at the selected cutoff, and restore exactly.
   - **Diagnostics** (E0051's definitions) on the selected EMA states, at the selected cutoffs and at E0066's: the free versus true-prefix gap against E0066's, paired, and the error taxonomy.
6. **Analyse and seal.**
   - **Primary.** E0067 EMA minus E0066 EMA: graph-paired seed means, 10,000 bootstrap resamples with `default_rng(20261202)`, seed deltas, and the count of graphs favouring the candidate.
   - **Secondaries.** Raw minus E0066 raw (registered); EMA minus own raw; raw matched minus shuffled.
   - **Descriptive.** E0067 − E0065 from the sealed grids (verify the grids against their manifest).
   - **Threshold diagnostics.** Split-half (`default_rng(20261204)`) and leave-one-out, both conventions, for the primary and the raw secondary.
   - **Curves and NLL.**
     - Raw and EMA development NLL, training loss and training-subset NLLs: medians over looks 1,320–1,440, 2,040–2,160 and 2,760–2,880, against E0066's.
     - Per-seed minima and their looks.
     - F1 slopes over looks 2,400–2,880 and 2,640–2,880 at both curve cutoff pairs, against E0066's.
   - **Seal.** Keep the sealer stdout outside the manifest. Put `base_commit` and `launch_commit` in the manifest and list the checkpoint SHA-256s. Seal and read back.
   - **Report.** Include commands, paths, digests, runtime, bytes, every gate, all contrasts, the diagnostics, deviations and the first unresolved failure. Send it once and leave no background watchers.

## Counting

Promote only if all three hold:
- the primary EMA gain is at least 0.005;
- both seeds favour the candidate;
- the paired interval's lower bound is positive.

Promotion resets the count to zero and makes E0067 the incumbent. Any other valid completion, a numerically unstable fit included, raises the count from zero to one. If E0067 is not promoted, it enters E0070's set Q14 when its primary mean is positive and both seeds are positive.
