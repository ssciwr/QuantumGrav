# E0071 the rate-0.001 lineage continued: E0070's end state resumed for updates 552,961–829,440

## Question and control

Batch 15's first follow-up ([proposal](../../proposals/batch-15.md), from the [batch-14 review](../../reviews/batch-14.md)). Only the rate and budget axes gave resolved gains in batch 14. E0070 (12,288-graph pool, Adam 0.001) is the only state whose EMA development NLL still fell on both seeds at the end of its budget (−0.73 and −0.69 nats per 100,000 updates over looks 2,640–2,880), with its EMA-NLL minima 29 and 16 looks before the end. Does continuing that lineage for another 276,480 updates at the same rate, on the same stream, improve free ordered cover-link F1 over the incumbent? A chained continuation is judged directly against E0066, so E0070's sub-margin gain (+0.002622) counts towards this record's margin. Expected +0.001 to +0.003 over E0070, that is +0.0035 to +0.0055 over E0066; the chance of qualifying is about 0.2–0.35.

**Control.** E0066's EMA states, the incumbent. **Matched reference.** E0070 (same lineage, recipe, rate and stream, 276,480 fewer updates); E0071 − E0070, the budget step at rate 0.001, is descriptive and reported with its interval.

**The change, relative to E0070.** Updates 552,961–829,440 are added at Adam 0.001 on the continuation of E0070's 12,288-graph stream. Nothing else changes.

**How it is run.** Load E0070's resumable end state (update 552,960, look 2,880) and restore **everything** in it: raw and EMA parameters, the Adam state (moments, step counts and `lr` 0.001), the global RNG state, the stream generator state (`order_state`), the current permutation, the position and the pass counter. Unlike E0067 and E0070, the loaded batch-order generator is **kept**, not discarded. The `lr` is already 0.001 in the loaded state; assert it, do not set it. Continue for 276,480 updates, 552,961–829,440, with looks 2,881–4,320 every 192 updates. Looks 0–2,880 are E0070's sealed record (whose curve file already carries E0065's looks 0–1,440, verified against E0065's manifest), referenced by digest, not recomputed or copied into the evidence. Everything else continues E0070's recipe exactly: model, 31 tensors, Adam betas (0.9, 0.999), eps 10⁻⁸, zero decay, clip `max_norm` 1,000, loss, EMA 0.99 and scoring rules.

**Pool and stream (E0067's and E0070's, continued).**
- **Pool.** E0070's 12,288 rows unchanged: rows 0–6,143 are E0065's 6,144-graph pool in its row order (pilot 384, train-extra-01, train-extra-02); rows 6,144–12,287 are train-extra-03 (seeds 105761–111904) in E0054's order.
- **Stream.** The per-seed generator `torch.Generator(device='cpu').manual_seed(20261215 + seed)`, each pass `torch.randperm(12288, generator=...)` cut into 384 batches of 32. E0070 consumed stream passes 1–720 (global passes 1,441–2,160); E0071 consumes stream passes 721–1,440 (global passes 2,161–2,880). Duals go on even global passes, 2,162, 2,164, …, 2,880; global pass 2,161 is original orientation.
- **Arithmetic.** 276,480 updates × 32 / 12,288 = 720 passes. In this segment each graph is presented 720 times, 360 per orientation. By the end each of the original 6,144 graphs has 1,440 + 720 + 720 = 2,880 presentations (1,440 per orientation) and each train-extra-03 graph 720 + 720 = 1,440 (720 per orientation).
- **Pre-verified by the coordinator** (the worker repeats each as a gate). For both seeds the loaded `order_state` equals the generator state after 720 independently regenerated passes, the loaded `perm` equals regenerated pass 720, `pos` is 384, `pass_idx` is 2,160, and `next_batch_indices` equals the first 32 entries of regenerated pass 721.
- **Checkpoints.** A pass is 384 updates, or two looks. Resumable states after updates 622,080 (segment pass 180), 725,760 (pass 450), 760,320 (pass 540, the start of the last 69,120 updates) and the end state at 829,440 (pass 720). All fall on pass and look boundaries and store `lr` 0.001.

## Primary rule

The EMA-primary amendment applies.

**Candidate.** The EMA state at its earliest EMA development-NLL minimum over all 4,321 looks (E0065's sealed looks 0–1,440, E0070's 1,441–2,880 and this record's 2,881–4,320). Calibrate its cutoff on 0.01–0.99, with ties going to the lowest. If the minimum lies in looks 0–2,880, the candidate is E0070's selected EMA state (looks 2,851 / 2,864), which E0070's sealed grids already score.

**Control.** E0066 EMA, locked:

| Seed | Checkpoint SHA-256 | Look | Cutoff | F1 (exact, E0066 summary) |
| --- | --- | ---: | ---: | ---: |
| 7 | `a14b38b6e368ddf962b71c6a827c3975d87c63ab8d1227d8dfe9ae1654e923ed` | 2817 | 0.61 | 0.9557088660076261 |
| 17 | `d49f7eaa233e7ac844fb0a0453e9b1cd059c4dc8cc405a531e0da02adc876bfe` | 2837 | 0.59 | 0.9574747271835804 |

The mean is 0.9565918 (rounded; assert the per-seed values exactly against E0066's sealed summary and the mean only within 10⁻⁷).

**Registered secondary.** E0071 raw (earliest raw-NLL minimum over 4,321 looks) minus E0066 raw at its locked values: seed 7 look 2697, cutoff 0.54 (`c19c9542c95e50b5e90acbe87797d888b0a47a86d06d15da58822428a2bcb91a`, F1 0.9511707602068782); seed 17 look 2877, cutoff 0.57 (`c5a3bb10904882aa5301b7e8e0604413156badf8a9ab7cb9d1053e47910c92df`, F1 0.9545125095173717). Raw mean 0.95284163 (rounded; per-seed values exact against E0066's summary, mean within 10⁻⁷).

**Truncation arm (validity gate).** Selection restricted to looks 0–2,880 must reproduce E0070's sealed selections exactly (`selection_table` in E0070's `summary.json`):

| Seed | EMA look / cutoff / F1 / checkpoint | Raw look / cutoff / F1 / checkpoint |
| --- | --- | --- |
| 7 | 2,851 / 0.52 / 0.9590984946116805 / `23e7ff2e0fb84577cec640e939fb0afae377fbe414692da10cdd199f1ed80d1d` | 2,848 / 0.59 / 0.9569851886481047 / `8be0d48895293f8f727433b7e1606071d9d65ffcba822205c52d6fa7cce747f4` |
| 17 | 2,864 / 0.65 / 0.9593289168551564 / `802f8c5d07fee603e7494046a6ea58d45fb805b8354cad234e8148d13b143aed` | 2,792 / 0.59 / 0.9559844937175512 / `96d5e776c476a04a80dd490d116a522a6b2db3a6231eabf35e88fb5b887394e2` |

The selections come from E0070's sealed curve file; the grids are re-scored from E0070's sealed checkpoints (`{seed}/ema/checkpoint.pt`, `{seed}/raw/checkpoint.pt`) and must equal E0070's sealed `{seed}/{ema,raw}/grid_f1_per_graph_99_thresholds.npy` (64 × 99) bitwise. E0070's own truncation arm reproduced E0065's grids bitwise the same way, so this is achievable.

**Descriptive** (never used for selection or promotion; EMA, graph-paired, each record at its own selected states and cutoffs, from sealed grids verified against their manifests, `default_rng(20261202)`, with intervals, called resolved or unresolved):
- **E0071 − E0070** (matched reference; the budget step at rate 0.001). If the candidate is E0070's state, this is identically zero; say so.
- E0071 − E0065 (two second halves at 0.001 against none).
- E0071 EMA − own raw, against E0070's +0.002729 and E0066's +0.003750.
- **Common-cutoff primary:** E0071's selected EMA state at E0066's cutoffs (0.61 / 0.59) minus E0066 EMA.
- **End-of-budget dynamics:** the EMA development-NLL least-squares slope over looks 4,080–4,320 in nats per 100,000 updates, the looks between each seed's EMA-NLL minimum and the end, and the fixed-cutoff EMA F1 slopes over the same looks per 10,000 updates at both curve cutoff pairs (0.54 / 0.64 and 0.52 / 0.58), for both seeds. Report E0070's values over looks 2,640–2,880 alongside (batch-14 review: −0.73 / −0.69; 29 / 16; +0.00019 / +0.00020 and +0.00009 / −0.00001).
- **Per-graph NLL** (batch-14 finding 4): per-graph development NLL and NLL per cover link on the first 64 pilot rows (pool rows 0–63), the first 64 train-extra-03 rows (pool rows 6,144–6,207) and the 64 development graphs, at E0065's end state (`7fc51535…` / `bcd91b7f…`, EMA and raw) and at E0071's selected EMA and raw states. State the presentation counts at each state (E0065 end: 1,440 for pilot rows, 0 for train-extra-03; E0071 end: 2,880 and 1,440).

## Inputs and ownership

- **Checkout.** The ordinary local QuantumGrav checkout on `autoencoder-audit-fixes`. Record the launch commit and this plan's SHA-256. Create no worktree and switch no branch.
- **Worker.** Claude Sonnet at low effort. Reload `AGENTS_claude.md` and `guidelines_claude.md`.
- **Ownership.** The worker owns new source under `experiments/autoencoder-program/experiments/E0071/`. The coordinator owns Git and the ledger. Never stage, move or delete `analysis/`.
- **Reference code.** Build from E0070's sources:
  - `run_experiment.py` `abb720ef76c8f7ddf49f2b295508cf4cb7ea6070091f6bde4a0fc9f8a7b6582b`, `pipeline.py` `f86f2d3f220dddf74fed9bd67f727d16b46f005bab9fe0425563f10fdf71f0f7`, `launch.py` `738bd920e9bc05d3374fef751af169b41b87fa96aed047c10eae24f831082ea1`, `seal.py` `8b0e9a53c3ad84a4b341d992cf976a5eaf84b7b0f34edb42a103960169da1204`, `verify_seal.py` `b710ee4f695e6dc1512ba0a24f488cb25410057e2ad1344df2962d1b5ed50e1f`, `analysis_extra.py` `7f07dab829aea1b2c1f33c8fcc3064080e85445923fd99b73b3ca69d6a20ea4d`, `build_runner.py` `8b052c2c03cb3b5724ec195d8b3072b3fd9c4fc6941d8a941babb75ee118ebff`, `check_digests.py` `d631a85f53fa550c5404844092998270715168ccbd400d7a794b3c1e5f4e7652`.
  - They already load the 12,288-graph pool, run the `20261215 + seed` stream, restore the global RNG, run Adam at 0.001, replay E0066, write resumable states and run the detached pipeline.
  - Changes: load E0070's end state instead of E0065's; keep and restore the loaded stream generator, permutation, position and pass counter (do not discard or reseed them); remove the first-update ratio gate (no rate change here); replace the gates against E0067's archived trace with gates against an independent regeneration (below); extend the look bookkeeping to 4,321 looks; point the truncation arm at E0070; replace E0070's descriptive contrasts with this plan's; write the resume-gate scratch states under `E0071/attempt-01/preflight/` (never the system temporary directory) and delete nothing.
  - Generate no data. Keep historical sources and archives read-only. Never write into any earlier record's archive.
- **Locked inputs.** Verify these against their recorded digests. Every other manifest the runner consumes must also be verified against its digest as recorded in that record's `result.md` or plan (E0070's `manifest-digest-check.json` lists the 31 it consumed). List each one in the report. If any consumed manifest has no recorded digest, stop and report.

  | Input | SHA-256 |
  | --- | --- |
  | `E0070/attempt-01/artifact-manifest.json` | `1a414a8f5b4aa4861c752d9a38237951fd83164dcd22243eefbe8bc98bbaa5b2` |
  | `E0070/attempt-01/7/fit/resumable_end_state.pt` | `6c76f5ea42f3eddefc829dd9eeb3fcfddadb24ec2c0391883d99418cfb6c5ff3` |
  | `E0070/attempt-01/17/fit/resumable_end_state.pt` | `a506d69c260be96b5239f43197bbefd636270b4e9c23b4238593f584ad4da73e` |
  | `E0068/attempt-01/artifact-manifest.json` | `2674df0f5c26497f30d5fade000a525631e895e4b157ee15a450e0cbc6be505b` |
  | `E0067/attempt-01/artifact-manifest.json` | `4757bc3d0c2e57c8c6407694fc1105c7d431b10a90feb976f7f2d545ffaf78f5` |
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

  The end-state files, E0070's four selected checkpoints and its curve files are listed in E0070's manifest; the four E0066 control checkpoints in E0066's; E0065's end states in E0065's. Confirm that every such entry matches the digest given here or in those records' `result.md`.
- **Grid layout.** Grids from E0056 onward are 64 × 99; E0055's are 99 × 64. Orient by shape. Save this record's grids as 64 × 99.
- **Run setup.** Deterministic CPU, one thread per seed, the two seeds as parallel processes. Use the same 64 development recipients in exact order. Keep the historical test payloads, their metrics and the A0001 cohort unread.

## Standing additions

As in [batch 15](../../proposals/batch-15.md), which carries batch 14's:
- **Gates are not relaxed.** Every check in this plan is implemented under a gating key, never an informational one. If any cannot pass as written, stop before the fit with `preflight_failed` and report; the coordinator commits a plan amendment before any fit.
- **Feasibility (coordinator).** Every equality below is bitwise against an archived value or an independent regeneration named here; there is no ratio test in this record. The look-2,880 NLL targets are float32 values given at full precision; no rounded mean is an equality target.
- **Global RNG.** The runner restores the loaded global RNG; the resume gate compares it bitwise as a gating key.
- **Nothing is deleted** under the attempt directory, inherited code included: probe files and resume-gate scratch states stay under `E0071/attempt-01/` and are sealed. Nothing goes to the system temporary directory. Rename a failed smoke directory and name it in `repair-log.json`.
- **Means** are computed from exact per-seed values before rounding. Every "missing" or "not tabulated" claim is checked against the sealed keys.
- **Training-subset NLL.** Raw and EMA, on the first 64 pool rows in original orientation and on the first 64 train-extra-03 rows, every 12th look and at the selected looks. Any comparison states the presentation counts (pilot rows: 2,160 at E0070's end, 2,880 at E0071's end and at E0066's and E0068's ends; train-extra-03 rows: 720 at E0070's end, 1,440 at E0071's). A gap change is called over-fitting only at equal exposure.
- **Common-cutoff primary, end-of-budget NLL slope and fixed-cutoff F1 slopes** for both seeds, as listed under Descriptive.
- **Deadline.** The pre-fit projection is multiplied by 1.2 in the deadline gate.
- **Diagnostics.** The error taxonomy and the free versus true-prefix gap, at the selected cutoffs and at E0066's cutoffs (0.61, 0.59).
- **Fragility.** The fragility block applies if the primary lands within 1 SE of the 0.005 margin: jackknife minimum, leave-k-out for k = 1, 2, 3, 5 (most and least favourable), per-seed intervals, both cross-fit conventions and the median-unbiased conditional estimate.

## Ordered execution and gates

Steps 1–3 are the worker's interactive part. Steps 4–6 run in the detached `pipeline.py`.

1. **Storage and provenance.**
   - Create `E0071/attempt-01/` and write `pipeline-status.json` (`stage: "worker"`, `started_utc`) first.
   - Check the mount: a distinct device, at least 1 GiB free, and a write probe inside `E0071/attempt-01/` (kept, not deleted).
   - Set every `experiment_id` to E0071 before the first launch.
   - Scan the copied sources for stale E0070 labels (other than intended references), any clip value other than 1,000 in the candidate path, any rate other than 0.001 anywhere in the training path, any reseeding or discarding of the loaded stream generator, any 6,144-row pool constant or E0067-trace gate left in the training path, and any use of `tempfile` or the system temporary directory or any `unlink`/`remove`/`rmtree` under the attempt directory.
   - Save launch snapshots, hashes, environment and command lines. Preserve every failed launch directory.
   - If this plan is inconsistent or impossible as written, **stop before launch and report.**
2. **Smoke test.** Run the complete path, including `pipeline.py`'s select, analyse, report and seal stages, at a tiny budget in `smoke-test/` (for example, load E0070's end state and run 768 updates, two passes of the continued stream). Mark it `"non_evidential": true`, including its `analysis-extra.json`. Smoke-only stream checks compare against the prefix of the independent regeneration.
3. **Preflight.**
   - **Loaded state.** For each seed, load E0070's end state.
     - Its raw parameters hash to E0070's `raw_state_sha256_by_epoch[2880]`: seed 7 `1f4491d7e34431c2ea1266d809c38368ea5a7f3a6dc0693f2f7cf69059c11bd1`, seed 17 `6f3e907344a7ebc013bb958e46c6763d4b95a3c8261833c7e2efc230ad50c8d3`.
     - Its update counter is 552,960, `looks_done` 2,881, `ema_updates` 552,960, `pass_idx` 2,160, `pos` 384.
     - Every one of the 31 tensors has 552,960 Adam steps; the single group's `lr` is 0.001, zero decay, betas (0.9, 0.999), eps 10⁻⁸; clip `max_norm` 1,000.
     - Evaluating it gives E0070's look-2,880 development NLL bitwise: seed 7 EMA `27.927650451660156`, raw `31.33966636657715`; seed 17 EMA `27.678232192993164`, raw `29.703018188476562` (E0070's `ema_validation_curve.json`, `validation_nll_by_epoch[2880]` and `raw_validation_nll_by_epoch[2880]`).
     - After loading, the global RNG state equals the saved `global_rng_state` bitwise, and the stream generator, permutation, position and pass counter equal the saved values.
   - **Pool.** Rows 0–12,287 are bitwise equal to E0070's loaded pool (same loader, train-extra-03 files matching their manifest); the dual of each row is its flipped, transposed original.
   - **Stream.** An independent generator `torch.Generator(device='cpu').manual_seed(20261215 + seed)`, advanced through 720 `randperm(12288)` passes, has a state bitwise equal to the loaded `order_state`, and its 720th permutation equals the loaded `perm`. The batch indices of updates 552,961–553,344 equal regenerated pass 721 cut into 384 batches of 32, the first of which equals the saved `next_batch_indices`. Global pass 2,161 is original orientation and pass 2,162 is dual.
   - **Resume equality.** For each seed, run 192 continuous updates from the loaded state against 96 + save + reload + 96, with the scratch state under `E0071/attempt-01/preflight/`. Raw, EMA, Adam state including `lr`, stream generator state, permutation, position, next-batch indices and the **global RNG state** must be bitwise equal, all under gating keys.
   - **Inherited checks.** Frozen tensors, closure and input gates. Replay E0066's selected EMA and raw states at their locked cutoffs, with grids equal to E0066's sealed grids. Re-score E0070's selected EMA and raw checkpoints at their sealed cutoffs, with grids equal to E0070's sealed grids (this is also the truncation arm's grid check).
   - **Time projection.** E0070's fits took 15,932 s. Project from the smoke and preflight timing and multiply by 1.2. If the result exceeds 42,600 s, stop and report before the real fit.
   - Halt on any unresolved gate: write the reason to `worker-report.md`, set `stage: "preflight_failed"` with `last_error`, and launch nothing.
4. **Fit** (pipeline).
   - Launch `pipeline.py` detached (`nohup .venv/bin/python …/pipeline.py … > …/attempt-01/pipeline.log 2>&1 &`). It sets `stage: "pipeline"`, `pid` and `heartbeat_utc`, refreshes the heartbeat at least every 10 minutes and at every stage change, and runs the two seeds' fits as parallel child processes, waiting for both.
   - Run each seed once, continuously from the loaded state, for 276,480 Adam calls (updates 552,961–829,440) at 0.001 on the continued stream, validating every 192 updates (looks 2,881–4,320).
   - Write every fit output before any post-fit assertion.
   - A non-finite value is a valid failure: write the numerical-failure record and the report, seal, set `stage: "failed_sealed"`; do not retry.
   - Save the EMA and raw states needed for the selected looks, the resumable states at updates 622,080, 725,760 and 760,320, and the end state at 829,440.
   - **Post-fit checks.**
     - The trace and orientation log of updates 552,961–829,440 equal an independent regeneration of stream passes 721–1,440 (fresh generator `manual_seed(20261215 + seed)`, advanced 720 passes first), with duals exactly on even global passes 2,162–2,880.
     - Each of the 720 passes covers all 12,288 rows exactly once; in this segment every graph has 720 presentations, 360 per orientation.
     - Every tensor has 829,440 Adam steps; the per-update optimizer log shows `lr` 0.001 on all 276,480 updates, zero decay and `max_norm` 1,000.
     - The decoder stayed bitwise frozen.
   - **Descriptive outputs.**
     - Free F1 every 6th look, raw and EMA, at both curve cutoff pairs as in E0070's curves: 0.54 / 0.64 and 0.52 / 0.58.
     - Training loss and development NLL per look; training loss per look split by original rows (0–6,143) and train-extra-03 rows (6,144–12,287).
     - The training-subset NLLs.
     - The pre-clip gradient norm per update and, per look, its median, maximum, count above 10⁴ and clip-active fraction.
     - Norms of `branch_out`, `branch2_out`, `branch_in`, `branch2_in`, `first_glob`, `second_glob`, `first_glob2`, `second_glob2` and `second_wide` every 12th look.
     - Per look, the mean raw-to-EMA parameter distance.
   - Expect about 4.4–4.6 hours for the fits.
5. **Select and score** (pipeline).
   - Make the primary EMA and secondary raw selections over all 4,321 looks, using E0070's sealed curve file for looks 0–2,880 (verified against E0070's manifest) and this record's for looks 2,881–4,320. Calibrate each selected state's cutoff on 0.01–0.99. If a selection falls in looks 0–2,880, use E0070's sealed state and grid.
   - Run the truncation arm (looks 0–2,880) as a validity gate, as above.
   - Score E0066 EMA and raw at their locked cutoffs. Run callback equivalence, target substitution, cyclic shuffle and cover validity.
   - **Ablation (descriptive).** At each selected state, separately zero `branch2_out`, `branch_out`, `second_glob2` and `second_glob`, score at the selected cutoff, and restore exactly.
   - **Diagnostics** (E0051's definitions) on the selected EMA states, at the selected cutoffs and at E0066's: the free versus true-prefix gap against E0066's, paired, and the error taxonomy.
   - **Per-graph NLL** at E0065's end state and E0071's selected states, as under Descriptive.
6. **Analyse, report and seal** (pipeline).
   - **Primary.** E0071 EMA minus E0066 EMA: graph-paired seed means, 10,000 bootstrap resamples with `default_rng(20261202)`, seed deltas, bootstrap SE, and the count of graphs favouring the candidate.
   - **Secondaries.** Raw minus E0066 raw (registered); EMA minus own raw; raw matched minus shuffled.
   - **Descriptive.** The contrasts against E0070 and E0065, the common-cutoff primary and the end-of-budget slopes listed above.
   - **Threshold diagnostics.** Split-half (`default_rng(20261204)`) and leave-one-out, both conventions (control locked and re-calibrated), for the primary and the raw secondary.
   - **Curves and NLL.** Raw and EMA development NLL, training loss and training-subset NLLs: medians over looks 2,760–2,880, 3,480–3,600 and 4,200–4,320, against E0070's 2,760–2,880 block; per-seed minima and their looks.
   - **Report.** `pipeline.py` writes the full `worker-report.md` before sealing, with the worker's pre-launch notes at its top: commands, paths, digests, runtime, bytes, every gate, the selection table, all contrasts, the diagnostics, deviations and the first unresolved failure.
   - **Seal.** Keep the sealer stdout outside the manifest. Put `base_commit` and `launch_commit` in the manifest and list the checkpoint and resumable-state SHA-256s. Seal, read back with `verify_seal.py`, and only then set `stage: "sealed"`. On any failed gate or exception: write a failure record and the report, seal what exists, set `stage: "failed_sealed"` with `last_error`. Never retry. Leave no background processes.

## Counting

Promote only if all three hold:
- the primary EMA gain is at least 0.005;
- both seeds favour the candidate;
- the paired interval's lower bound is positive.

Promotion resets the count to zero and makes E0071 the incumbent (batch 15's conditional branch (a) then applies). Any other valid completion, a numerically unstable fit included, raises the count from four to five. If E0071 − E0070 is negative on both seeds, batch 15's branch (b) applies. E0071 is batch 15's first record.
